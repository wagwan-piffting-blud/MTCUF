"""Patchwork, measured fairly: AT&T Tom vs 2.1.5 on the same Wayback texts, both through the same landmark matcher.
N Wayback Tom texts are rendered through AT&T Tom (installed utab), keeping each word's output time and played tom8
uids. The renders go through wb_match (landmark runs vs tom8); tools/wayback_breaks.word_breaks() then counts
recording breaks per word exactly as it does for the Wayback clips (TextGrid word times). Reported:
  - detection: landmark segments / exact segments on the AT&T renders (how much the landmark method misses)
  - per word (>= MIN_N covered occurrences on each side): AT&T and 2.1.5 landmark breaks, AT&T exact breaks,
    excess = AT&T - 2.1.5 (same measurement), ranked by CRS exposure (data/<OUT>/rank.json) x excess.
  python tools/calib_breaks.py [N=1400] [OUT=patchwork] [JOBS=20]   -> data/<OUT>/calib/ (wav/, words.json,
                                                                         lm.json, paired.json)"""
import collections
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import paths, voicedb  # noqa: E402
import patchwork as PW  # noqa: E402
import wayback_breaks as WB  # noqa: E402

PY = r"C:\Program Files\Python312\python.exe"
MIN_N = 5


def job(args):
    stem, text, wav = args
    _, words, utts = PW.job(text, wav)
    return stem, {"words": words, "utts": utts}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1400
    base = paths.data_path(sys.argv[2] if len(sys.argv) > 2 else "patchwork")
    out = base / "calib"
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    (out / "wav").mkdir(parents=True, exist_ok=True)
    vs = {s: runs for s, _, runs in json.loads(WB.VS.read_text(encoding="utf-8"))}
    stems = sorted(s for s in vs if (WB.TG / f"{s}.txt").exists() and (WB.TG / f"{s}.TextGrid").exists())
    stems = stems[::max(1, len(stems) // n)][:n]
    wf = out / "words.json"
    rend = json.loads(wf.read_text(encoding="utf-8")) if wf.exists() else {}
    todo = [(s, (WB.TG / f"{s}.txt").read_text(encoding="utf-8", errors="replace").strip(), str(out / "wav" / f"{s}.wav"))
            for s in stems if s not in rend]
    if todo:
        with ProcessPoolExecutor(jobs) as ex:
            for f in tqdm(as_completed([ex.submit(job, t) for t in todo]), total=len(todo), desc="render"):
                try:
                    s, r = f.result()
                except Exception as e:  # noqa: BLE001
                    print(f"render failed: {e}")
                    continue
                rend[s] = r
        wf.write_text(json.dumps(rend), encoding="utf-8")
    for w in (out / "wav").glob("*.wav"):
        if sf.info(str(w)).frames < 8000:
            print(f"dropping empty render {w.name}")
            w.unlink()
            rend.pop(w.stem, None)
    lm = out / "lm.json"
    have = {s for s, _, _ in json.loads(lm.read_text(encoding="utf-8"))} if lm.exists() else set()
    if any(s not in have for s in rend):
        env = dict(os.environ, SZ_WORKERS=str(jobs))
        subprocess.run([PY, str(paths.WBMATCH / "wb_match.py"), "query", "tom8", str(out / "wav"), str(lm)], env=env,
                       check=True)
    att_lm = {s: runs for s, _, runs in json.loads(lm.read_text(encoding="utf-8"))}
    contig = voicedb.contiguous()
    tot = np.zeros(3)
    att, ref, exact = (collections.defaultdict(list) for _ in range(3))
    for s in stems:
        if s not in rend or s not in att_lm:
            continue
        segs_a, segs_w = WB.segments(att_lm[s]), WB.segments(vs[s])
        tot += [sum(1 + PW.breaks(u, contig) for u in rend[s]["utts"] if u), len(segs_a), len(segs_w)]
        ws = rend[s]["words"]
        for w, _, _, _, br in WB.word_breaks([(x[0], x[3], x[4]) for x in ws], segs_a):
            att[w].append(br)
        for x in ws:
            if len(x[2]) >= 2:
                exact[x[0]].append(PW.breaks(x[2], contig))
        for w, _, _, _, br in WB.word_breaks(WB.words(WB.TG / f"{s}.TextGrid"), segs_w):
            ref[w].append(br)
    det = tot[1] / tot[0]
    print(f"{len(att_lm)} texts. AT&T: exact segments {tot[0]:.0f}, landmark-detected {tot[1]:.0f} (detection {det:.2f}); "
          f"2.1.5 landmark {tot[2]:.0f}; AT&T / 2.1.5, landmark vs landmark: {tot[1] / tot[2]:.2f}x")
    rk = base / "rank.json"
    expo = {r["word"]: r["exposure"] for r in json.loads(rk.read_text(encoding="utf-8"))} if rk.exists() else {}
    rows = []
    for w in set(att) & set(ref):
        if len(att[w]) < MIN_N or len(ref[w]) < MIN_N:
            continue
        a, r = float(np.mean(att[w])), float(np.mean(ref[w]))
        rows.append({"word": w, "att_lm": a, "ref_lm": r, "excess": a - r, "n_att": len(att[w]), "n_ref": len(ref[w]),
                     "att_exact": float(np.mean(exact[w])) if exact[w] else None, "exposure": expo.get(w, 0),
                     "score": expo.get(w, 0) * (a - r)})
    rows.sort(key=lambda x: -x["score"])
    (out / "paired.json").write_text(json.dumps({"detection": det, "totals": tot.tolist(), "words": rows}, indent=1),
                                     encoding="utf-8")
    ex = np.array([x["excess"] for x in rows])
    print(f"{len(rows)} words with >= {MIN_N} covered occurrences on both sides; excess breaks median {np.median(ex):+.2f}, "
          f"{np.mean(ex > 0.5):.0%} of words > +0.5")
    print(f"\nTop 30 by CRS exposure x excess (same texts, same landmark measurement)")
    print(f"{'word':>14s} {'exposure':>8s} {'AT&T lm':>7s} {'2.1.5 lm':>8s} {'excess':>6s} {'n AT&T':>6s} {'n 2.1.5':>7s} "
          f"{'AT&T exact':>10s}")
    for x in rows[:30]:
        print(f"{x['word']:>14s} {x['exposure']:8d} {x['att_lm']:7.2f} {x['ref_lm']:8.2f} {x['excess']:+6.2f} "
              f"{x['n_att']:6d} {x['n_ref']:7d} {x['att_exact'] if x['att_exact'] is not None else float('nan'):10.2f}")


if __name__ == "__main__":
    main()
