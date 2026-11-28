"""Patchwork scan: which words does AT&T Tom (NV 5.1 bundle + installed utab) stitch from broken tom8 recordings?
The most-heard Tom CRS texts (corpus.db, read-only; most takes first) are rendered under Frida (ATTTomMara
prosody_data2.render, one process per render); each word's played pack units map to tom.vin uids; a break is any
join that is not a contiguous u -> u+1 within one recording. Words rank by exposure (takes of rendered texts
containing the word) x excess breaks over 2.1.5 (tools/wayback_breaks.py -> data/<OUT>/wayback_words.json), or x AT&T
breaks where Wayback has no reference.
  python tools/patchwork.py [MAX_TEXTS=1500] [OUT=patchwork] [JOBS=16]
Writes data/<OUT>/renders.jsonl (cached per text: re-runs only render new texts) and data/<OUT>/rank.json."""
import collections
import json
import os
import re
import sqlite3
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths, voicedb  # noqa: E402

ATT = Path(os.environ.get("MTCUF_ATTTOMMARA", Path.home() / "Documents" / "ATTTomMara"))
sys.path.insert(0, str(ATT / "tools"))
sys.path.insert(0, str(ATT))
import repo_paths  # noqa: E402,F401

DATA51 = ATT / "voices" / "data51_tom_bundle"
UTAB = ATT / "build" / "psola" / "pmk" / "tom16.utab"
WORD = re.compile(r"[a-z0-9']+")


def norm_word(w):
    m = WORD.findall((w or "").lower())
    return "".join(m)


def played(msgs, total, look=2):
    """Per utterance: (pack units in order, {hand-off position: played pack unit}, {hand-off position: (out0, out1)
    samples}). utab swaps take their position. The id search is bounded to LOOK positions ahead: a swapped-in unit can
    also occur further down the hand-off list, and an unbounded search jumped there and dropped everything between."""
    out, cur, segs = [], None, []
    for m in msgs + [{"t": "end", "out": total}]:
        if m["t"] == "seg" and cur is not None:
            segs.append(m)
            continue
        if cur is not None:
            ids = [u[0] for u in cur["units"]]
            pos, spans, k = {}, {}, 0
            for i, sg in enumerate(segs):
                a, b = sg["out"], segs[i + 1]["out"] if i + 1 < len(segs) else m["out"]
                tot = sum(max(d, 0) for d, _ in sg["ents"]) or 1
                x = a
                for d, uid in sg["ents"]:
                    y = x + (b - a) * max(d, 0) / tot
                    hi = min(len(ids), k + look + 1)
                    j = k
                    while j < hi and ids[j] != uid:
                        j += 1
                    if j < hi:
                        k = j
                    if k < len(ids):
                        pos[k] = uid
                        spans[k] = (x, y)
                        k += 1
                    x = y
            out.append((ids, pos, spans))
        cur, segs = (m if m["t"] == "utt" else None), []
    return out


def job(text, wav=None):
    """-> (text, [[word, [half-phone names], [tom8 uids], t0_s, t1_s], ...] per word occurrence (output time in the
    render), [[tom8 uids of the non-pause units] per utterance]). wav: keep the render there (default: temporary)."""
    from prosody_data2 import render
    pack = np.load(ATT / "voices" / "pack_uids_data_tom_2002_tzn.npy")
    env = {"ATT_PSOLA_TIMING": "0", "ATT_PSOLA_UTAB": str(UTAB), "ATT_PSOLA_UTAB_LEVEL": "1"}
    with tempfile.TemporaryDirectory() as td:
        wp = Path(wav) if wav else Path(td) / "w.wav"
        msgs = render(text, DATA51, "tom16", wp, hook_env=env)
        info = sf.info(str(wp)) if wp.exists() else None
    total, sr = (info.frames, info.samplerate) if info else (0, 16000)
    um = [m for m in msgs if m["t"] != "fe"]
    fe = [m["segs"] for m in msgs if m["t"] == "fe"]
    words, utts = [], []
    for ss, (ids, pos, spans) in zip(fe, played(um, total)):
        cur = None
        utts.append([])
        for i, s in enumerate(ss):
            if s["nm"].startswith("pau"):
                cur = None
                continue
            pu = pos.get(i, ids[i] if i < len(ids) else -1)
            tu = int(pack[pu]) if 0 <= pu < len(pack) else -1
            utts[-1].append(tu)
            if s.get("w"):
                cur = [norm_word(s["w"]), [], [], None, None]
                words.append(cur)
            if cur is None:
                continue
            cur[1].append(s["nm"])
            cur[2].append(tu)
            if i in spans:
                a, b = spans[i][0] / sr, spans[i][1] / sr
                cur[3] = a if cur[3] is None else min(cur[3], a)
                cur[4] = b if cur[4] is None else max(cur[4], b)
    return text, words, utts


def texts():
    con = sqlite3.connect(f"file:{paths.CORPUS_DB.as_posix()}?mode=ro", uri=True)
    return con.execute("select text, count(*) n from cues where speaker = 'Tom' and text is not null and "
                       "length(text) > 3 group by text order by n desc").fetchall()


def breaks(uids, contig):
    """Joins inside the word that are not u -> u+1 within one recording (unmapped units always break)."""
    return sum(1 for a, b in zip(uids, uids[1:]) if a < 0 or b < 0 or b != a + 1 or not contig[b])


def main():
    MAX_TEXTS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    OUT = paths.data_path(sys.argv[2] if len(sys.argv) > 2 else "patchwork")
    JOBS = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    OUT.mkdir(parents=True, exist_ok=True)
    rows = texts()
    print(f"{len(rows):,} distinct Tom texts, {sum(n for _, n in rows):,} takes; rendering the top {MAX_TEXTS} "
          f"({sum(n for _, n in rows[:MAX_TEXTS]):,} takes)")
    cache = OUT / "renders.jsonl"
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["text"]] = r["words"]
    todo = [t for t, _ in rows[:MAX_TEXTS] if t not in done]
    if todo:
        with ProcessPoolExecutor(JOBS) as ex, cache.open("a", encoding="utf-8") as fh:
            futs = [ex.submit(job, t) for t in todo]
            for f in tqdm(as_completed(futs), total=len(futs), desc="render"):
                try:
                    t, words, _ = f.result()
                except Exception as e:  # noqa: BLE001
                    print(f"render failed: {e}")
                    continue
                done[t] = words
                fh.write(json.dumps({"text": t, "words": words}) + "\n")
                fh.flush()
    contig = voicedb.contiguous()
    wb = json.loads((OUT / "wayback_words.json").read_text(encoding="utf-8")) \
        if (OUT / "wayback_words.json").exists() else {}
    stats = collections.defaultdict(lambda: {"n": 0, "exp": 0, "brk": 0, "hp": 0, "chains": collections.Counter()})
    for t, takes in rows[:MAX_TEXTS]:
        for w, names, uids, *_ in done.get(t, []):
            if not w or len(uids) < 2:
                continue
            s = stats[w]
            s["n"] += 1
            s["exp"] += takes
            s["brk"] += breaks(uids, contig)
            s["hp"] += len(uids)
            s["chains"][" ".join(map(str, uids))] += 1
    rank = []
    for w, s in stats.items():
        mb = s["brk"] / s["n"]
        chain, cn = s["chains"].most_common(1)[0]
        ref = wb.get(w)
        excess = mb - ref["breaks"] if ref and ref["n"] >= 5 else None
        rank.append({"word": w, "exposure": s["exp"], "renders": s["n"], "halfphones": s["hp"] / s["n"],
                     "breaks": mb, "breaks_215": ref["breaks"] if ref else None, "n_215": ref["n"] if ref else 0,
                     "excess": excess, "score": s["exp"] * (excess if excess is not None else mb),
                     "distinct_chains": len(s["chains"]), "top_chain": chain, "top_chain_share": cn / s["n"]})
    rank.sort(key=lambda r: -r["score"])
    (OUT / "rank.json").write_text(json.dumps(rank, indent=1), encoding="utf-8")
    covered = sum(n for t, n in rows[:MAX_TEXTS] if t in done)
    print(f"{len(rank):,} words from {sum(t in done for t, _ in rows[:MAX_TEXTS])} texts "
          f"({covered:,} of {sum(n for _, n in rows):,} takes). Exposure = takes hearing the word in rendered texts.")
    for title, sel in (("with 2.1.5 reference (>= 5 Wayback occurrences): exposure x excess breaks",
                        [r for r in rank if r["excess"] is not None]),
                       ("no 2.1.5 reference: exposure x AT&T breaks", [r for r in rank if r["excess"] is None])):
        print(f"\nTop 25 {title}")
        print(f"{'word':>16s} {'exposure':>8s} {'renders':>7s} {'hp':>5s} {'AT&T':>5s} {'2.1.5':>5s} {'n215':>5s} "
              f"{'excess':>6s} {'chains':>6s}")
        for r in sel[:25]:
            b2 = f"{r['breaks_215']:5.2f}" if r["breaks_215"] is not None else "    -"
            ex = f"{r['excess']:6.2f}" if r["excess"] is not None else "     -"
            print(f"{r['word']:>16s} {r['exposure']:8d} {r['renders']:7d} {r['halfphones']:5.1f} {r['breaks']:5.2f} "
                  f"{b2} {r['n_215']:5d} {ex} {r['distinct_chains']:6d}")


if __name__ == "__main__":
    main()
