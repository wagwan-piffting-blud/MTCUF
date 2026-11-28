"""Generate an MTCUF Phase B spec for one word, automatically.
  1. 2.1.5's pronunciation: the most common phone string for the word in the Wayback .fe files (2.1.5's own front
     end); two half-phone positions per phone, flaps allowed (t/d <-> dx).
  2. Anchor candidates: contiguous tom8 runs 2.1.5 plays inside the word, from the Wayback landmark runs (constant-
     offset segments, tools/wayback_breaks) at the TextGrid word times, mapped to tom8 uids; a candidate's labels must
     match the word's half-phones at some position. Support = occurrences containing it.
  3. CRS takes: an even spread of up to MAX_TAKES cues (tools/cut_cues.py).
  4. The best-supported and the earliest-starting candidates are located in every take with WSOLA-scaled templates
     over the rho grid; among those found (|NCC| >= 0.3) in nearly as many takes as the best (-5 points), the
     earliest-starting is the anchor. Positions = the word's half-phones after it.
  5. Reference: AT&T Tom's current chain for the word (data/patchwork/renders.jsonl), when its length matches.
  python tools/make_spec.py WORD [MAX_TAKES=200] [N_CAND=4] [CUES_DIR] [SPEC_NAME]
      -> specs/<SPEC_NAME or word>.json, data/<CUES_DIR or cues/tom_<word>>/"""
import collections
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402
import wayback_breaks as WB  # noqa: E402

PY = r"C:\Program Files\Python312\python.exe"
REPO = Path(__file__).resolve().parents[1]
GRID = sorted(set(np.round(np.arange(0.84, 1.36 + 1e-9, 0.04), 3).tolist()) | {1.0})
FLAP = {"t": {"t", "dx"}, "d": {"d", "dx"}, "dx": {"dx", "t", "d"}}
FE_WORD = re.compile(r"<(\S+) \(\?d,\d+\)[^\[]*\[([^\]]*)\]")
FE_PHONE = re.compile(r"([a-z]+)\(p")
MIN_RUN, MAX_RUN = 3, 8


def pronunciation(word):
    c = collections.Counter()
    for fe in WB.TG.glob("*.fe"):
        for w, body in FE_WORD.findall(fe.read_text(encoding="utf-8", errors="replace")):
            if w.lower() == word:
                c[tuple(FE_PHONE.findall(body))] += 1
    return c


def occurrence_runs(word, ut, contig):
    """Per Wayback occurrence of the word: contiguous tom8 uid runs 2.1.5 played inside it."""
    vs = {s: runs for s, _, runs in json.loads(WB.VS.read_text(encoding="utf-8"))}
    occ = []
    for s, runs in vs.items():
        tg = WB.TG / f"{s}.TextGrid"
        if not tg.exists():
            continue
        ws = [(t0, t1) for w, t0, t1 in WB.words(tg) if "".join(re.findall(r"[a-z0-9']+", w)) == word]
        if not ws:
            continue
        segs = WB.segments(runs)
        for t0, t1 in ws:
            a, b = int(t0 * WB.SR), int(t1 * WB.SR)
            found = []
            for c0, c1, off in segs:
                lo, hi = max(a, c0), min(b, c1)
                if hi - lo < WB.MIN_OVL:
                    continue
                us = sorted({voicedb.uid_at(ut, x + off) for x in range(lo, hi, 20)} - {-1})
                run = [us[0]] if us else []
                for u in us[1:]:
                    if u == run[-1] + 1 and contig[u]:
                        run.append(u)
                    else:
                        found.append(run)
                        run = [u]
                if run:
                    found.append(run)
            occ.append([r for r in found if r])
    return occ


def candidates(occ, hp, labs, lab):
    """Sub-runs of MIN_RUN..MAX_RUN units whose labels match hp (half-phone label sets) at some start position."""
    sup = collections.Counter()
    for runs in occ:
        seen = set()
        for r in runs:
            for i in range(len(r)):
                for n in range(MIN_RUN, min(MAX_RUN, len(r) - i) + 1):
                    seen.add((r[i], r[i + n - 1]))
        sup.update(seen)
    out = []
    for (a, b), n in sup.items():
        ls = [labs[lab[u]] if lab[u] >= 0 else "?" for u in range(a, b + 1)]
        for s in range(len(hp) - len(ls) - 1):
            if all(l in hp[s + i] for i, l in enumerate(ls)):
                out.append({"anchor": [a, b], "start": s, "support": n, "labels": ls})
                break
    # prefer support, then anchors that leave more of the word to decode, then longer anchors
    out.sort(key=lambda c: (-c["support"], c["start"], -(c["anchor"][1] - c["anchor"][0])))
    return out


def stretched(a0, a1, st, du, x):
    s0, s1 = int(st[a0]), int(st[a1] + du[a1])
    out = []
    for rho in GRID:
        if rho == 1.0:
            out.append(M.bandpass(x[s0 - 200:s1 + 200])[200:-200])
        else:
            z = M.bandpass(wsola(x[s0 - 600:s1 + 600], rho))
            pad = int(round(600 * rho))
            out.append(z[pad:len(z) - pad] if len(z) > 2 * pad + 400 else z)
    return out


def anchor_hits(cand, clips, st, du, x):
    tpls = stretched(*cand["anchor"], st, du, x)

    def one(p):
        y, _ = sf.read(p, dtype="float32")
        obs = M.bandpass(y).astype(np.float64)
        e2 = np.r_[0.0, np.cumsum(obs ** 2)]
        best = 0.0
        for t in tpls:
            if len(t) >= len(obs):
                continue
            t = t.astype(np.float64)
            t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
            c = ss.fftconvolve(obs, t[::-1], "valid") / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)
            best = max(best, float(np.abs(c).max()))
        return best

    with ThreadPoolExecutor(16) as ex:
        v = np.array(list(ex.map(one, clips)))
    return float(np.mean(v >= 0.3)), float(np.median(v))


def att_ref(word, n_hp):
    f = paths.data_path("patchwork") / "renders.jsonl"
    c = collections.Counter()
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            for w, names, uids, *_ in json.loads(line)["words"]:
                if w == word and len(uids) == n_hp:
                    c[tuple(uids)] += 1
    return list(c.most_common(1)[0][0]) if c else None


def main():
    word = sys.argv[1].lower()
    max_takes = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    n_cand = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    cues_override = sys.argv[4] if len(sys.argv) > 4 else None
    out_name = sys.argv[5] if len(sys.argv) > 5 else None
    st, du, lab, labs = voicedb.units()
    ut = voicedb.unit_table()
    contig = voicedb.contiguous()
    pr = pronunciation(word)
    if not pr:
        sys.exit(f"{word}: not in any Wayback .fe")
    phones, npr = pr.most_common(1)[0]
    hp = [FLAP.get(p, {p}) for p in phones for _ in (0, 1)]
    print(f"{word}: 2.1.5 pronunciation /{' '.join(phones)}/ ({npr} of {sum(pr.values())} .fe occurrences; "
          f"variants {len(pr)})")
    occ = occurrence_runs(word, ut, contig)
    cands = candidates(occ, hp, labs, lab)
    print(f"  {len(occ)} Wayback occurrences with landmark segments; {len(cands)} anchor candidates")
    if not cands:
        sys.exit(f"{word}: no anchor candidate")
    cues = cues_override or f"cues/tom_{re.sub(r'[^a-z0-9]', '_', word)}"
    cdir = paths.data_path(cues)
    if not (cdir / "cues.json").exists():
        subprocess.run([PY, str(REPO / "tools" / "cut_cues.py"), rf"\b{word}\b", "Tom", cues, "250", str(max_takes)],
                       check=True)
    clips = sorted((cdir / "clips").glob("*.wav"))
    M.lib()
    x = voicedb.tom8()
    # test the best-supported candidates plus the earliest-starting ones with real support
    strong = [c for c in cands if c["support"] >= 0.2 * cands[0]["support"]]
    test = cands[:n_cand] + sorted(strong, key=lambda c: (c["start"], -c["support"]))[:n_cand]
    test = list({tuple(c["anchor"]): c for c in test}.values())
    for c in test:
        rate, med = anchor_hits(c, clips, st, du, x)
        c.update({"hit_rate": rate, "median_ncc": med})
        print(f"  anchor {c['anchor'][0]}-{c['anchor'][1]} [{' '.join(c['labels'])}] at half-phone {c['start']}: "
              f"support {c['support']}/{len(occ)}, found in {rate:.0%} of {len(clips)} takes (median |NCC| {med:.2f})")
    # among anchors found in (nearly) as many takes as the best, take the one leaving the most positions to decode
    top = max(c["hit_rate"] for c in test)
    best = min((c for c in test if c["hit_rate"] >= top - 0.05), key=lambda c: (c["start"], -c["support"]))
    end = best["start"] + best["anchor"][1] - best["anchor"][0] + 1
    labels = [sorted(s) for s in hp[end:]]
    spec = {"cues": cues, "word": word, "pronunciation": list(phones), "anchor": best["anchor"],
            "anchor_start": best["start"], "anchor_hit_rate": best["hit_rate"], "labels": labels, "ref": {}}
    ref = att_ref(word, len(hp))
    if ref:
        spec["ref"]["ATT"] = ref[end:]
    out = REPO / "specs" / f"{out_name or re.sub(r'[^a-z0-9]', '_', word)}.json"
    out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"  -> {out}: anchor {best['anchor']} covers half-phones {best['start']}-{end - 1}; decode {len(labels)} "
          f"positions {' '.join('/'.join(l) for l in labels)}" + ("" if ref else "; no AT&T reference"))


if __name__ == "__main__":
    main()
