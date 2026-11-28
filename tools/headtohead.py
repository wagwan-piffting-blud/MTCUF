"""Decoder-free head-to-head: which contiguous tom8 run is in each take? Every run is one WSOLA-scaled template
(rho grid) searched by full-clip NCC in a window after the anchor; no join slack, no contiguity bonus.
  python tools/headtohead.py SPEC.json REPORT A0:A1 B0:B1 [C0:C1 ...] [--split K]
REPORT = phase_b output name (takes + their decoded unit at position K, default 10)."""
import collections
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

SPLIT = 10
if "--split" in sys.argv:
    i = sys.argv.index("--split")
    SPLIT = int(sys.argv[i + 1])
    del sys.argv[i:i + 2]
SPEC = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
CUES = paths.data_path(SPEC["cues"])
REPORT = json.loads((CUES / f"{sys.argv[2]}.json").read_text(encoding="utf-8"))
RUNS = [tuple(int(v) for v in a.split(":")) for a in sys.argv[3:]]
GRID = REPORT["grid"]
ST, DU, _, _ = voicedb.units()
X = voicedb.tom8()
WIN = 6000


def templates(a, b):
    s0, s1 = int(ST[a]), int(ST[b] + DU[b])
    out = {}
    for rho in GRID:
        if rho == 1.0:
            out[rho] = M.bandpass(X[s0 - 200:s1 + 200])[200:-200]
        else:
            z = M.bandpass(wsola(X[s0 - 600:s1 + 600], rho))
            pad = int(round(600 * rho))
            out[rho] = z[pad:len(z) - pad] if len(z) > 2 * pad + 400 else z
    return out


ANCHOR = templates(*SPEC["anchor"])
TPL = [templates(a, b) for a, b in RUNS]


def ncc(obs, e2, t):
    t = t.astype(np.float64)
    t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    return c / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)


def one(stem):
    y, _ = sf.read(CUES / "clips" / f"{stem}.wav", dtype="float32")
    obs = M.bandpass(y).astype(np.float64)
    e2 = np.r_[0.0, np.cumsum(obs ** 2)]
    best = (0.0, 0)
    for at in ANCHOR.values():
        c = ncc(obs, e2, at)
        p = int(np.argmax(np.abs(c)))
        if abs(c[p]) > abs(best[0]):
            best = (float(c[p]), p + len(at))
    sign, end = np.sign(best[0]), best[1]
    lo = max(0, end - 400)
    seg = obs[lo:end + WIN]
    e2s = np.r_[0.0, np.cumsum(seg ** 2)]
    res = []
    for tp in TPL:
        top = (-1.0, 1.0)
        for rho, t in tp.items():
            if len(t) >= len(seg):
                continue
            v = float((sign * ncc(seg, e2s, t)).max())
            if v > top[0]:
                top = (v, rho)
        res.append(top)
    return stem, res


def main():
    M.lib()
    takes = REPORT["takes"]
    with ThreadPoolExecutor(16) as ex:
        out = dict(ex.map(one, takes))
    names = [f"{a}-{b}" for a, b in RUNS]
    print(f"{len(out)} takes; runs: " + "  ".join(names))
    tally = collections.Counter()
    by_dec = collections.defaultdict(collections.Counter)
    margins = collections.defaultdict(list)
    for stem, res in out.items():
        w = int(np.argmax([r[0] for r in res]))
        srt = sorted(r[0] for r in res)
        tally[names[w]] += 1
        dec = takes[stem]["seq"][SPLIT]
        by_dec[dec][names[w]] += 1
        margins[names[w]].append(srt[-1] - srt[-2])
    for n in names:
        m = margins[n]
        print(f"  {n:>14s} wins {tally[n]:3d}   median margin {np.median(m) if m else 0:.3f}")
    print(f"  by decoded unit at position {SPLIT}:")
    for dec, c in sorted(by_dec.items(), key=lambda kv: -sum(kv[1].values()))[:6]:
        print(f"    {dec:>7d}: " + "  ".join(f"{n} {c[n]}" for n in names))
    print("  per take (ncc @ rho per run; decoded unit; decoder rho):")
    for stem, res in sorted(out.items(), key=lambda kv: takes[kv[0]]["rho"]):
        print(f"    {stem:>8s} " + "  ".join(f"{v:.3f}@{r:.2f}" for v, r in res) +
              f"   dec {takes[stem]['seq'][SPLIT]} @ {takes[stem]['rho']:.2f}")


if __name__ == "__main__":
    main()
