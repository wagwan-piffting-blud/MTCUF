"""Per-take speed estimate by forward model: for the clip's strongest landmark runs, the surrounding tom8 audio
(run +-PAD source samples) is time-scaled with the engine-geometry WSOLA at every rho on a grid, and correlated with
the clip near the run's position. Each run votes for the rho with the highest NCC; the take's rho = their consensus.
  python research/rho_probe.py VS.json STEM CLIP.wav [MIN_VOTES=12] [RHO0=0.80] [RHO1=1.40] [STEP=0.01]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

PAD, SEARCH = 2400, 4000


def main():
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rs = next(r for s, _, r in rows if s == sys.argv[2])
    y, _ = sf.read(sys.argv[3], dtype="float32")
    minv = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    grid = np.arange(float(sys.argv[5]) if len(sys.argv) > 5 else 0.80,
                     (float(sys.argv[6]) if len(sys.argv) > 6 else 1.40) + 1e-9,
                     float(sys.argv[7]) if len(sys.argv) > 7 else 0.01)
    obs = engine.bandpass(y).astype(np.float64)
    x = voicedb.tom8()
    picks = []
    for r in sorted((r for r in rs if r["votes"] >= minv), key=lambda r: -r["votes"]):
        (c0, _), (s0, s1) = r["clip_t"], r["src"]
        src = np.asarray(x[s0 - PAD:s1 + PAD], np.float64)
        best = (-1.0, None)
        curve = []
        for rho in grid:
            t = engine.bandpass(wsola(src, rho)).astype(np.float64)
            t = t[200:-200]
            t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
            c = int(c0 - PAD * rho) + 200
            w = obs[max(0, c - SEARCH):c + len(t) + SEARCH]
            if len(w) <= len(t):
                curve.append(0.0)
                continue
            cc = np.correlate(w, t, "valid")
            e = np.sqrt(np.convolve(w * w, np.ones(len(t)), "valid")) + 1e-9
            v = float(np.max(np.abs(cc / e)))
            curve.append(v)
            if v > best[0]:
                best = (v, float(rho))
        curve = np.array(curve)
        at1 = curve[np.argmin(np.abs(grid - 1.0))]
        picks.append(best[1])
        print(f"  t {c0 / 8000:6.2f} s votes {r['votes']:3d}: best rho {best[1]:.2f} (NCC {best[0]:.3f}; at 1.00 "
              f"{at1:.3f}; median over grid {np.median(curve):.3f})")
    p = np.array(picks)
    h, e = np.histogram(p, bins=np.arange(grid[0] - 0.005, grid[-1] + 0.01, 0.02))
    k = int(np.argmax(h))
    print(f"take rho (mode of {len(p)} runs, 0.02 bins): {e[k] + 0.01:.2f}  ({h[k]} runs); median {np.median(p):.3f}")


if __name__ == "__main__":
    main()
