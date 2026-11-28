"""Score candidate unit chains for one word of a clip by waveform coherence. Each chain's units must land in order
inside [T0, T1] (any spacing, so slowed stations work); score = best ordered sum of per-unit evidence (DP), with each
unit's placement printed.
  python tools/run_score.py CLIP.wav T0 T1 NAME=u1,u2,... [NAME=A-B ...]"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine, voicedb  # noqa: E402


def chain(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = (int(v) for v in part.split("-"))
            out += list(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def main():
    clip, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    chains = [(a.split("=", 1)[0], chain(a.split("=", 1)[1])) for a in sys.argv[4:]]
    y, sr = sf.read(clip, dtype="float32")
    obs = engine.bandpass(y)
    a, n = int(t0 * sr), int((t1 - t0) * sr)
    _, du, lab, labs = voicedb.units()
    res = []
    for sgn in (1.0, -1.0):
        for name, us in chains:
            maps, off = engine.evidence(obs, us, np.full(len(us), a), np.full(len(us), n), sgn, full=True)
            M = np.stack([maps[o:o + n] for o in off])
            # ordered placement: unit k starts after unit k-1 ends (start + its duration)
            best = M[0].copy()
            arg = [np.arange(n)]
            for k in range(1, len(us)):
                L = int(du[us[k - 1]])
                prev = np.full(n, -1e30)
                prev[L:] = np.maximum.accumulate(best)[:-L] if L < n else -1e30
                pa = np.zeros(n, int)
                if L < n:
                    pa[L:] = np.array([int(np.argmax(best[:i - L + 1])) for i in range(L, n)])
                best = prev + M[k]
                arg.append(pa)
            k_end = int(np.argmax(best))
            pos = [k_end]
            for k in range(len(us) - 1, 0, -1):
                pos.append(int(arg[k][pos[-1]]))
            pos = pos[::-1]
            ev = [float(M[k][p]) for k, p in enumerate(pos)]
            res.append((float(best[k_end]), name, sgn, us, pos, ev))
    for sc, name, sgn, us, pos, ev in sorted(res, key=lambda r: -r[0])[:2 * len(chains)]:
        print(f"{name:10s} pol {'+' if sgn > 0 else '-'}  total {sc:6.2f}   " +
              " ".join(f"{labs[lab[u]]}:{e:.1f}@{(a + p) / sr:.3f}" for u, p, e in zip(us, pos, ev)))


if __name__ == "__main__":
    main()
