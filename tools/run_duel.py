"""Decoder-free duel between contiguous unit runs (rigid templates are valid inside a run): each run, WSOLA-scaled over
the rho grid and band-passed, is matched by full-clip NCC in every take of a cue set; per take the higher |NCC| wins.
  python tools/run_duel.py CUES_DIR A0-A1 B0-B1 [C0-C1 ...]   (inventory = MTCUF_DATA)"""
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

GRID = sorted(set(np.round(np.arange(0.84, 1.36 + 1e-9, 0.04), 3).tolist()) | {1.0})
ST, DU, _, _ = voicedb.units()
X = voicedb.tom8()


def templates(a, b):
    s0, s1 = int(ST[a]), int(ST[b] + DU[b])
    src = np.asarray(X[s0 - 600:s1 + 1000], np.float64)
    out = []
    for rho in GRID:
        z = src if rho == 1.0 else np.asarray(wsola(src, rho), np.float64)
        pad = int(round(600 * rho))
        out.append(M.bandpass(z)[pad:pad + int(round((s1 - s0) * rho))].astype(np.float64))
    return out


def best(obs, tps):
    e2 = np.r_[0.0, np.cumsum(obs ** 2)]
    v = 0.0
    for t in tps:
        if len(t) >= len(obs):
            continue
        t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
        c = ss.fftconvolve(obs, t[::-1], "valid") / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)
        v = max(v, float(np.abs(c).max()))
    return v


def main():
    cues = Path(sys.argv[1])
    runs = [tuple(int(v) for v in r.split("-")) for r in sys.argv[2:]]
    tps = [templates(a, b) for a, b in runs]
    clips = sorted((cues / "clips").glob("*.wav"))

    def one(p):
        y, _ = sf.read(str(p), dtype="float64")
        obs = M.bandpass(y).astype(np.float64)
        return [best(obs, t) for t in tps]

    with ThreadPoolExecutor(os.cpu_count()) as ex:
        sc = np.array(list(ex.map(one, clips)))
    wins = collections.Counter(int(np.argmax(s)) for s in sc)
    for i, (a, b) in enumerate(runs):
        print(f"{a}-{b}: wins {wins[i]:4d}/{len(sc)}   median |NCC| {np.median(sc[:, i]):.3f}   p90 {np.percentile(sc[:, i], 90):.3f}")


if __name__ == "__main__":
    main()
