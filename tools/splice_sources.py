"""Is a splice cut from a set of takes? Every 200 ms window of the splice (hop 100 ms) is matched (|NCC|, 8 kHz,
band-passed) against every take; prints the best take and NCC per window.
  python tools/splice_sources.py SPLICE.wav CLIPDIR"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402


def load8(p):
    x, sr = sf.read(p, dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != 8000:
        g = np.gcd(sr, 8000)
        x = ss.resample_poly(x, 8000 // g, sr // g)
    return M.bandpass(x).astype(np.float64)


def best(t, r):
    t = t - t.mean()
    t = t / (np.linalg.norm(t) + 1e-12)
    c = ss.fftconvolve(r, t[::-1], "valid")
    e = np.sqrt(np.maximum(np.convolve(r ** 2, np.ones(len(t)), "valid"), 1e-9))
    v = np.abs(c) / e
    k = int(np.argmax(v))
    return float(v[k]), k


def main():
    s = load8(sys.argv[1])
    takes = {p.stem: load8(p) for p in sorted(Path(sys.argv[2]).glob("*.wav"))}
    W, H = 1600, 800

    def one(a):
        res = [(best(s[a:a + W], r), stem) for stem, r in takes.items() if len(r) > W]
        (v, k), stem = max(res, key=lambda z: z[0][0])
        second = sorted(z[0][0] for z in res)[-2]
        return a, stem, v, k, second

    with ThreadPoolExecutor(16) as ex:
        rows = list(ex.map(one, range(0, len(s) - W + 1, H)))
    for a, stem, v, k, second in rows:
        print(f"  splice {a / 8000:5.2f}-{(a + W) / 8000:5.2f} s  best {stem:>9s} at {k / 8000:6.2f} s  |NCC| {v:.3f}  "
              f"(next take {second:.3f})")


if __name__ == "__main__":
    main()
