"""Render texts with the vtpaul Rust engine and compare each render with a target WAV (sample-exact and best NCC).
  python research/vtpaul/render_cmp.py TARGET.wav OUTDIR "TEXT" ["TEXT" ...]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import scipy.signal as ss

EXE = Path.home() / "Documents" / "vtpaul" / "vtpaul-rs" / "target" / "release" / "vtpaul.exe"
DATA = r"C:\Program Files (x86)\NWSPaulNumber2"


def render(text, out):
    subprocess.run([str(EXE), "--data", DATA, "-o", str(out), text], check=True)
    y, sr = sf.read(out, dtype="int16")
    return y


def compare(x, y):
    """Exact match after the best integer shift, and the peak normalised cross-correlation."""
    xf, yf = x.astype(np.float64), y.astype(np.float64)
    c = ss.correlate(xf, yf, "full")
    k = int(np.argmax(np.abs(c)))
    shift = k - (len(yf) - 1)
    a0, b0 = max(0, shift), max(0, -shift)
    n = min(len(x) - a0, len(y) - b0)
    xs, ys = x[a0:a0 + n], y[b0:b0 + n]
    ncc = float(np.dot(xs.astype(np.float64), ys) / (np.linalg.norm(xs.astype(np.float64)) * np.linalg.norm(ys.astype(np.float64)) + 1e-9))
    same = int(np.sum(xs == ys))
    return shift, ncc, same, n


def main():
    tgt, sr = sf.read(sys.argv[1], dtype="int16")
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print(f"target {len(tgt)} samples @ {sr}")
    for i, t in enumerate(sys.argv[3:]):
        y = render(t, out / f"r{i}.wav")
        shift, ncc, same, n = compare(tgt, y)
        exact = len(y) == len(tgt) and np.array_equal(y, tgt)
        print(f"[{i}] {len(y):6d} samples  shift {shift:+5d}  NCC {ncc:.4f}  identical samples {same}/{n}"
              f"{'  BIT-EXACT' if exact else ''}   {t}")


if __name__ == "__main__":
    main()
