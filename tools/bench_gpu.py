"""GPU evidence: current mtcuf.dll against a reference build (default obj/ref/mtcuf_ref.dll) on identical tasks.
Bitwise comparison of mode 0 (max) and mode 1 (full maps), plus timing.
  python tools/bench_gpu.py [REF_DLL] [NTASK=2000000] [NLAG=4000]"""
import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402


def load_ref(path):
    L = C.CDLL(str(path))
    L.mt_open.argtypes = [C.c_char_p, C.c_char_p, M._d, C.c_int]
    L.mt_error.restype = C.c_char_p
    L.mt_evidence.argtypes = [M._f, C.c_longlong, C.c_int, M._i, M._q, M._i, M._f, C.c_int, C.c_void_p, M._f]
    if L.mt_open(str(paths.TOM8).encode(), str(paths.UNITS).encode(), np.ascontiguousarray(M.SOS, np.float64),
                 len(M.SOS)):
        raise RuntimeError(L.mt_error().decode())
    return L


def run(L, obs, unit, w0, nlag, sign, full):
    if full:
        off = np.r_[0, np.cumsum(nlag, dtype=np.int64)][:-1].astype(np.int64)
        out = np.empty(int(nlag.sum()), np.float32)
        t0 = time.time()
        rc = L.mt_evidence(obs, len(obs), len(unit), unit, w0, nlag, sign, 1, off.ctypes.data, out)
    else:
        out = np.empty(len(unit), np.float32)
        t0 = time.time()
        rc = L.mt_evidence(obs, len(obs), len(unit), unit, w0, nlag, sign, 0, None, out)
    dt = time.time() - t0
    if rc:
        raise RuntimeError(L.mt_error().decode())
    return out, dt


def main():
    ref = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.REPO / "obj" / "ref" / "mtcuf_ref.dll"
    ntask = int(sys.argv[2]) if len(sys.argv) > 2 else 2_000_000
    nl = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    clips = sorted((paths.DATA / "cues" / "tom_transmitted" / "clips").glob("*.wav"))[:40]
    obs = M.bandpass(np.concatenate([sf.read(c, dtype="float32")[0] for c in clips]))
    rng = np.random.default_rng(7)
    st, du, _, _ = voicedb.units()
    cand = np.where((du >= 40) & (du <= 4000) & (st >= 0))[0]
    unit = rng.choice(cand, ntask).astype(np.int32)
    w0 = rng.integers(-200, len(obs) - nl, ntask).astype(np.int64)
    nlag = rng.integers(nl // 2, nl + 1, ntask).astype(np.int32)
    sign = np.where(rng.random(ntask) < 0.5, -1.0, 1.0).astype(np.float32)
    new, old = M.lib(), load_ref(ref)
    for full in (False, True):
        n = ntask if not full else ntask // 20
        args = (obs, unit[:n], w0[:n], nlag[:n], sign[:n], full)
        run(new, *args)
        a, ta = run(new, *args)
        b, tb = run(old, *args)
        same = np.array_equal(a.view(np.int32), b.view(np.int32))
        print(f"mode {int(full)}: {n:,} tasks x ~{nl * 3 // 4} lags: new {ta:.2f} s vs ref {tb:.2f} s (x{tb / ta:.2f}); "
              f"{'BITWISE IDENTICAL' if same else f'DIFFERENT (max |diff| {np.nanmax(np.abs(a - b)):.3g})'}")


if __name__ == "__main__":
    main()
