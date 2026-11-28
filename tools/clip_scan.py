"""Where in tom8 does a stretch of a clip come from? Short windows of the clip (band-passed |NCC|, 8 kHz) are scanned
against ALL tom8 PCM, with no unit boundaries or labels assumed; per window the top peaks print with the tom8 uid they
land in. Consecutive windows that land at consistent tom8 offsets are one recording run.
--voice DIR scans another Speechify voice (DIR/<name>.vin + DIR/<name>8.vdb, e.g. en-US/crstom) instead of tom8.
  python tools/clip_scan.py CLIP.wav T0 T1 [WIN_MS=120] [HOP_MS=40] [TOP=5] [RHO=1.0,...] [--voice DIR]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import voicedb  # noqa: E402
from splice_sources import load8  # noqa: E402


_E = {}


def ncc_track(ref, r2, floor, t):
    t = t - t.mean()
    t = t / (np.linalg.norm(t) + 1e-12)
    c = ss.oaconvolve(ref, t[::-1], "valid")
    L = len(t)
    if L not in _E:
        _E[L] = np.sqrt(np.maximum(ss.oaconvolve(r2, np.ones(L), "valid"), floor * L))
    return np.minimum(np.abs(c) / _E[L], 1.0)


def voice_table(vdir):
    """(PCM float64, unit_table-shaped dict) for a Speechify voice dir holding <name>.vin + <name>8.vdb."""
    vdir = Path(vdir)
    vin = next(vdir.glob("*.vin"))
    vdb = next(vdir.glob("*8.vdb"))
    st, du, phone = voicedb.build_unit_table(vin, vdb)
    order = np.argsort(st)
    return np.asarray(voicedb.tom8_pcm(vdb), np.float64), {"start": st, "dur": du, "phone": phone,
                                                             "sorted_start": st[order], "order": order}


def main():
    a = sys.argv[1:]
    vdir = None
    if "--voice" in a:
        i = a.index("--voice")
        vdir = a[i + 1]
        del a[i:i + 2]
    clip, t0, t1 = a[0], float(a[1]), float(a[2])
    W = int(float(a[3]) * 8) if len(a) > 3 else 960
    H = int(float(a[4]) * 8) if len(a) > 4 else 320
    top = int(a[5]) if len(a) > 5 else 5
    rhos = [float(r) for r in a[6].split(",")] if len(a) > 6 else [1.0]
    x = load8(clip)
    if vdir:
        pcm, ut = voice_table(vdir)
    else:
        pcm, ut = np.asarray(voicedb.tom8(), np.float64), voicedb.unit_table()
    ref = M.bandpass(pcm)
    r2 = ref ** 2
    floor = 0.02 * float(r2.mean())
    starts = list(range(int(t0 * 8000), int(t1 * 8000) - W + 1, H))

    def one(job):
        s0, rho = job
        w = x[s0:s0 + W]
        if rho != 1.0:
            w = ss.resample(w, int(round(W * rho)))
        v = ncc_track(ref, r2, floor, w)
        pk = []
        for k in np.argsort(-v)[:top * 50]:
            if all(abs(int(k) - p) > 400 for p, _ in pk):
                pk.append((int(k), float(v[k])))
            if len(pk) == top:
                break
        return s0, rho, pk

    jobs = [(s0, r) for s0 in starts for r in rhos]
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, jobs))
    best = {}
    for s0, rho, pk in res:
        if s0 not in best or pk[0][1] > best[s0][1][0][1]:
            best[s0] = (rho, pk)
    for s0 in starts:
        rho, pk = best[s0]
        cells = []
        for k, v in pk:
            u = voicedb.uid_at(ut, k)
            lab = ut["phone"].get(u, "?")
            cells.append(f"{v:.3f}@{k:>9d} u{u}[{lab}]")
        print(f"  {s0 / 8000:5.3f}s rho {rho:.2f}: " + "  ".join(cells))


if __name__ == "__main__":
    main()
