"""Find recordings of a phone sequence in a Speechify voice (half-phone labels collapsed to phones along contiguous
units), then score a clip span against each: short windows (a few pitch periods, WSOLA-robust) matched inside the
candidate's audio +- PAD; per candidate the best time-ordered chain of window hits.
  python tools/word_runs.py CLIP.wav T0 T1 "r ey d aa r" [--voice DIR] [--pad 0.25] [--win 32] [--hop 8] [--show 12]"""
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import engine as M  # noqa: E402
from mtcuf import voicedb  # noqa: E402
from clip_scan import voice_table  # noqa: E402
from clip_wsola import opt  # noqa: E402
from splice_sources import load8  # noqa: E402


def phone_runs(ut, seq):
    """[(first uid, last uid)] of contiguous unit stretches whose collapsed phone labels contain SEQ."""
    st, du = ut["start"], ut["dur"]
    n = len(st)
    cont = np.r_[False, (st[1:] >= 0) & (np.abs(st[1:] - st[:-1] - du[:-1]) < 8)]
    lab = [ut["phone"].get(u, "?") for u in range(n)]
    out = []
    u = 0
    while u < n:
        v = u
        while v + 1 < n and cont[v + 1]:
            v += 1
        ph, owner = [], []
        for k in range(u, v + 1):
            if not ph or ph[-1] != lab[k] or (owner and k - owner[-1][-1] > 1):
                ph.append(lab[k])
                owner.append([k])
            else:
                owner[-1].append(k)
        L = len(seq)
        for i in range(len(ph) - L + 1):
            if ph[i:i + L] == seq:
                out.append((owner[i][0], owner[i + L - 1][-1]))
        u = v + 1
    return out


def chain(hits):
    """hits [(clip_pos, rec_pos, ncc)] -> best chain ascending in both (sum ncc)."""
    hits.sort()
    best, prev = [], []
    for j, (c, r, v) in enumerate(hits):
        b, bp = v, -1
        for m in range(j):
            if hits[m][0] < c and hits[m][1] < r and best[m] + v > b:
                b, bp = best[m] + v, m
        best.append(b)
        prev.append(bp)
    j = int(np.argmax(best))
    out = []
    while j >= 0:
        out.append(hits[j])
        j = prev[j]
    return best[int(np.argmax(best))], out[::-1]


def main():
    a = sys.argv[1:]
    vdir = opt(a, "--voice", None, str)
    pad = int(opt(a, "--pad", 0.25, float) * 8000)
    W = int(opt(a, "--win", 32.0, float) * 8)
    H = int(opt(a, "--hop", 8.0, float) * 8)
    show = opt(a, "--show", 12, int)
    clip, t0, t1, seq = a[0], float(a[1]), float(a[2]), a[3].split()
    x = load8(clip)
    if vdir:
        pcm, ut = voice_table(vdir)
    else:
        pcm, ut = np.asarray(voicedb.tom8(), np.float64), voicedb.unit_table()
    runs = phone_runs(ut, seq)
    print(f"{len(runs)} recordings of '{' '.join(seq)}'")
    starts = list(range(int(t0 * 8000), int(t1 * 8000) - W + 1, H))
    res = []
    for u0, u1 in runs:
        lo = max(0, int(ut["start"][u0]) - pad)
        hi = int(ut["start"][u1] + ut["dur"][u1]) + pad
        seg = M.bandpass(pcm[lo:hi])
        e = np.sqrt(np.maximum(np.convolve(seg ** 2, np.ones(W), "valid"), 1e-9))
        hits = []
        for s0 in starts:
            t = x[s0:s0 + W] - x[s0:s0 + W].mean()
            t = t / (np.linalg.norm(t) + 1e-12)
            v = np.abs(ss.fftconvolve(seg, t[::-1], "valid")) / e
            for k in np.argsort(-v)[:3]:
                hits.append((s0, lo + int(k), float(v[k])))
        hits = [h for h in hits if h[2] >= 0.8]
        if not hits:
            continue
        sc, ch = chain(hits)
        res.append((sc, u0, u1, ch))
    res.sort(key=lambda r: -r[0])
    for sc, u0, u1, ch in res[:show]:
        labs = " ".join(ut["phone"].get(u, "?") for u in range(u0, u1 + 1))
        cov = (ch[-1][0] - ch[0][0] + W) / 8000
        mean = np.mean([h[2] for h in ch])
        print(f"\nscore {sc:6.2f}  uids {u0}..{u1} [{labs}]  {len(ch)} windows, mean NCC {mean:.3f}, "
              f"clip {ch[0][0] / 8000:.3f}-{(ch[-1][0] + W) / 8000:.3f} s ({cov:.3f} s)")
        print("   " + "  ".join(f"{c / 8000:.3f}->{voicedb.uid_at(ut, r)}{v:.2f}" for c, r, v in ch[::2]))


if __name__ == "__main__":
    main()
