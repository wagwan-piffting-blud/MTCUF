"""WSOLA-robust source search: short windows (a few pitch periods) of a clip span are scanned against a voice's whole
PCM; each window keeps its TOP peaks. Speechify time-scales by re-spacing whole periods, so a stretched piece of one
recording still lands its short windows inside that recording in order. Peaks are clustered by recording offset
(within SPAN_S); a cluster's score is the summed NCC of its distinct, time-ordered windows.
  python tools/clip_wsola.py CLIP.wav T0 T1 [--voice DIR] [--win 32] [--hop 16] [--top 40] [--span 1.2] [--show 8]"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import engine as M  # noqa: E402
from mtcuf import voicedb  # noqa: E402
from clip_scan import ncc_track, voice_table  # noqa: E402
from splice_sources import load8  # noqa: E402


def opt(a, name, default, cast):
    if name in a:
        i = a.index(name)
        v = cast(a[i + 1])
        del a[i:i + 2]
        return v
    return default


def main():
    a = sys.argv[1:]
    vdir = opt(a, "--voice", None, str)
    W = int(opt(a, "--win", 32.0, float) * 8)
    H = int(opt(a, "--hop", 16.0, float) * 8)
    top = opt(a, "--top", 40, int)
    span = int(opt(a, "--span", 1.2, float) * 8000)
    nshow = opt(a, "--show", 8, int)
    clip, t0, t1 = a[0], float(a[1]), float(a[2])
    x = load8(clip)
    if vdir:
        pcm, ut = voice_table(vdir)
    else:
        pcm, ut = np.asarray(voicedb.tom8(), np.float64), voicedb.unit_table()
    ref = M.bandpass(pcm)
    r2 = ref ** 2
    floor = 0.02 * float(r2.mean())
    starts = list(range(int(t0 * 8000), int(t1 * 8000) - W + 1, H))
    ncc_track(ref, r2, floor, x[starts[0]:starts[0] + W])

    def one(s0):
        v = ncc_track(ref, r2, floor, x[s0:s0 + W])
        idx = np.argpartition(-v, top * 20)[:top * 20]
        idx = idx[np.argsort(-v[idx])]
        pk = []
        for k in idx:
            if all(abs(int(k) - p) > W for p, _ in pk):
                pk.append((int(k), float(v[k])))
            if len(pk) == top:
                break
        return s0, pk

    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(one, starts))
    pts = sorted((k, s0, v) for s0, pk in res for k, v in pk)
    clusters = []
    for i, (k, s0, v) in enumerate(pts):
        group = [p for p in pts[i:] if p[0] - k <= span]
        # best time-ordered chain: windows ascending in clip time and in recording offset (LIS by score)
        group.sort(key=lambda p: (p[1], p[0]))
        best, prev = [], []
        for j, (kk, ss, vv) in enumerate(group):
            b, bp = vv, -1
            for m in range(j):
                if group[m][1] < ss and group[m][0] < kk and best[m] + vv > b:
                    b, bp = best[m] + vv, m
            best.append(b)
            prev.append(bp)
        j = int(np.argmax(best))
        chain = []
        while j >= 0:
            chain.append(group[j])
            j = prev[j]
        clusters.append((best[int(np.argmax(best))], chain[::-1]))
    clusters.sort(key=lambda c: -c[0])
    shown = []
    print(f"{len(starts)} windows of {W / 8:.0f} ms, hop {H / 8:.0f} ms; top {top} peaks each")
    for sc, chain in clusters:
        lo = chain[0][0]
        if any(abs(lo - s) < span for s in shown):
            continue
        shown.append(lo)
        clip_cov = (chain[-1][1] - chain[0][1] + W) / 8000
        rec_cov = (chain[-1][0] - chain[0][0] + W) / 8000
        u0, u1 = voicedb.uid_at(ut, chain[0][0]), voicedb.uid_at(ut, chain[-1][0])
        print(f"\nscore {sc:6.2f}  {len(chain)} windows  clip {chain[0][1] / 8000:.3f}-{(chain[-1][1] + W) / 8000:.3f} s "
              f"({clip_cov:.3f} s) <- rec @{chain[0][0]} ({rec_cov:.3f} s, stretch {clip_cov / rec_cov:.2f})  "
              f"uids {u0}..{u1}")
        print("   " + "  ".join(f"{s / 8000:.3f}->{voicedb.uid_at(ut, k)}[{ut['phone'].get(voicedb.uid_at(ut, k), '?')}]"
                                 f"{v:.2f}" for k, s, v in chain))
        if len(shown) == nshow:
            break


if __name__ == "__main__":
    main()
