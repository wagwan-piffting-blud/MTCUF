"""Multi-take coherent consensus on real archive takes. Units located in >= MIN_TAKES takes (landmark runs that >= AGREE
takes share): cut each take at the unit's common region (+-LAG), band-pass, align every take to the reference take
(the highest-vote run) by cross-correlation with polarity, average, then score truth vs same-label rivals by max |NCC|
on the average. Repeated with K = 1, 3, 5, all takes (random subsets including the reference).
  python coherence_multi.py CLIPDIR VS.json [MINV=6] [AGREE=3] [MIN_TAKES=3]"""
import collections
import os
import sys

ARGS = sys.argv[1:]
os.environ.setdefault("CM_ARGS", "|".join(ARGS))
ARGS = os.environ["CM_ARGS"].split("|")
sys.argv = ["coherence_test.py"]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import coherence_test as C  # noqa: E402

CLIPS, VS = ARGS[0], ARGS[1]
MINV = int(ARGS[2]) if len(ARGS) > 2 else 6
AGREE = int(ARGS[3]) if len(ARGS) > 3 else 3
MIN_TAKES = int(ARGS[4]) if len(ARGS) > 4 else 3
KS = (1, 3, 5, 0)
LAG = C.LAG


def locate(items):
    """unit -> list of (stem, clip sample of unit-region start a, a, b, votes)."""
    st, du = C.G["st"], C.G["du"]
    per = collections.defaultdict(list)
    for stem, runs, _ in items:
        for r in runs:
            (c0, c1), (s0, s1) = r["clip_t"], r["src"]
            seen = set()
            for s in range(s0, s1, 40):
                u = C.uid_at(s)
                if u < 0 or u in seen:
                    continue
                seen.add(u)
                a, b = max(s0, int(st[u])), min(s1, int(st[u] + du[u]))
                if b - a >= C.MINLEN // 2:
                    per[int(u)].append((stem, c0 + (a - s0), a, b, r["votes"]))
    return per


def job(item):
    u, locs, seed = item
    rng = np.random.default_rng(seed)
    st, du, x = C.G["st"], C.G["du"], C.G["x"]
    best = {}
    for stem, ca, a, b, v in locs:
        if stem not in best or v > best[stem][4]:
            best[stem] = (stem, ca, a, b, v)
    locs = sorted(best.values(), key=lambda t: -t[4])
    a = max(t[2] for t in locs)
    b = min(t[3] for t in locs)
    n = b - a
    if n < C.MINLEN or len(locs) < MIN_TAKES:
        return None
    segs = []
    for stem, ca, a0, b0, v in locs:
        y, _ = sf.read(Path(CLIPS) / f"{stem}.wav", dtype="float32")
        c = ca + (a - a0)
        lo, hi = c - 2 * LAG, c + n + 2 * LAG
        if lo < 0 or hi > len(y):
            continue
        segs.append(C.bp(y)[lo:hi])
    if len(segs) < MIN_TAKES:
        return None
    ref = segs[0]
    core = ref[LAG:LAG + n + 2 * LAG]
    aligned = [ref[LAG:LAG + n + 2 * LAG]]
    for s in segs[1:]:
        cc = np.correlate(s, core / (np.linalg.norm(core) + 1e-12), "valid")
        k = int(np.argmax(np.abs(cc)))
        sgn = np.sign(cc[k]) or 1.0
        w = s[k:k + n + 2 * LAG] * sgn
        aligned.append(w / (np.linalg.norm(w) + 1e-12) * np.linalg.norm(core))
    off = a - int(st[u])
    pool = C.G["pools"].get(C.G["lab"][u], np.array([], int))
    pool = pool[(pool != u) & (du[pool] >= off + n)]
    if len(pool) < 5:
        return None
    alts = rng.choice(pool, min(C.N_ALT, len(pool)), replace=False)

    def tpl(v):
        s = int(st[v]) + off
        lo = max(0, s - 200)
        return C.bp(x[lo:s + n + 200])[s - lo:][:n]

    T = {int(v): tpl(v) for v in [u] + list(alts)}
    out = {"u": u, "takes": len(aligned), "n": n}
    for K in KS:
        kk = len(aligned) if K == 0 else min(K, len(aligned))
        idx = [0] + list(rng.choice(np.arange(1, len(aligned)), kk - 1, replace=False)) if kk > 1 else [0]
        avg = np.mean([aligned[i] for i in idx], 0)
        t = C.max_ncc(T[u], avg)
        al = np.array([C.max_ncc(T[int(v)], avg) for v in alts])
        out[f"K{K}"] = {"truth": t, "alt_max": float(al.max()), "z": float((t - al.mean()) / (al.std() + 1e-9)),
                        "beat": bool(t > al.max()), "k": kk}
    return out


def main():
    C.init()
    items = C.runs_for(VS, MINV, AGREE)
    per = locate(items)
    work = [(u, locs, i) for i, (u, locs) in enumerate(per.items()) if len({l[0] for l in locs}) >= MIN_TAKES]
    C.G.clear()
    with ProcessPoolExecutor(20, initializer=C.init) as ex:
        res = [r for r in ex.map(job, work) if r]
    print(f"{len(res)} units with >= {MIN_TAKES} takes (median takes {np.median([r['takes'] for r in res]):.0f}, "
          f"median region {np.median([r['n'] for r in res]) / 8:.0f} ms)")
    for K in KS:
        v = [r[f"K{K}"] for r in res]
        print(f"  K={'all' if K == 0 else K:>3}: truth beats all rivals {np.mean([t['beat'] for t in v]):6.1%}   "
              f"truth NCC {np.median([t['truth'] for t in v]):.3f}  best rival {np.median([t['alt_max'] for t in v]):.3f}  "
              f"z {np.median([t['z'] for t in v]):.2f}")


if __name__ == "__main__":
    main()
