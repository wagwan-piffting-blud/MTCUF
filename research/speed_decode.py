"""Speed as a hidden variable of the tiling decoder. Phase A segments (2.1.5 Wayback, truth = landmark runs; or
synthetic two-run joins with PA3_SPLICE=1) are time-scaled with the engine-geometry WSOLA at RHO_TRUE, put through the
channel, scored with whole-unit coherent evidence (mtcuf GPU engine), then decoded at every RHO_HYP on a grid:
durations round(dur * rho), joins slip +-D (non-contiguous) / +-DC (contiguous u -> u+1, which earn BETA).
Reports: recovered rho, exact-sequence and per-position accuracy at the recovered rho, at rho = 1 (naive) and at the
true rho (oracle).
  python research/speed_decode.py [N_SEG=120] [SEV=1.0] [RHOS_TRUE=0.9,1.0,1.15,1.3] [EXTRA=30]"""
import os
import sys

ARGS = sys.argv[1:]
os.environ.setdefault("SD_ARGS", "|".join(ARGS))
ARGS = [a for a in os.environ["SD_ARGS"].split("|") if a]
N_SEG = ARGS[0] if len(ARGS) > 0 else "120"
SEV = float(ARGS[1]) if len(ARGS) > 1 else 1.0
RHOS_TRUE = [float(r) for r in (ARGS[2] if len(ARGS) > 2 else "0.9,1.0,1.15,1.3").split(",")]
os.environ.setdefault("PA3_EXTRA", ARGS[3] if len(ARGS) > 3 else "30")
sys.argv = ["phaseA3.py", N_SEG, "1", str(SEV), os.environ["PA3_EXTRA"]]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402

import phaseA as A  # noqa: E402
import phaseA3 as P3  # noqa: E402
from mtcuf import engine  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

GRID = np.round(np.arange(0.84, 1.3601, float(os.environ.get("SD_STEP", 0.04))), 3)
EV = os.environ.get("SD_EV", "whole")       # whole | split (two halves; the second slips +-SD_DS at L1 * rho)
DS = int(os.environ.get("SD_DS", 24))
EDGE, BETA = 240, float(os.environ.get("SD_BETA", 1.0))
D, DC = int(os.environ.get("SD_D", 8)), int(os.environ.get("SD_DC", 24))
NEG = -1e18


def decode(S, dur, pred, starts, R):
    """S[k][j] evidence over relative start; contiguous joins slip +-DC, others +-D."""
    P = len(S)
    prev, back, hist, layers = None, [], [], []
    for k in range(P):
        cur, bk = {}, {}
        if k:
            keys = list(prev)
            stack = np.stack([prev[i] for i in keys])
            am = stack.argmax(0)
            best = stack[am, np.arange(R)]
            bs = maximum_filter1d(best, 2 * D + 1, mode="constant", cval=NEG)
            hist.append((keys, am, best))
            pmax = {i: maximum_filter1d(prev[i], 2 * DC + 1, mode="constant", cval=NEG) for i in keys}
        for j, s in enumerate(S[k]):
            L = dur[k][j]
            n = R - L
            if n <= 0:
                continue
            v = np.full(R, NEG)
            src = np.full(n, -1)
            if k == 0:
                cand = np.full(n, NEG)
                cand[starts[starts < n]] = 0.0
            else:
                cand = bs[:n].copy()
                pj = pred[k][j]
                if pj is not None and pj in prev:
                    cv = pmax[pj][:n] + BETA
                    w = cv > cand
                    cand[w] = cv[w]
                    src[w] = pj
            v[L:] = cand + s[:n]
            cur[j] = v
            bk[j] = src
        prev = cur
        back.append(bk)
        layers.append(cur)
    jb, tb, vb = None, None, NEG
    for j, v in prev.items():
        t = int(np.argmax(v))
        if v[t] > vb:
            jb, tb, vb = j, t, float(v[t])
    if jb is None or vb <= NEG / 2:
        return NEG, None
    seq, j, t = [jb], jb, tb
    for k in range(P - 1, 0, -1):
        start = t - dur[k][j]
        src = back[k][j][start]
        keys, am, best = hist[k - 1]
        if src >= 0:
            lo, hi = max(0, start - DC), min(R, start + DC + 1)
            j = int(src)
            t = lo + int(np.argmax(layers[k - 1][j][lo:hi]))
        else:
            lo, hi = max(0, start - D), min(R, start + D + 1)
            tt = lo + int(np.argmax(best[lo:hi]))
            j, t = keys[am[tt]], tt
        seq.append(j)
    return vb, seq[::-1]


def halves(obs, a, R, st, du):
    """Evidence maps (over relative start r in [0, R)) of a unit's two halves; the second already max-filtered +-DS."""
    x = voicedb_x()
    lo = max(0, st - 200)
    t = engine.bandpass(x[lo:st + du + 200])[st - lo:][:du].astype(np.float64)
    L1 = du // 2
    out = []
    for part, shift in ((t[:L1], 0), (t[L1:], L1)):
        p = part - part.mean()
        p /= np.linalg.norm(p) + 1e-12
        w = obs[a:a + R + int(1.5 * du) + 2 * DS].astype(np.float64)
        c = ss.fftconvolve(w, p[::-1], "valid")
        e2 = np.r_[0.0, np.cumsum(w * w)]
        L = len(p)
        ncc = c / (np.sqrt(np.maximum(e2[L:] - e2[:-L], 0)) + 1e-9)
        ev = np.arctanh(np.clip(ncc, -0.99, 0.99)) * np.sqrt(L / 80)
        if shift:
            ev = maximum_filter1d(ev, 2 * DS + 1)
        out.append(ev)
    return out[0], out[1], L1


def combine(h, rho, R):
    e1, e2, L1 = h
    s = int(round(L1 * rho))
    v = np.full(R, NEG)
    n = min(R, len(e1), len(e2) - s)
    if n > 0:
        v[:n] = e1[:n] + e2[s:s + n]
    return v


_X = {}


def voicedb_x():
    if "x" not in _X:
        from mtcuf import voicedb
        _X["x"] = voicedb.tom8()
    return _X["x"]


def job(seg):
    rng = np.random.default_rng(seg["seed"] + 101)
    y = seg["clean"] if "clean" in seg else seg["audio"]
    i0 = seg["i0_samp"] if "clean" in seg else seg["seg"][0]
    opts = seg["opts"]
    P = len(opts)
    units = [u for o in opts for (u, _, _, _) in o]
    durs = [[du for (_, _, du, _) in o] for o in opts]
    truth = [next(i for i, o in enumerate(opts[k]) if o[0] == seg["truth"][k]) for k in range(P)]
    pred = []
    for k in range(P):
        idx = {u: i for i, (u, _, _, _) in enumerate(opts[k - 1])} if k else {}
        pred.append([idx.get(u - 1) if k and seg["contig"].get(str(u)) else None for (u, _, _, _) in opts[k]])
    n_t = sum(durs[k][truth[k]] for k in range(P))
    out = {}
    for rho in RHOS_TRUE:
        A.SEV = SEV
        z = A.channel(wsola(y, rho), rng, 1.0)
        obs = engine.bandpass(z)
        a = max(0, int(i0 * rho) - EDGE - 400)
        R = int(n_t * 1.45) + 2 * (EDGE + 400)
        nl = np.full(len(units), R)
        if EV == "whole":
            maps, off = engine.evidence(obs, units, np.full(len(units), a), nl, 1.0, full=True)
            S, q = [], 0
            for k in range(P):
                S.append([np.where(maps[off[q + i]:off[q + i] + R] <= engine.NEG / 2, NEG,
                                   maps[off[q + i]:off[q + i] + R]).astype(np.float64) for i in range(len(opts[k]))])
                q += len(opts[k])
            split = None
        else:
            split = [[halves(obs, a, R, st, du) for (_, st, du, _) in o] for o in opts]
        st0 = int(i0 * rho) - a
        starts = np.arange(max(0, st0 - EDGE), st0 + EDGE + 1)
        res = {}
        for rh in sorted(set(GRID.tolist()) | {1.0, rho}):
            du = [[max(1, int(round(d * rh))) for d in dk] for dk in durs]
            if split is not None:
                S = [[combine(h, rh, R) for h in hk] for hk in split]
            sc, seq = decode(S, du, pred, starts, R)
            res[rh] = (sc, seq)
        rb = max((r for r in GRID.tolist()), key=lambda r: res[r][0])

        def acc(seq):
            if seq is None:
                return False, 0.0
            hit = [seq[k] == truth[k] for k in range(P)]
            return all(hit), float(np.mean(hit))
        out[rho] = {"rho_hat": rb, "best": acc(res[rb][1]), "naive": acc(res[1.0][1]), "oracle": acc(res[rho][1])}
    return out


def main():
    A.init()
    segs = P3.attach_options(A.segments())
    A.G.clear()
    print(f"{len(segs)} segments{' (synthetic joins)' if P3.SPLICE else ''}; severity {SEV}; rho grid "
          f"{GRID[0]}-{GRID[-1]} step {GRID[1] - GRID[0]:.2f}; slack D {D} / contiguous DC {DC}; evidence {EV}"
          f"{f' (DS {DS})' if EV != 'whole' else ''}", flush=True)
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        res = [r for r in ex.map(job, segs) if r]
    print(f"{'rho':>5s} {'rho_hat median':>15s} {'within .04':>10s}   exact/pos: {'recovered rho':>18s} "
          f"{'naive rho=1':>16s} {'oracle':>16s}")
    for rho in RHOS_TRUE:
        rs = [r[rho] for r in res]
        rh = np.array([r["rho_hat"] for r in rs])
        f = lambda key: f"{np.mean([r[key][0] for r in rs]):6.1%} / {np.mean([r[key][1] for r in rs]):6.1%}"
        print(f"{rho:5.2f} {np.median(rh):15.2f} {np.mean(np.abs(rh - rho) <= 0.041):10.0%}   {f('best'):>18s} "
              f"{f('naive'):>16s} {f('oracle'):>16s}")


if __name__ == "__main__":
    main()
