"""Phase A2 interim: does enforcing duration + adding F0 close the gap to 95%? Same segments, same simulated takes as
phaseA.py (identical seeds). The observed segment span [a, b) is the truth span with +-JIT frames of boundary error on
each end (stands in for the tiling decoder's boundaries). Per candidate, in source time on the K-take consensus:
  M2   phaseA M2 score (start at the oracle start, own length)                       baseline
  SE   start-anchored + end-anchored own-length distance, averaged (jittered span)
  ST   candidate resampled to the span, distance
  DUR  (ln(n_cand / n_span))^2
  F0   median-over-takes log-F0 vs clean candidate log-F0 on the span (semitones, capped) + voicing mismatch
Combinations add per-segment z-scores (pool = real + time-reversed decoys), so no weights are fitted.
  python phaseA2.py [N_SEG=120] [KS=1,40] [SEVERITY=2.0] [JIT=3]"""
import json
import os
import sys

ARGS = sys.argv[1:]
N_SEG = ARGS[0] if len(ARGS) > 0 else "120"
KS_S = ARGS[1] if len(ARGS) > 1 else "1,40"
SEV_S = ARGS[2] if len(ARGS) > 2 else "2.0"
JIT = int(os.environ.get("PA2_JIT", ARGS[3] if len(ARGS) > 3 else 3))
os.environ["PA2_JIT"] = str(JIT)   # spawn workers see the rewritten sys.argv, not ours
sys.argv = ["phaseA.py", N_SEG, KS_S, SEV_S]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import parselmouth  # noqa: E402

import phaseA as A  # noqa: E402

SR, HOP = A.SR, A.HOP
FT = HOP / SR
PAD = 400


def f0_track(x, n, t0=0.0):
    """log2 F0 at frame times t0 + j*FT, j < n; nan where unvoiced."""
    p = parselmouth.Sound(np.asarray(x, np.float64), SR).to_pitch_ac(time_step=0.005, pitch_floor=50,
                                                                     pitch_ceiling=300)
    xs, f = p.xs(), p.selected_array["frequency"]
    t = t0 + np.arange(n) * FT
    k = np.clip(np.searchsorted(xs, t), 1, len(xs) - 1)
    k = np.where(np.abs(xs[k - 1] - t) < np.abs(xs[k] - t), k - 1, k)
    out = np.where((np.abs(xs[k] - t) < 0.006) & (f[k] > 0), np.log2(np.maximum(f[k], 1)), np.nan)
    return out


def resample(F, n):
    t = np.linspace(0, F.shape[-1] - 1, n)
    if F.ndim == 1:
        return np.interp(t, np.arange(len(F)), F)
    return np.stack([np.interp(t, np.arange(F.shape[1]), r) for r in F])


def nn_resample(v, n):
    return v[np.round(np.linspace(0, len(v) - 1, n)).astype(int)]


def mse(O, a, C):
    n = C.shape[1]
    if a < 0 or a + n > O.shape[1]:
        return np.inf
    return float(np.mean((O[:, a:a + n] - C) ** 2))


def f0_dist(fo, fc):
    bv = ~np.isnan(fo) & ~np.isnan(fc)
    mis = np.isnan(fo) != np.isnan(fc)
    d = np.minimum(np.abs(fo[bv] - fc[bv]) * 12, 6.0)
    return float((d.sum() + 3.0 * mis.sum()) / len(fo))


def zs(v):
    v = np.array(v, float)
    fin = np.isfinite(v)
    if fin.sum() < 2:
        return np.where(fin, 0.0, 1e9)
    m, s = v[fin].mean(), v[fin].std() + 1e-9
    return np.where(fin, (v - m) / s, 1e9)


def job(seg):
    rng = np.random.default_rng(seg["seed"])
    jr = np.random.default_rng(seg["seed"] ^ 0x5A5A)
    y = seg["audio"]
    Fsrc = A.lm(np.asarray(A.G["x"][seg["src_ctx"][0]:seg["src_ctx"][1]]))
    mu, sd = Fsrc.mean(1, keepdims=True), Fsrc.std(1, keepdims=True) + 1e-6
    n_src = Fsrc.shape[1]
    i0 = int(round((seg["src"][0] - seg["src_ctx"][0]) / HOP))
    ncand = len(seg["cands"])
    truth = seg["cands"].index(tuple(seg["src"]))
    CF, CP = [], []
    for s, e in seg["cands"]:
        CF.append(A.cand_feats(s, e, mu, sd))
        x = np.asarray(A.G["x"][max(0, s - PAD):e + PAD])
        CP.append(f0_track(x, CF[-1].shape[1], (s - max(0, s - PAD)) / SR))
    CF = CF + [F[:, ::-1] for F in CF]
    CP = CP + [P[::-1] for P in CP]
    Kmax = max(A.KS)
    Zs, Ps = [], []
    for k in range(Kmax):
        sp = A.SPEEDS[rng.integers(len(A.SPEEDS))]
        z = A.channel(y, rng, sp)
        Ft = A.lm(z)
        Zs.append(A.zband(A.to_source_time(Ft, sp, n_src)))
        Ps.append(nn_resample(f0_track(z, Ft.shape[1]), n_src))
    n_t = CF[truth].shape[1]
    a = i0 + int(jr.integers(-JIT, JIT + 1))
    b = i0 + n_t + int(jr.integers(-JIT, JIT + 1))
    res = {}
    for K in A.KS:
        X = Zs[0] if K == 1 else A.consensus(Zs[:K])
        P = np.array(Ps[:K])
        vo = (~np.isnan(P)).mean(0) > 0.5
        with np.errstate(all="ignore"):
            fo = np.where(vo, np.nanmedian(P, 0), np.nan)[a:b]
        m2 = [mse(X, i0, C) for C in CF]
        se = [(mse(X, a, C) + mse(X, b - C.shape[1], C)) / 2 for C in CF]
        st = [float(np.mean((X[:, a:b] - resample(C, b - a)) ** 2)) for C in CF]
        du = [np.log(C.shape[1] / (b - a)) ** 2 for C in CF]
        f0 = [f0_dist(fo, nn_resample(Pc, b - a)) for Pc in CP]
        terms = {"M2": m2, "SE": se, "ST": st, "F0": f0,
                 "SE+F0": zs(se) + zs(f0), "ST+DUR": zs(st) + zs(du), "ST+DUR+F0": zs(st) + zs(du) + zs(f0),
                 "SE+DUR+F0": zs(se) + zs(du) + zs(f0)}
        for name, sc in terms.items():
            r = A.rank_of(sc, truth, ncand)
            r["win"] = int(np.argmin(np.array(sc)[:ncand]))
            res[f"K{K}_{name}"] = r
    res["_dur_truth"] = n_t
    res["_stem"] = seg["stem"]
    res["_labels"] = seg["labels"]
    return res


def main():
    A.init()
    segs = A.segments()
    print(f"{len(segs)} segments; candidates median {np.median([len(s['cands']) for s in segs]):.0f}; "
          f"severity {A.SEV}; boundary jitter +-{JIT} frames ({JIT * FT * 1000:.0f} ms)", flush=True)
    A.G.clear()
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        res = list(ex.map(job, segs))
    keys = [k for k in res[0] if not k.startswith("_")]
    print(f"{'scorer':16s} top-1   median rank   decoy beats all real")
    summary = {}
    for k in keys:
        t1 = np.mean([r[k]["top1"] for r in res])
        mr = np.median([r[k]["rank"] for r in res])
        dw = np.mean([r[k]["decoy_wins"] for r in res])
        summary[k] = {"top1": t1, "median_rank": mr, "decoy": dw}
        print(f"{k:16s} {t1:6.1%}   {mr:6.1f}        {dw:6.1%}")
    out = A.OUT / f"phaseA2_sev{A.SEV}_jit{JIT}.json"
    out.write_text(json.dumps({"n": len(segs), "summary": summary, "rows": res}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
