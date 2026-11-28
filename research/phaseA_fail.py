"""Phase A failure check: for every segment the scorers get wrong, how close is the winning candidate to the truth in
CLEAN tom8 (log-mel correlation after length matching, duration ratio, same recording?) versus a typical candidate.
Near-identical winners = ground-truth ambiguity (count as equivalent); distinct winners = scorer weakness."""
import sys

sys.argv = ["phaseA.py", "120", "1,40", "1.0"]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import phaseA as A  # noqa: E402

_rank = A.rank_of


def rank_win(sc, truth, n_real):
    r = _rank(sc, truth, n_real)
    r["win"] = int(np.argmin(np.array(sc)[:n_real]))
    return r


A.rank_of = rank_win


def clean(seg, i):
    s, e = seg["cands"][i]
    F = A.lm(np.asarray(A.G["x"][s:e]))
    return F - F.mean(1, keepdims=True), e - s


def sim(a, b):
    n = a.shape[1]
    t = np.linspace(0, b.shape[1] - 1, n)
    bb = np.stack([np.interp(t, np.arange(b.shape[1]), r) for r in b])
    return float(np.corrcoef(a.ravel(), bb.ravel())[0, 1])


def job(seg):
    res = A.job(seg)
    t = seg["cands"].index(tuple(seg["src"]))
    ft, lt = clean(seg, t)
    others = [sim(ft, clean(seg, i)[0]) for i in range(len(seg["cands"])) if i != t]
    out = {"stem": seg["stem"], "labels": seg["labels"], "n": len(seg["cands"]),
           "typical": float(np.median(others)) if others else None, "max_other": max(others) if others else None}
    for k in ("M1_K1", "M2_K40"):
        w = res[k]["win"]
        if w != t:
            fw, lw = clean(seg, w)
            out[k] = {"sim": sim(ft, fw), "dur_ratio": lw / lt}
        else:
            out[k] = None
    return out


def main():
    A.init()
    segs = A.segments()
    A.G.clear()
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        rows = list(ex.map(job, segs))
    for k in ("M1_K1", "M2_K40"):
        fails = [r for r in rows if r[k]]
        sims = np.array([r[k]["sim"] for r in fails])
        typ = np.array([r["typical"] for r in fails])
        drs = np.array([r[k]["dur_ratio"] for r in fails])
        print(f"{k}: {len(fails)}/{len(rows)} wrong; winner-vs-truth clean corr median {np.median(sims):.3f} "
              f"(typical candidate {np.median(typ):.3f}); winners with corr >= 0.9: {np.mean(sims >= 0.9):.0%}; "
              f"duration ratio median {np.median(drs):.2f}, within 10%: {np.mean(np.abs(drs - 1) <= 0.1):.0%}")
        for r in fails[:12]:
            print(f"   {r['stem'][:28]:28s} n={r['n']:3d} [{r['labels'][:40]}] win corr {r[k]['sim']:.3f} "
                  f"typ {r['typical']:.3f} dur x{r[k]['dur_ratio']:.2f}")
    allt = np.array([r["max_other"] for r in rows if r["max_other"] is not None])
    print(f"all segments: closest other candidate corr median {np.median(allt):.3f}, >= 0.9 in {np.mean(allt >= 0.9):.0%}")


if __name__ == "__main__":
    main()
