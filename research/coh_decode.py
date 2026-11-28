"""Coherent tiling decoder: Phase A3's half-phone tiling with waveform coherence as the unit score.
Single take (speed 1) through the sim chain at each severity. Each position picks one tom8 unit (candidate-run units +
EXTRA same-label distractors + time-reversed decoys); units are concatenated sample-exactly (+-D samples slack per
non-contiguous join). Unit evidence = atanh(NCC) * sqrt(dur / 80) of the band-passed unit against the band-passed take;
path score = sum of unit evidence + BETA per u -> u+1 transition. Segment start/end known to +-J ms. Both polarities.
  python coh_decode.py [N_SEG=120] [EXTRA=30]          env CD_SPLICE=1 for synthetic two-run joins"""
import json
import os
import sys

ARGS = sys.argv[1:]
os.environ.setdefault("CD_N", ARGS[0] if ARGS else "120")
os.environ.setdefault("PA3_EXTRA", ARGS[1] if len(ARGS) > 1 else "30")
os.environ["PA3_SPLICE"] = os.environ.get("CD_SPLICE", "0")
sys.argv = ["phaseA3.py", os.environ["CD_N"], "1", "1.0", os.environ["PA3_EXTRA"]]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402

import phaseA as A  # noqa: E402
import phaseA3 as P3  # noqa: E402

SR = 8000
SPLICE = os.environ["PA3_SPLICE"] == "1"
SEVS = (1.0, 1.5, 2.0)
JITS_MS = (0, 30)
BETAS = (0.0, 1.0, 3.0)
D = 8
SOS = ss.butter(4, [200, 1800], "bandpass", fs=SR, output="sos")
NEG = -1e18


def bp(v):
    return ss.sosfiltfilt(SOS, np.asarray(v, np.float64))


def template(st, du):
    x = A.G["x"]
    lo = max(0, st - 200)
    t = bp(x[lo:st + du + 200])[st - lo:][:du]
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-12)


def ncc_map(obs, e2c, t):
    """NCC of template t at every start p of obs (len T - L + 1)."""
    L = len(t)
    if L >= len(obs) or L < 1:
        return np.full(max(1, len(obs) - L + 1), -0.99)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    e = np.sqrt(np.maximum(e2c[L:] - e2c[:-L], 0)) + 1e-9
    return c / e


def decode(S, dur, pred, beta, starts, ends, T):
    """S[k][i] = evidence array over start sample; returns (score, seq)."""
    P = len(S)
    V = []
    back = []
    first = {}
    for i, s in enumerate(S[0]):
        v = np.full(T + 1, NEG)
        ok = starts[(starts + dur[0][i] <= T) & (starts < len(s))]
        v[ok + dur[0][i]] = s[ok]
        first[i] = v
    V.append(first)
    back.append({})
    for k in range(1, P):
        prev = V[-1]
        keys = list(prev)
        stack = np.stack([prev[i] for i in keys])
        am = stack.argmax(0)
        best = stack[am, np.arange(T + 1)]
        bs = maximum_filter1d(best, 2 * D + 1, mode="constant", cval=NEG)
        # which t gave the slack max
        cur, bk = {}, {}
        for j, s in enumerate(S[k]):
            L = dur[k][j]
            n = min(len(s), T + 1 - L)
            if n <= 0:
                continue
            cand = bs[:n].copy()
            src = np.full(n, -1)
            pj = pred[k][j]
            if beta and pj is not None and pj in prev:
                cv = prev[pj][:n] + beta
                w = cv > cand
                cand[w] = cv[w]
                src[w] = pj
            v = np.full(T + 1, NEG)
            v[L:L + n] = cand + s[:n]
            cur[j] = v
            bk[j] = src
        V.append(cur)
        back.append(bk)
        V[-2] = {i: prev[i] for i in keys}
        back[-2] = back[-2]
        V[-2]["_am"] = (keys, am, best)
    best = (NEG, None)
    for j, v in V[-1].items():
        if isinstance(j, str):
            continue
        e = ends[ends <= T]
        if len(e) == 0:
            continue
        t = e[np.argmax(v[e])]
        if v[t] > best[0]:
            best = (float(v[t]), (j, int(t)))
    if best[1] is None:
        return NEG, None
    j, t = best[1]
    seq = [j]
    for k in range(P - 1, 0, -1):
        start = t - dur[k][j]
        src = back[k][j][start]
        if src >= 0:
            j, t = int(src), start
        else:
            keys, am, bestarr = V[k - 1]["_am"]
            lo, hi = max(0, start - D), min(len(bestarr), start + D + 1)
            tt = lo + int(np.argmax(bestarr[lo:hi]))
            j, t = keys[am[tt]], tt
        seq.append(j)
    return best[0], seq[::-1]


def job(seg):
    rng = np.random.default_rng(seg["seed"] + 17)
    jr = np.random.default_rng(seg["seed"] ^ 0x77)
    y = seg["audio"]
    i0 = seg["i0_samp"] if "clean" in seg else seg["seg"][0]
    opts = seg["opts"]
    P = len(opts)
    tpls, dur, pred, kinds = [], [], [], []
    for k in range(P):
        prev_index = {u: i for i, (u, _, _, _) in enumerate(opts[k - 1])} if k else {}
        tk, dk, pk, kk = [], [], [], []
        for u, st, du, ex in opts[k]:
            t = template(st, du)
            tk.append(t)
            dk.append(du)
            pk.append(prev_index.get(u - 1) if k and seg["contig"].get(str(u)) else None)
            kk.append("extra" if ex else "run")
        n = len(tk)
        for i in range(n):
            tk.append(tk[i][::-1].copy())
            dk.append(dk[i])
            pk.append(None)
            kk.append("decoy")
        tpls.append(tk)
        dur.append(dk)
        pred.append(pk)
        kinds.append(kk)
    truth_seq = [next(i for i, o in enumerate(opts[k]) if o[0] == seg["truth"][k]) for k in range(P)]
    n_t = sum(dur[k][truth_seq[k]] for k in range(P))
    res = {}
    for sev in SEVS:
        A.SEV = sev
        obs = bp(A.channel(y, rng, 1.0))
        T = len(obs)
        e2c = np.concatenate([[0.0], np.cumsum(obs ** 2)])
        Sp = [[np.arctanh(np.clip(ncc_map(obs, e2c, t), -0.99, 0.99)) * np.sqrt(len(t) / 80) for t in tk] for tk in tpls]
        for jms in JITS_MS:
            J = jms * SR // 1000
            a = i0 + int(jr.integers(-J, J + 1))
            b = i0 + n_t + int(jr.integers(-J, J + 1))
            starts = np.arange(max(0, a - J), a + J + 1)
            ends = np.arange(max(0, b - J), b + J + 1)
            for beta in BETAS:
                best = (NEG, None)
                for sgn in (1, -1):
                    S = Sp if sgn > 0 else [[-s for s in sk] for sk in Sp]
                    sc, seq = decode(S, dur, pred, beta, starts, ends, T)
                    if seq is not None and sc > best[0]:
                        best = (sc, seq)
                seq = best[1]
                if seq is None:
                    r = {"exact": False, "pos": 0.0, "decoy": 0.0}
                else:
                    hit = [seq[k] == truth_seq[k] for k in range(P)]
                    r = {"exact": all(hit), "pos": float(np.mean(hit)),
                         "decoy": float(np.mean([kinds[k][seq[k]] == "decoy" for k in range(P)]))}
                res[f"sev{sev}_J{jms}_B{beta:g}"] = r
    return res


def main():
    A.init()
    segs = P3.attach_options(A.segments())
    print(f"{len(segs)} segments{' (synthetic joins)' if SPLICE else ''}; positions median "
          f"{np.median([len(s['opts']) for s in segs]):.0f}; options/position median "
          f"{np.median([len(o) for s in segs for o in s['opts']]):.0f} + decoys; single take, speed 1", flush=True)
    A.G.clear()
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        res = list(ex.map(job, segs))
    print(f"{'config':18s} exact-seq  position-acc  decoy-picks")
    summary = {}
    for k in res[0]:
        ex_ = np.mean([r[k]["exact"] for r in res])
        pa = np.mean([r[k]["pos"] for r in res])
        dc = np.mean([r[k]["decoy"] for r in res])
        summary[k] = {"exact": ex_, "pos": pa, "decoy": dc}
        print(f"{k:18s} {ex_:7.1%}   {pa:9.1%}    {dc:8.2%}")
    out = A.OUT / f"coh_decode{'_splice' if SPLICE else ''}.json"
    out.write_text(json.dumps({"n": len(segs), "summary": summary, "rows": res}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
