"""Phase A3: exact-duration semi-Markov tiling decoder on the Phase A segments (same seeds, same simulated takes).
Each half-phone position k picks one tom8 unit with label k: the units at position k of every same-label candidate run,
plus EXTRA random same-label units from all of tom8, plus time-reversed decoys of all of them. Each unit occupies
exactly its own duration (5 ms frames, source time, oracle office speed). The segment start/end are known only to
+-J ms (truth inside the window, window centre randomly offset); interior boundaries follow from the chosen units.
Cost = mean per-frame squared distance to the K-take consensus, minus BETA per u -> u+1 transition (same recording).
Reports exact-sequence top-1, per-position accuracy, decoy pick rate.
  python phaseA3.py [N_SEG=120] [K=40] [SEVERITY=2.0] [EXTRA=30]"""
import json
import os
import sys

ARGS = sys.argv[1:]
N_SEG = ARGS[0] if len(ARGS) > 0 else "120"
K_S = ARGS[1] if len(ARGS) > 1 else "40"
SEV_S = ARGS[2] if len(ARGS) > 2 else "2.0"
EXTRA = int(os.environ.get("PA3_EXTRA", ARGS[3] if len(ARGS) > 3 else 30))
os.environ["PA3_EXTRA"] = str(EXTRA)
SPLICE = os.environ.get("PA3_SPLICE", "0") == "1"
CONF = {"XF_J0_B2", "XF_J0_B4", "XF_J10_B2", "XF_J10_B4"}
sys.argv = ["phaseA.py", N_SEG, K_S, SEV_S]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import librosa  # noqa: E402
import numpy as np  # noqa: E402

import phaseA as A  # noqa: E402

SR, H = A.SR, 40
PADS = 400
JITS_MS = (0, 10, 30)
BETAS = (0.0, 2.0, 4.0, 8.0)
INF = np.inf


def lm(x):
    return np.log(librosa.feature.melspectrogram(y=np.asarray(x, np.float32), sr=SR, n_fft=256, hop_length=H, n_mels=40,
                                                  fmin=100, fmax=3800) + 1e-5)


def unit_feats(st, du, mu, sd):
    x = np.asarray(A.G["x"][max(0, st - PADS):st + du + PADS])
    F = (lm(x) - mu) / sd
    f0 = (st - max(0, st - PADS)) // H
    L = max(1, int(round(du / H)))
    U = F[:, f0:f0 + L]
    if U.shape[1] < L:
        U = np.pad(U, ((0, 0), (0, L - U.shape[1])), mode="edge")
    return U


def frame_dist(X, U):
    """E[s, j] = mean_d (X[:, s+j] - U[:, j])^2 for every start s with s+L <= T."""
    T, L = X.shape[1], U.shape[1]
    if L > T:
        return np.zeros((0, L))
    W = np.lib.stride_tricks.sliding_window_view(X, L, axis=1)       # (D, T-L+1, L)
    return ((W - U[:, None, :]) ** 2).mean(0)


def window_cost(E, w0, w1):
    """Cost of the unit at each start s, counting only frames inside the fixed window [w0, w1)."""
    if not len(E):
        return np.full(0, INF)
    s = np.arange(E.shape[0])[:, None] + np.arange(E.shape[1])[None, :]
    return (E * ((s >= w0) & (s < w1))).sum(1)


def decode(C, lens, opts_ok, contig, beta, starts, ends, fixed):
    """C[k][i] = cost array over start frames for option i at position k. Returns best (mean, seq)."""
    best = (INF, None)
    P = len(C)
    for s0 in starts:
        # layer: dict end_frame -> {opt index: (cost, back)}
        layer = {}
        for i in opts_ok[0]:
            if s0 < len(C[0][i]):
                layer.setdefault(s0 + lens[0][i], {})[i] = (C[0][i][s0], None)
        hist = [layer]
        for k in range(1, P):
            nxt = {}
            for t, d in layer.items():
                any_best = min(d.items(), key=lambda kv: kv[1][0])
                for j in opts_ok[k]:
                    if t >= len(C[k][j]):
                        continue
                    c, bk = any_best[1][0], any_best[0]
                    pi = contig[k][j]
                    if beta and pi is not None and pi in d and d[pi][0] - beta < c:
                        c, bk = d[pi][0] - beta, pi
                    e = t + lens[k][j]
                    v = c + C[k][j][t]
                    cell = nxt.setdefault(e, {})
                    if j not in cell or v < cell[j][0]:
                        cell[j] = (v, (t, bk))
            layer = nxt
            hist.append(layer)
        for e in ends:
            if e in layer:
                for j, (v, bk) in layer[e].items():
                    m = v if fixed else v / (e - s0)
                    if m < best[0]:
                        seq = [j]
                        t, b = bk if bk else (None, None)
                        for k in range(P - 1, 0, -1):
                            seq.append(b)
                            if k > 1:
                                t, b = hist[k - 1][t][b][1]
                        best = (m, seq[::-1])
    return best


def job(seg):
    rng = np.random.default_rng(seg["seed"])
    jr = np.random.default_rng(seg["seed"] ^ 0x5A5A)
    y = seg["audio"]
    if "clean" in seg:
        Fsrc = lm(seg["clean"])
        i0 = int(round(seg["i0_samp"] / H))
    else:
        Fsrc = lm(A.G["x"][seg["src_ctx"][0]:seg["src_ctx"][1]])
        i0 = int(round((seg["src"][0] - seg["src_ctx"][0]) / H))
    mu, sd = Fsrc.mean(1, keepdims=True), Fsrc.std(1, keepdims=True) + 1e-6
    n_src = Fsrc.shape[1]
    Kmax = max(A.KS)
    Zs = []
    for _ in range(Kmax):
        sp = A.SPEEDS[rng.integers(len(A.SPEEDS))]
        z = A.channel(y, rng, sp)
        Zs.append(A.zband(A.to_source_time(lm(z), sp, n_src)))
    X = Zs[0] if Kmax == 1 else A.consensus(Zs)
    opts = seg["opts"]                 # per position: list of (uid, st, du, is_extra)
    P = len(opts)
    E, lens, contig, kinds = [], [], [], []
    for k in range(P):
        ek, lk, gk, kk = [], [], [], []
        prev_index = {u: i for i, (u, _, _, _) in enumerate(opts[k - 1])} if k else {}
        for u, st, du, ex in opts[k]:
            U = unit_feats(st, du, mu, sd)
            ek.append(frame_dist(X, U))
            lk.append(U.shape[1])
            gk.append(prev_index.get(u - 1) if k and seg["contig"].get(str(u)) else None)
            kk.append("extra" if ex else "run")
        n = len(ek)
        for i in range(n):                                     # decoys: reversed, never contiguous
            u, st, du, ex = opts[k][i]
            ek.append(frame_dist(X, unit_feats(st, du, mu, sd)[:, ::-1]))
            lk.append(lk[i])
            gk.append(None)
            kk.append("decoy_extra" if ex else "decoy_run")
        E.append(ek)
        lens.append(lk)
        contig.append(gk)
        kinds.append(kk)
    T = X.shape[1]
    C_all = [[window_cost(e, 0, T) for e in ek] for ek in E]
    truth_seq = [next(i for i, o in enumerate(opts[k]) if o[0] == seg["truth"][k]) for k in range(P)]
    n_t = sum(lens[k][truth_seq[k]] for k in range(P))
    res = {}
    for extra_on in (False, True):
        ok = [[i for i, kd in enumerate(kinds[k]) if extra_on or "extra" not in kd] for k in range(P)]
        for jms in JITS_MS:
            J = jms * SR // 1000 // H
            a = i0 + int(jr.integers(-J, J + 1))
            b = i0 + n_t + int(jr.integers(-J, J + 1))
            starts = [s for s in range(a - J, a + J + 1) if s >= 0]
            ends = set(range(b - J, b + J + 1))
            C_fix = [[window_cost(e, a + J, b - J) for e in ek] for ek in E]
            for fixed, C in ((False, C_all), (True, C_fix)):
                for beta in BETAS:
                    m, seq = decode(C, lens, ok, contig, beta, starts, ends, fixed)
                    if seq is None:
                        r = {"exact": False, "pos": 0.0, "decoy": 0.0, "fail": True}
                    else:
                        hit = [seq[k] == truth_seq[k] for k in range(P)]
                        r = {"exact": all(hit), "pos": float(np.mean(hit)),
                             "decoy": float(np.mean(["decoy" in kinds[k][seq[k]] for k in range(P)])), "fail": False}
                    name = f"{'X' if extra_on else 'R'}{'F' if fixed else 'S'}_J{jms}_B{beta:g}"
                    if name in CONF and seq is not None:
                        # per-position confidence: cost increase when that position's pick is forbidden
                        jn = seg.get("join", P)
                        rows = []
                        for k in range(P):
                            ok2 = [list(o) for o in ok]
                            ok2[k] = [i for i in ok2[k] if i != seq[k]]
                            m2, _ = decode(C, lens, ok2, contig, beta, starts, ends, fixed)
                            run = jn if k < jn else P - jn
                            rows.append((bool(seq[k] == truth_seq[k]), float(m2 - m), run))
                        r["conf"] = rows
                    res[name] = r
    res["_stem"], res["_P"], res["_n_opts"] = seg["stem"], P, [len(o) for o in opts]
    return res


def attach_options(segs):
    from mtcuf.voicedb import unit_table
    ut = unit_table()
    st, du, ph = ut["start"], ut["dur"], ut["phone"]
    n = len(st)
    s2u = {int(st[u]): u for u in range(n) if st[u] >= 0}
    pools = {}
    for u in range(n):
        if st[u] >= 0 and du[u] > 0:
            pools.setdefault(ph.get(u, "?"), []).append(u)
    pools = {k: np.array(v) for k, v in pools.items()}
    contig = np.zeros(n, bool)
    contig[1:] = (st[1:] >= 0) & (np.abs(st[1:] - st[:-1] - du[:-1]) < 8)
    rng = np.random.default_rng(11)
    for seg in segs:
        lab = seg["labels"].split()
        runs = [s2u[s] for s, e in seg["cands"]]
        seg["truth"] = [s2u[seg["src"][0]] + k for k in range(len(lab))]
        if SPLICE:
            # synthetic 2.1.5 join: truth run for positions < m, another same-label run from m on (clean tom8 audio)
            r1 = seg["truth"][0]
            r2 = int(rng.choice([r for r in runs if r != r1]))
            m = len(lab) // 2
            ctx = int(A.CTX * SR)
            x = A.G["x"]
            a1, a2 = int(st[r1 + m]), int(st[r2 + m])
            e2 = int(st[r2 + len(lab) - 1] + du[r2 + len(lab) - 1])
            pre = np.asarray(x[max(0, int(st[r1]) - ctx):a1])
            clean = np.concatenate([pre, np.asarray(x[a2:e2 + ctx])]).astype(np.float32)
            seg["truth"] = [r1 + k for k in range(m)] + [r2 + k for k in range(m, len(lab))]
            seg["clean"] = clean
            seg["audio"] = clean.copy()
            seg["i0_samp"] = int(st[r1]) - max(0, int(st[r1]) - ctx)
            seg["join"] = m
        opts = []
        for k, l in enumerate(lab):
            us = sorted({r + k for r in runs})
            pool = np.setdiff1d(pools[l], us)
            ex = rng.choice(pool, min(EXTRA, len(pool)), replace=False) if len(pool) else []
            opts.append([(int(u), int(st[u]), int(du[u]), False) for u in us] +
                        [(int(u), int(st[u]), int(du[u]), True) for u in ex])
        seg["opts"] = opts
        seg["contig"] = {str(u): bool(contig[u]) for k in range(len(lab)) for u, _, _, _ in opts[k]}
    return segs


def main():
    A.init()
    segs = attach_options(A.segments())
    print(f"{len(segs)} segments; positions median {np.median([len(s['opts']) for s in segs]):.0f}; "
          f"options/position median {np.median([len(o) for s in segs for o in s['opts']]):.0f} (+ same number of "
          f"decoys); K={max(A.KS)} severity {A.SEV}", flush=True)
    A.G.clear()
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        res = list(ex.map(job, segs))
    keys = [k for k in res[0] if not k.startswith("_")]
    print(f"{'config':14s} exact-seq  position-acc  decoy-picks  no-path")
    summary = {}
    for k in keys:
        ex_ = np.mean([r[k]["exact"] for r in res])
        pa = np.mean([r[k]["pos"] for r in res])
        dc = np.mean([r[k]["decoy"] for r in res])
        nf = np.mean([r[k]["fail"] for r in res])
        summary[k] = {"exact": ex_, "pos": pa, "decoy": dc, "fail": nf}
        print(f"{k:14s} {ex_:7.1%}   {pa:9.1%}    {dc:8.2%}   {nf:5.1%}")
    print("\nper-position confidence (cost increase when the pick is forbidden): accuracy of the most confident share")
    for k in sorted(CONF):
        rows = [x for r in res if "conf" in r[k] for x in r[k]["conf"]]
        if not rows:
            continue
        rows.sort(key=lambda x: -x[1])
        hit = np.array([x[0] for x in rows])
        cov = "  ".join(f"top{int(p * 100)}% {hit[:max(1, int(len(hit) * p))].mean():.1%}"
                        for p in (0.25, 0.5, 0.75, 0.9, 1.0))
        print(f"  {k:12s} n={len(rows)}  {cov}")
        for lo, hi in ((1, 3), (4, 99)):
            sub = [x for x in rows if lo <= x[2] <= hi]
            if sub:
                print(f"      truth run {lo}-{hi} half-phones: n={len(sub)} acc {np.mean([x[0] for x in sub]):.1%} "
                      f"median conf {np.median([x[1] for x in sub]):.3f}")
    out =A.OUT / f"phaseA3_sev{A.SEV}_K{max(A.KS)}_x{EXTRA}{'_splice' if SPLICE else ''}.json"
    out.write_text(json.dumps({"n": len(segs), "summary": summary, "rows": res}, indent=1, default=float))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
