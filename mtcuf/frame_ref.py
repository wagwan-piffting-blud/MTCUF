"""Pure-Python reference of the WSOLA frame tracker (emissions + Viterbi), for parity on small cases only."""
import numpy as np

NEG = -1e30


def hann(win):
    n = np.arange(win)
    return 0.5 - 0.5 * np.cos(2 * np.pi * (n + 1) / (win + 1))


def emissions(obs, hay, starts, t0, nf, nq, sign, hop=40, win=160):
    """hay: band-passed haystack array; starts[i] = unit start in it. -> list of (nf, nq) arrays."""
    w = hann(win)
    hoff = (80 - win) // 2
    out = []
    for s0, a0, f_n, q_n, sg in zip(starts, t0, nf, nq, sign):
        E = np.full((f_n, q_n), NEG)
        for f in range(f_n):
            ta = a0 + f * hop + hoff
            a = np.array([obs[t] if 0 <= t < len(obs) else 0.0 for t in range(ta, ta + win)])
            ea = np.sum(w * a * a)
            for qi in range(q_n):
                s = s0 + 2 * qi + hoff
                if s < 0 or s + win > len(hay) or ea <= 0:
                    continue
                x = hay[s:s + win]
                c = sg * np.sum(w * x * a) / (np.sqrt(ea * np.sum(w * x * x)) + 1e-12)
                E[f, qi] = np.arctanh(np.clip(c, -0.99, 0.99))
        out.append(E)
    return out


def viterbi(nopt, K, nq, ka, nf, E, pred, hop=40, dmin=-80, dmax=140, pen=1.0, beta=1.0):
    """E: list of (nf, nq) arrays per global option. -> (score, seq, ent)."""
    first = np.r_[0, np.cumsum(nopt)]
    G, P = first[-1], len(nopt)
    lo, hi, hc = dmin // 2, dmax // 2, hop // 2
    layer = np.repeat(np.arange(P), nopt)
    V = {}
    best, end = NEG, None
    for k in range(K):
        Vn = {}
        for g in range(G):
            if not (ka[g] <= k < ka[g] + nf[g]):
                continue
            j = layer[g]
            for qi in range(nq[g]):
                v, src = NEG, None
                if (g, k - 1) in V:
                    A = V[g, k - 1]
                    for d in range(lo, hi + 1):
                        qs = qi - d
                        if 0 <= qs < nq[g] and A[qs] > NEG / 2:
                            c = A[qs] - (0.0 if d == hc else pen)
                            if c > v:
                                v, src = c, (g, qs)
                if j > 0 and qi <= hi:
                    for h in range(first[j - 1], first[j]):
                        if (h, k - 1) not in V:
                            continue
                        A = V[h, k - 1]
                        bonus = beta if pred[g] >= 0 and first[j - 1] + pred[g] == h else 0.0
                        for d in range(lo, hi + 1):
                            qs = nq[h] + qi - d
                            if 0 <= qs < nq[h] and A[qs] > NEG / 2:
                                c = A[qs] - (0.0 if d == hc else pen) + bonus
                                if c > v:
                                    v, src = c, (h, qs)
                if j == 0 and v < 0:
                    v, src = 0.0, None
                e = E[g][k - ka[g], qi]
                if v > NEG / 2 and e > NEG / 2:
                    Vn.setdefault((g, k), np.full(nq[g], NEG))[qi] = v + e
                    if j == P - 1 and v + e > best:
                        best, end = v + e, (g, k, qi)
                else:
                    Vn.setdefault((g, k), np.full(nq[g], NEG))
        V.update(Vn)
    return best
