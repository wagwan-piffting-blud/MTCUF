"""Pure-Python reference of the engine (evidence + decoder), used by tools/parity.py to check mtcuf.dll."""
import numpy as np
import scipy.signal as ss
from scipy.ndimage import maximum_filter1d

from . import engine, voicedb

NEG = -1e18
_TPL = {}


def template(u):
    """Band-passed tom8 unit (200 samples of padding against filter edges), zero-mean, unit norm."""
    if u not in _TPL:
        st, du, _, _ = voicedb.units()
        s, L = int(st[u]), int(du[u])
        lo = max(0, s - 200)
        t = ss.sosfiltfilt(engine.SOS, np.asarray(voicedb.tom8()[lo:s + L + 200], np.float64))[s - lo:][:L]
        t = t - t.mean()
        _TPL[u] = t / (np.linalg.norm(t) + 1e-12)
    return _TPL[u]


def ncc(obs, t):
    L = len(t)
    if len(obs) <= L or L < 1:
        return np.zeros(0)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    e2 = np.concatenate([[0.0], np.cumsum(obs ** 2)])
    return c / (np.sqrt(np.maximum(e2[L:] - e2[:-L], 0)) + 1e-9)


def evid(c, L):
    return np.arctanh(np.clip(c, -0.99, 0.99)) * np.sqrt(L / 80)


def decode(S, dur, pred, starts, R, D=8, beta=1.0, forbid=None, Dc=0):
    """S[k][j]: evidence over relative start; pred[k][j]: previous-layer index of u-1 or None. Dc > 0: contiguous joins
    slip +-Dc. -> (score, seq)."""
    P = len(S)
    prev = None
    hist, back, layers = [], [], []
    for k in range(P):
        cur, bk = {}, {}
        if k:
            keys = list(prev)
            stack = np.stack([prev[i] for i in keys])
            am = stack.argmax(0)
            best = stack[am, np.arange(stack.shape[1])]
            bs = maximum_filter1d(best, 2 * D + 1, mode="constant", cval=NEG)
            hist.append((keys, am, best))
        for j, s in enumerate(S[k]):
            if forbid is not None and forbid == (k, j):
                continue
            L = dur[k][j]
            n = R - L
            v = np.full(R, NEG)
            src = np.full(n, -1)
            if k == 0:
                cand = np.full(n, NEG)
                cand[starts[starts < n]] = 0.0
            else:
                cand = bs[:n].copy()
                pj = pred[k][j]
                if pj is not None and pj in prev:
                    pv = maximum_filter1d(prev[pj], 2 * Dc + 1, mode="constant", cval=NEG) if Dc else prev[pj]
                    cv = pv[:n] + beta
                    w = (pv[:n] > NEG / 2) & (cv > cand)
                    cand[w] = cv[w]
                    src[w] = pj
            v[L:] = cand + s[:n]
            cur[j] = v
            bk[j] = src
        prev = cur
        back.append(bk)
        layers.append(cur)
    jbest, tbest, vbest = None, None, NEG
    for j, v in prev.items():
        t = int(np.argmax(v))
        if v[t] > vbest:
            jbest, tbest, vbest = j, t, float(v[t])
    if jbest is None or vbest <= NEG / 2:
        return NEG, None
    seq, j, t = [jbest], jbest, tbest
    for k in range(P - 1, 0, -1):
        start = t - dur[k][j]
        src = back[k][j][start]
        if src >= 0 and Dc:
            lo, hi = max(0, start - Dc), min(R, start + Dc + 1)
            j = int(src)
            t = lo + int(np.argmax(layers[k - 1][j][lo:hi]))
        elif src >= 0:
            j, t = int(src), start
        else:
            keys, am, best = hist[k - 1]
            lo, hi = max(0, start - D), min(len(best), start + D + 1)
            tt = lo + int(np.argmax(best[lo:hi]))
            j, t = keys[am[tt]], tt
        seq.append(j)
    return vbest, seq[::-1]
