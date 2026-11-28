"""Engine-geometry WSOLA time-scaling: the forward model of a station's 2.1.5 speed setting.
SWIttsWsola (spfy RE, FUN_08ee2680 / FUN_08ee1240): W = 80-sample Hann frames at 8 kHz, output hop 40, lag search
+-80 on a 160-sample correlation window. rho = output / input duration (> 1 = slower than tom8)."""
import numpy as np

W, HS, LAGW, CORR = 80, 40, 80, 160


def wsola(x, rho):
    """Output frame k (80 Hann, hop 40) copies the input frame near k*40/rho that best continues the previous copy."""
    x = np.asarray(x, np.float64)
    ha = HS / rho
    nk = int((len(x) - W - LAGW - CORR) / ha)
    if nk < 2:
        return x.astype(np.float32)
    win = np.hanning(W + 2)[1:-1]
    out = np.zeros(nk * HS + W)
    norm = np.zeros_like(out)
    prev = None
    for k in range(nk):
        nom = int(round(k * ha))
        if prev is None:
            s = nom
        else:
            target = x[prev + HS:prev + HS + CORR]
            lo, hi = max(0, nom - LAGW), min(len(x) - CORR, nom + LAGW)
            seg = x[lo:hi + CORR]
            c = np.correlate(seg, target, "valid")
            e = np.sqrt(np.convolve(seg ** 2, np.ones(CORR), "valid")) + 1e-9
            s = lo + int(np.argmax(c / e))
        out[k * HS:k * HS + W] += x[s:s + W] * win
        norm[k * HS:k * HS + W] += win
        prev = s
    return (out / np.maximum(norm, 1e-3)).astype(np.float32)
