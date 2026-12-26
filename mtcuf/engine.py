"""ctypes wrapper for mtcuf.dll: coherent evidence on the GPU + sample-exact tiling decoder (C, OpenMP)."""
import ctypes as C

import numpy as np
import scipy.signal as ss

from . import paths

SR = 8000
BAND = (200, 1800)
SOS = ss.butter(4, list(BAND), "bandpass", fs=SR, output="sos")
NEG = -1e30

_f = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
_i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
_q = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
_d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")

_lib = None


def lib():
    """Load mtcuf.dll once: reads data/tom8.f32 + data/units.bin, band-passes tom8 and uploads it to the GPU."""
    global _lib
    if _lib is None:
        for p in (paths.DLL, paths.TOM8, paths.UNITS):
            if not p.exists():
                raise FileNotFoundError(f"{p} missing: run build.bat and python -m mtcuf.prepare")
        L = C.CDLL(str(paths.DLL))
        L.mt_open.argtypes = [C.c_char_p, C.c_char_p, _d, C.c_int]
        L.mt_error.restype = C.c_char_p
        L.mt_set_threads.argtypes = [C.c_int]
        L.mt_bandpass.argtypes = [_f, C.c_int, _f]
        L.mt_evidence.argtypes = [_f, C.c_longlong, C.c_int, _i, _q, _i, _f, C.c_int, C.c_void_p, _f]
        L.mt_decode.argtypes = [C.c_int, _i, _f, C.c_int, _i, _i, C.c_int, C.c_int, C.c_int, C.c_float, C.c_int,
                                C.c_int, C.c_void_p]
        L.mt_decode.restype = C.c_double
        L.mt_confidence.argtypes = [C.c_int, _i, _f, C.c_int, _i, _i, C.c_int, C.c_int, C.c_int, C.c_float, _i, _d]
        L.mt_decode_sparse.argtypes = [C.c_int, _i, _f, _q, _i, _i, C.c_int, _i, _i, C.c_int, C.c_int, C.c_int,
                                       C.c_int, C.c_float, C.c_int, C.c_int, C.c_void_p]
        L.mt_decode_sparse.restype = C.c_double
        L.mt_decode_sparse_t.argtypes = [C.c_int, _i, _f, _q, _i, _i, C.c_int, _i, _i, C.c_int, C.c_int, C.c_int,
                                         C.c_int, C.c_float, _i, _i]
        L.mt_decode_sparse_t.restype = C.c_double
        L.mt_confidence_sparse.argtypes =[C.c_int, _i, _f, _q, _i, _i, C.c_int, _i, _i, C.c_int, C.c_int, C.c_int,
                                           C.c_int, C.c_float, _i, _d]
        L.mt_frame_evidence.argtypes = [_f, C.c_longlong, C.c_int, _i, _q, _i, _i, _f, _q, C.c_int, C.c_int, _f]
        _fd = [C.c_int, _i, C.c_int, _i, _i, _i, _q, _f, _i, C.c_int, C.c_int, C.c_int, C.c_float, C.c_float]
        L.mt_frame_decode.argtypes = _fd + [_i, _i, C.POINTER(C.c_int), _i, _i, _i]
        L.mt_frame_decode.restype = C.c_double
        L.mt_frame_confidence.argtypes = _fd + [C.c_double, _i, _d, C.c_int]
        L.mt_frame_confidence_rerun.argtypes = _fd + [C.c_double, _i, _d, C.c_int]
        L.mt_frame_max.argtypes = [_f, C.c_longlong, C.c_int, _i, _q, _i, _i, _f, C.c_int, C.c_int, _f]
        if hasattr(L, "mt_evidence_span"):
            L.mt_evidence_span.argtypes = [_f, C.c_longlong, C.c_int, _q, _i, C.c_void_p, _q, _i, _f, C.c_int,
                                           C.c_void_p, _f]
        if hasattr(L, "mt_through_sparse"):
            L.mt_through_sparse.argtypes = L.mt_confidence_sparse.argtypes + [_d]
            L.mt_frame_through.argtypes = _fd + [C.c_double, _i, _d, C.c_int, _d]
        sos = np.ascontiguousarray(SOS, np.float64)
        filt = getattr(paths, "TOM8_FILTERED", None)
        if filt and hasattr(L, "mt_open_filtered") and filtered_ok(paths.TOM8, filt):
            # the band-passed copy write_filtered() made: no filtering on every load
            L.mt_open_filtered.argtypes = L.mt_open.argtypes
            rc = L.mt_open_filtered(str(filt).encode(), str(paths.UNITS).encode(), sos, len(SOS))
        else:
            rc = L.mt_open(str(paths.TOM8).encode(), str(paths.UNITS).encode(), sos, len(SOS))
        if rc:
            raise RuntimeError(L.mt_error().decode())
        _lib = L
    return _lib


def filtered_ok(src, filt):
    """filt holds the band-passed copy of src, made after src last changed"""
    from pathlib import Path
    src, filt = Path(src), Path(filt)
    return filt.exists() and filt.stat().st_size == src.stat().st_size and filt.stat().st_mtime >= src.stat().st_mtime


def write_filtered(src, out):
    """out = the band-pass mt_open applies to src (the same C filter, so the same bytes), for mt_open_filtered"""
    from pathlib import Path
    L = C.CDLL(str(paths.DLL))
    L.mt_set_filter.argtypes = [_d, C.c_int]
    L.mt_bandpass.argtypes = [_f, C.c_int, _f]
    if L.mt_set_filter(np.ascontiguousarray(SOS, np.float64), len(SOS)):
        raise RuntimeError("mt_set_filter failed")
    x = np.fromfile(str(src), np.float32)
    if len(x) >= 2 ** 31:
        raise ValueError(f"{src}: too long for mt_bandpass")
    y = np.empty_like(x)
    L.mt_bandpass(x, len(x), y)
    tmp = Path(str(out) + ".tmp")
    y.tofile(tmp)
    tmp.replace(out)


def set_threads(n):
    """OpenMP threads per decode/confidence call (0 = all). Use 1 when decoding from a Python thread pool: ctypes
    releases the GIL, so one core per decode beats fine-grained threading inside each."""
    lib().mt_set_threads(int(n))


def bandpass(x):
    """Zero-phase band-pass used for observations (scipy sosfiltfilt; same filter as the DLL's tom8 copy)."""
    return ss.sosfiltfilt(SOS, np.asarray(x, np.float64)).astype(np.float32)


def evidence(obs, unit, w0, nlag, sign, full=False, step=1):
    """obs: band-passed float32 (several takes may be concatenated); per task: tom8 unit, first start w0 in obs, lag
    count, polarity. Evidence = atanh(clip(sign * NCC, +-0.99)) * sqrt(L / 80). Returns max evidence per task, or
    (maps, offsets) when full (task i at maps[offsets[i]:offsets[i] + nlag[i]], MT_NEG where out of range).
    step > 1 (max only): every step-th lag, a cheaper lower bound for a first pass."""
    obs = np.ascontiguousarray(obs, np.float32)
    unit = np.ascontiguousarray(unit, np.int32)
    w0 = np.ascontiguousarray(w0, np.int64)
    nlag = np.ascontiguousarray(nlag, np.int32)
    sign = np.ascontiguousarray(np.broadcast_to(np.asarray(sign, np.float32), unit.shape), np.float32)
    if full:
        off = np.r_[0, np.cumsum(nlag, dtype=np.int64)][:-1].astype(np.int64)
        out = np.empty(int(nlag.sum()), np.float32)
        rc = lib().mt_evidence(obs, len(obs), len(unit), unit, w0, nlag, sign, 1, off.ctypes.data, out)
    else:
        off = None
        out = np.empty(len(unit), np.float32)
        rc = lib().mt_evidence(obs, len(obs), len(unit), unit, w0, nlag, sign, (int(step) << 8) if step > 1 else 0,
                               None, out)
    if rc:
        raise RuntimeError(lib().mt_error().decode())
    return (out, off) if full else out


def has_both_signs():
    return hasattr(lib(), "mt_evidence_both_signs")


def has_maxima_tc():
    return hasattr(lib(), "mt_maxima_tc")


def maxima_tc(obs, unit):
    """evidence_both() over every lag of obs (w0 0, nlag len(obs) - L + 1) on the tensor cores: FP16 in, so close to
    but not the same bits -> (plus, minus)"""
    obs = np.ascontiguousarray(obs, np.float32)
    unit = np.ascontiguousarray(unit, np.int32)
    out = np.empty(2 * len(unit), np.float32)
    L = lib()
    L.mt_maxima_tc.argtypes = [_f, C.c_longlong, C.c_int, _i, _f]
    if L.mt_maxima_tc(obs, len(obs), len(unit), unit, out):
        raise RuntimeError(L.mt_error().decode())
    return out[:len(unit)], out[len(unit):]


def evidence_both(obs, unit, w0, nlag):
    """evidence() max for sign +1 and -1 from one pass over the lags (the NCC is computed once) -> (plus, minus)"""
    obs = np.ascontiguousarray(obs, np.float32)
    unit = np.ascontiguousarray(unit, np.int32)
    w0 = np.ascontiguousarray(w0, np.int64)
    nlag = np.ascontiguousarray(nlag, np.int32)
    sign = np.ones(len(unit), np.float32)
    out = np.empty(2 * len(unit), np.float32)
    if lib().mt_evidence(obs, len(obs), len(unit), unit, w0, nlag, sign, 2, None, out):
        raise RuntimeError(lib().mt_error().decode())
    return out[:len(unit)], out[len(unit):]


def evidence_span(obs, sst, slen, w0, nlag, sign, rev=None):
    """evidence() for arbitrary tom8 spans (start, length <= 12000), max over lags per task; rev: per-task flag to
    score the span time-reversed (a decoy that is never present)."""
    obs = np.ascontiguousarray(obs, np.float32)
    sst = np.ascontiguousarray(sst, np.int64)
    slen = np.ascontiguousarray(slen, np.int32)
    w0 = np.ascontiguousarray(w0, np.int64)
    nlag = np.ascontiguousarray(nlag, np.int32)
    sign = np.ascontiguousarray(np.broadcast_to(np.asarray(sign, np.float32), sst.shape), np.float32)
    rv = None if rev is None else np.ascontiguousarray(rev, np.int32)
    out = np.empty(len(sst), np.float32)
    rc = lib().mt_evidence_span(obs, len(obs), len(sst), sst, slen, None if rv is None else rv.ctypes.data, w0, nlag,
                                sign, 0, None, out)
    if rc:
        raise RuntimeError(lib().mt_error().decode())
    return out


def _flat(S, dur, pred):
    nopt = np.array([len(s) for s in S], np.int32)
    flat = np.ascontiguousarray(np.stack([a for s in S for a in s]).astype(np.float32))
    return nopt, flat, len(S[0][0]), np.ascontiguousarray(np.concatenate(dur), np.int32), \
        np.ascontiguousarray(np.concatenate(pred), np.int32)


def decode(S, dur, pred, s_lo, s_hi, D=8, beta=1.0, forbid=None):
    """Dense: S[k][i] evidence map over relative start (NEG = impossible); dur[k][i]; pred[k][i] (-1 = none).
    Returns (score, seq) or (None, None)."""
    nopt, flat, R, du, pr = _flat(S, dur, pred)
    seq = np.empty(len(S), np.int32)
    fk, fi = forbid if forbid else (-1, -1)
    sc = lib().mt_decode(len(S), nopt, flat, R, du, pr, s_lo, s_hi, D, beta, fk, fi, seq.ctypes.data)
    return (None, None) if sc <= NEG / 2 else (sc, seq.tolist())


def confidence(S, dur, pred, s_lo, s_hi, seq, D=8, beta=1.0):
    nopt, flat, R, du, pr = _flat(S, dur, pred)
    conf = np.empty(len(S), np.float64)
    lib().mt_confidence(len(S), nopt, flat, R, du, pr, s_lo, s_hi, D, beta, np.asarray(seq, np.int32), conf)
    return conf.tolist()


def decode_sparse(maps, nopt, soff, sr0, slen, R, dur, pred, s_lo, s_hi, D=8, beta=1.0, conf=True, Dc=0,
                  score_only=False, times=False, through=False):
    """Sparse: maps flat float32 (e.g. evidence(..., full=True) output); per option in layer order: soff (offset in
    maps), sr0 (relative start of its window), slen; dur/pred flat. Dc > 0: contiguous joins slip +-Dc too (speed-
    changed stations; pass dur already scaled by rho). Returns (score, seq, conf) or (None,) * 3; + the chosen relative
    starts when times; just the score (None if nothing fits) when score_only (no back-pointers kept: cheaper)."""
    a = [np.ascontiguousarray(nopt, np.int32), np.ascontiguousarray(maps, np.float32),
         np.ascontiguousarray(soff, np.int64), np.ascontiguousarray(sr0, np.int32), np.ascontiguousarray(slen, np.int32)]
    du, pr = np.ascontiguousarray(dur, np.int32), np.ascontiguousarray(pred, np.int32)
    P = len(a[0])
    if score_only:
        sc = lib().mt_decode_sparse(P, *a, R, du, pr, s_lo, s_hi, D, Dc, beta, -1, -1, None)
        return None if sc <= NEG / 2 else sc
    seq = np.empty(P, np.int32)
    tst = np.empty(P, np.int32)
    sc = lib().mt_decode_sparse_t(P, *a, R, du, pr, s_lo, s_hi, D, Dc, beta, seq, tst)
    if sc <= NEG / 2:
        return (None,) * (4 if times else 3)
    cf = np.zeros(P, np.float64)
    thr = None
    if through:
        thr = np.zeros(int(np.sum(a[0])), np.float64)
        lib().mt_through_sparse(P, *a, R, du, pr, s_lo, s_hi, D, Dc, beta, seq, cf, thr)
    elif conf:
        lib().mt_confidence_sparse(P, *a, R, du, pr, s_lo, s_hi, D, Dc, beta, seq, cf)
    out = (sc, seq.tolist(), cf.tolist())
    out = out + (tst.tolist(),) if times else out
    return out + (thr,) if through else out


HOP, FWIN = 40, 160


def frame_evidence(obs, unit, t0, nf, nq, sign, hop=HOP, win=FWIN):
    """WSOLA frame emissions (GPU). Task i: unit[i] over nf[i] output frames starting at obs sample t0[i] (the 80-sample
    frame start; the win-sample window is centred on it), offsets q = 2*qi, qi < nq[i]. -> (E flat, eoff)."""
    nf = np.ascontiguousarray(nf, np.int32)
    nq = np.ascontiguousarray(nq, np.int32)
    eoff = np.r_[0, np.cumsum(nf.astype(np.int64) * nq)][:-1].astype(np.int64)
    out = np.empty(int((nf.astype(np.int64) * nq).sum()), np.float32)
    t0 = np.ascontiguousarray(np.asarray(t0, np.int64) + (80 - win) // 2, np.int64)
    sign = np.ascontiguousarray(np.broadcast_to(np.asarray(sign, np.float32), nf.shape), np.float32)
    rc = lib().mt_frame_evidence(np.ascontiguousarray(obs, np.float32), len(obs), len(nf),
                                 np.ascontiguousarray(unit, np.int32), t0, nf, nq, sign, eoff, hop, win, out)
    if rc:
        raise RuntimeError(lib().mt_error().decode())
    return out, eoff


def frame_max(obs, unit, t0, nf, nq, sign, hop=HOP, win=FWIN):
    """Per task: the best frame emission over its frames and offsets (candidate ranking; same arguments as
    frame_evidence)."""
    nf = np.ascontiguousarray(nf, np.int32)
    out = np.empty(len(nf), np.float32)
    t0 = np.ascontiguousarray(np.asarray(t0, np.int64) + (80 - win) // 2, np.int64)
    sign = np.ascontiguousarray(np.broadcast_to(np.asarray(sign, np.float32), nf.shape), np.float32)
    rc = lib().mt_frame_max(np.ascontiguousarray(obs, np.float32), len(obs), len(nf),
                            np.ascontiguousarray(unit, np.int32), t0, nf, np.ascontiguousarray(nq, np.int32), sign,
                            hop, win, out)
    if rc:
        raise RuntimeError(lib().mt_error().decode())
    return out


def frame_decode(nopt, K, nq, ka, nf, eoff, E, pred, hop=HOP, dmin=-80, dmax=140, pen=1.0, beta=1.0, conf=True,
                 threads=1, through=False):
    """Viterbi over the frame lattice (see mtcuf.h). -> (score, seq per layer, entry frame per layer, conf per layer,
    path as (frames, global options, qi)) or None when nothing fits."""
    P = len(nopt)
    a = [np.ascontiguousarray(nopt, np.int32), int(K), np.ascontiguousarray(nq, np.int32),
         np.ascontiguousarray(ka, np.int32), np.ascontiguousarray(nf, np.int32), np.ascontiguousarray(eoff, np.int64),
         np.ascontiguousarray(E, np.float32), np.ascontiguousarray(pred, np.int32), hop, dmin, dmax, pen, beta]
    seq = np.full(P, -1, np.int32)
    ent = np.full(P, -1, np.int32)
    n = C.c_int(0)
    pk, pg, pq = (np.zeros(K, np.int32) for _ in range(3))
    sc = lib().mt_frame_decode(P, *a, seq, ent, C.byref(n), pk, pg, pq)
    if sc <= NEG / 2:
        return None
    cf = np.zeros(P, np.float64)
    thr = None
    if through:
        thr = np.zeros(int(np.sum(a[0])), np.float64)
        lib().mt_frame_through(P, *a, sc, seq, cf, threads, thr)
    elif conf:
        lib().mt_frame_confidence(P, *a, sc, seq, cf, threads)
    m = n.value
    out = sc, seq.tolist(), ent.tolist(), cf.tolist(), (pk[:m].copy(), pg[:m].copy(), pq[:m].copy())
    return out + (thr,) if through else out
