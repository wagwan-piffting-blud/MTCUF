"""Phase A: does multi-take consensus + exact-duration matching identify 2.1.5 units through broadcast channels?
Ground truth: Wayback Tom segments whose tom8 units are known (landmark runs >= MIN_VOTES, >= 6 half-phones, one
recording). Each segment (+-1.5 s context) is pushed through K simulated broadcast chains (random EQ, 3-band
compressor, slow AGC, hiss + hum, office speed via pitch-preserving stretch, MP3 at 32 kbps, 8 kHz). Candidates:
every tom8 run with the same half-phone label sequence (truth included). Scorers:
  M0  one take, per-segment mean removal, DTW                       (current CRS matcher)
  M1  one take, per-band z-score over the whole window, exact duration (known speed), linear alignment
  M2  K-take Procrustes consensus (per-take per-band affine + smoothed time gain), then M1 scoring
Decoys: time-reversed candidates; a decoy beating every real candidate counts toward the empirical FDR.
  python phaseA.py [N_SEG=120] [KS=1,5,15,40] [SEVERITY=1.0]"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths, voicedb  # noqa: E402

N_SEG = int(sys.argv[1]) if len(sys.argv) > 1 else 120
KS = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "1,5,15,40").split(",")]
SEV = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
MIN_VOTES, CTX, HOP, SR = 40, 1.5, 80, 8000
WB = paths.WAYBACK_TOM
OUT = paths.DATA / "phaseA"
SPEEDS = (1.0, 1.0, 0.9175, 1.18, 1.05, 0.95)
G = {}


OFFICES = set(os.environ.get("OFFICES", "car,mrx,pbz,rah,lwx,sgx").split(","))   # measured unstretched (1.000)


def init():
    G["x"] = voicedb.tom8()


def lm(x):
    return np.log(librosa.feature.melspectrogram(y=x, sr=SR, n_fft=256, hop_length=HOP, n_mels=40, fmin=100,
                                                  fmax=3800) + 1e-5)


# ---------------------------------------------------------------- simulated broadcast chain
def channel(y, rng, speed):
    s = SEV
    # office speed (pitch preserved)
    if speed != 1.0:
        y = librosa.effects.time_stretch(y, rate=speed)
    # random EQ: smooth random gains over 12 bands, +-10 dB * severity, linear-phase FIR
    f = np.linspace(0, 1, 14)
    g = 10 ** (np.convolve(rng.normal(0, 6 * s, 14), np.ones(3) / 3, "same") / 20)
    g[0], g[-1] = g[0] * 0.1, 0.0
    y = ss.lfilter(ss.firwin2(129, f, g), 1, y)
    # 3-band compressor
    bands = [ss.butter(4, 500, "lowpass", fs=SR, output="sos"), ss.butter(4, [500, 1800], "bandpass", fs=SR, output="sos"),
             ss.butter(4, 1800, "highpass", fs=SR, output="sos")]
    out = np.zeros_like(y)
    for sos in bands:
        b = ss.sosfilt(sos, y)
        env = np.sqrt(ss.sosfilt(ss.butter(2, 8, fs=SR, output="sos"), b * b).clip(1e-12))
        thr = np.percentile(env, rng.uniform(40, 80))
        ratio = 1 + rng.uniform(1, 5) * s
        gain = np.where(env > thr, (env / thr) ** (1 / ratio - 1), 1.0)
        out += b * gain
    y = out
    # slow AGC +-4 dB
    t = np.arange(len(y)) / SR
    y = y * 10 ** (4 * s * np.sin(2 * np.pi * rng.uniform(0.1, 0.4) * t + rng.uniform(0, 6)) / 20)
    # hiss + hum
    p = np.sqrt(np.mean(y ** 2))
    snr = rng.uniform(12, 28) / max(s, 0.25)
    y = y + rng.normal(0, p * 10 ** (-snr / 20), len(y)) + p * 10 ** (-(snr + 6) / 20) * np.sin(2 * np.pi * 60 * t)
    y = y / (np.abs(y).max() + 1e-9) * 0.7
    # MP3 32 kbps round trip
    with tempfile.TemporaryDirectory() as td:
        wi, mo = Path(td) / "a.wav", Path(td) / "a.mp3"
        import soundfile as sf
        sf.write(wi, y.astype(np.float32), SR)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wi), "-b:a", "32k", str(mo)], check=True)
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mo), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                           capture_output=True)
    z = np.frombuffer(r.stdout, np.float32)
    return z[:len(y)] if len(z) >= len(y) else np.pad(z, (0, len(y) - len(z)))


# ---------------------------------------------------------------- scoring
def zband(F):
    return (F - F.mean(1, keepdims=True)) / (F.std(1, keepdims=True) + 1e-6)


def to_source_time(F, speed, n_src):
    """Take features (frames at take time) -> n_src frames at source time (oracle speed)."""
    t = np.linspace(0, F.shape[1] - 1, n_src)
    return np.stack([np.interp(t, np.arange(F.shape[1]), r) for r in F])


def consensus(Zs, it=4):
    X = np.mean(Zs, 0)
    for _ in range(it):
        Us = []
        for Z in Zs:
            a = ((Z - Z.mean(1, keepdims=True)) * (X - X.mean(1, keepdims=True))).sum(1) / (
                ((X - X.mean(1, keepdims=True)) ** 2).sum(1) + 1e-6)
            a = np.clip(a, 0.2, 5)[:, None]
            b = Z.mean(1, keepdims=True) - a * X.mean(1, keepdims=True)
            r = (Z - b) / a - X
            g = ss.savgol_filter(r.mean(0), 51 if r.shape[1] > 51 else (r.shape[1] // 2) * 2 - 1, 1)
            Us.append((Z - b) / a - g[None, :])
        X = zband(np.mean(Us, 0))
    return X


def lin_score(O, i0, C):
    """Mean squared distance of observation frames O[:, i0:i0+len] against candidate features C (same length)."""
    n = C.shape[1]
    if i0 + n > O.shape[1]:
        return np.inf
    return float(np.mean((O[:, i0:i0 + n] - C) ** 2))


def dtw_score(O, C):
    D, wp = librosa.sequence.dtw(X=C - C.mean(1, keepdims=True), Y=O - O.mean(1, keepdims=True), metric="euclidean")
    return float(D[-1, -1] / len(wp))


def cand_feats(start, end, mu, sd):
    F = lm(np.asarray(G["x"][start:end]))
    return (F - mu) / sd


def job(seg):
    rng = np.random.default_rng(seg["seed"])
    import soundfile as sf  # noqa: F401
    y = seg["audio"]
    c0, c1 = seg["seg"]
    # inventory feature stats over this segment's context source region (clean voice statistics)
    Fsrc = lm(np.asarray(G["x"][seg["src_ctx"][0]:seg["src_ctx"][1]]))
    mu, sd = Fsrc.mean(1, keepdims=True), Fsrc.std(1, keepdims=True) + 1e-6
    n_src = Fsrc.shape[1]
    i0 = int(round((seg["src"][0] - seg["src_ctx"][0]) / HOP))
    cands = [(s, e, False) for s, e in seg["cands"]] + [(s, e, True) for s, e in seg["cands"]]
    CF = []
    for s, e, rev in cands:
        F = cand_feats(s, e, mu, sd)
        CF.append(F[:, ::-1] if rev else F)
    truth = seg["cands"].index(tuple(seg["src"]))
    Kmax = max(KS)
    takes = []
    for k in range(Kmax):
        sp = SPEEDS[rng.integers(len(SPEEDS))]
        z = channel(y, rng, sp)
        Ft = lm(z)
        takes.append((sp, Ft))
    res = {}
    # M0: single take, segment located by oracle time, per-segment mean removal + DTW
    sp, Ft = takes[0]
    a = int((c0 / sp) / HOP)
    b = int((c1 / sp) / HOP) + 1
    O0 = Ft[:, a:b]
    sc0 = [dtw_score(O0, C) for C in CF]
    res["M0"] = rank_of(sc0, truth, len(seg["cands"]))
    # M1 / M2 in source time with exact durations
    Zs = [zband(to_source_time(Ft, sp, n_src)) for sp, Ft in takes]
    for K in KS:
        X = Zs[0] if K == 1 else consensus(Zs[:K])
        sc = [lin_score(X, i0, C) for C in CF]
        res[f"M{1 if K == 1 else 2}_K{K}"] = rank_of(sc, truth, len(seg["cands"]))
    return res


def rank_of(sc, truth, n_real):
    sc = np.array(sc)
    real, dec = sc[:n_real], sc[n_real:]
    rank = int((real < real[truth]).sum())
    best_real = real.min()
    return {"top1": rank == 0, "rank": rank, "n": n_real, "decoy_wins": bool(dec.min() < best_real),
            "margin": float(np.sort(real)[1] - real[truth]) if n_real > 1 and rank == 0 else 0.0}


# ---------------------------------------------------------------- ground-truth segments
def segments():
    from mtcuf.voicedb import uid_at, unit_table
    ut = unit_table()
    ph = ut["phone"]
    st, du = ut["start"], ut["dur"]
    n = len(st)
    contig = np.zeros(n, bool)
    contig[1:] = (st[1:] >= 0) & (np.abs(st[1:] - st[:-1] - du[:-1]) < 8)
    labels = [ph.get(u, "?") for u in range(n)]
    index = {}
    rows = json.loads(paths.WBMATCH_TOM.read_text())
    rng = np.random.default_rng(7)
    rng.shuffle(rows)
    segs = []
    for stem, nn, rs in rows:
        if len(segs) >= N_SEG or not (WB / f"{stem}.mp3").exists() or stem.split("_")[0] not in OFFICES:
            continue
        r = max(rs, key=lambda r: r["votes"], default=None)
        if not r or r["votes"] < MIN_VOTES:
            continue
        us = [uid_at(ut, s) for s in range(r["src"][0], r["src"][1], 40)]
        us = sorted({u for u in us if u >= 0})
        us = [u for u in us if st[u] >= r["src"][0] and st[u] + du[u] <= r["src"][1]]
        if len(us) < 6 or us != list(range(us[0], us[-1] + 1)) or not contig[us[0] + 1:us[-1] + 1].all():
            continue
        lab = tuple(labels[u] for u in us)
        if lab not in index:
            L = len(lab)
            hits = []
            for u in range(1, n - L):
                if labels[u] == lab[0] and tuple(labels[u:u + L]) == lab and contig[u + 1:u + L].all():
                    hits.append((int(st[u]), int(st[u + L - 1] + du[u + L - 1])))
            index[lab] = hits
        cands = index[lab]
        src = (int(st[us[0]]), int(st[us[-1]] + du[us[-1]]))
        if src not in cands or len(cands) < 3:
            continue
        cands = cands[:300] if src in cands[:300] else cands[:299] + [src]
        off = r["clip_t"][0] - r["src"][0]
        c0, c1 = src[0] + off, src[1] + off
        aud = subprocess.run(["ffmpeg", "-v", "error", "-i", str(WB / f"{stem}.mp3"), "-ac", "1", "-ar", "8000", "-f",
                              "f32le", "-"], capture_output=True).stdout
        aud = np.frombuffer(aud, np.float32)
        w0, w1 = max(0, c0 - int(CTX * SR)), min(len(aud), c1 + int(CTX * SR))
        segs.append({"stem": stem, "audio": aud[w0:w1].copy(), "seg": (c0 - w0, c1 - w0), "src": src,
                     "src_ctx": (src[0] - (c0 - w0), src[0] - (c0 - w0) + (w1 - w0)), "cands": cands,
                     "seed": int(rng.integers(1 << 30)), "labels": " ".join(lab)})
    return segs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    init()
    segs = segments()
    print(f"{len(segs)} ground-truth segments; candidates per segment median "
          f"{np.median([len(s['cands']) for s in segs]):.0f}; severity {SEV}", flush=True)
    G.clear()
    with ProcessPoolExecutor(20, initializer=init) as ex:
        res = list(ex.map(job, segs))
    keys = list(res[0].keys())
    print(f"{'scorer':10s} top-1   median rank   decoy beats all real")
    summary = {}
    for k in keys:
        t1 = np.mean([r[k]["top1"] for r in res])
        mr = np.median([r[k]["rank"] for r in res])
        dw = np.mean([r[k]["decoy_wins"] for r in res])
        summary[k] = {"top1": t1, "median_rank": mr, "decoy": dw}
        print(f"{k:10s} {t1:6.1%}   {mr:6.1f}        {dw:6.1%}")
    (OUT / f"summary_sev{SEV}.json").write_text(json.dumps({"n": len(segs), "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
