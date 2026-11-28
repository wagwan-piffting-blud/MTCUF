"""Parity + speed: mtcuf.dll against mtcuf.reference (pure Python) on a real archive take.
  python tools/parity.py [CLIP.wav]      default: first clip under data/cues/tom_transmitted/clips"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, reference, voicedb  # noqa: E402


def main():
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        sorted((paths.DATA / "cues" / "tom_transmitted" / "clips").glob("*.wav"))[0]
    t0 = time.time()
    M.lib()
    print(f"mt_open (load + band-pass tom8 + GPU upload): {time.time() - t0:.2f} s")
    y, _ = sf.read(clip, dtype="float32")
    obs = M.bandpass(y)
    rng = np.random.default_rng(1)
    st, du, _, _ = voicedb.units()
    cand = np.where((du >= 100) & (du <= 1000) & (st >= 400))[0]
    units = rng.choice(cand, 300, replace=False)
    nlag = 800
    w0 = rng.integers(0, len(obs) - nlag - 1100, len(units))
    mx = M.evidence(obs, units, w0, np.full(len(units), nlag), 1.0)
    maps, off = M.evidence(obs, units, w0, np.full(len(units), nlag), 1.0, full=True)
    dmax, cors = [], []
    for i, u in enumerate(units):
        t = reference.template(int(u))
        ev = reference.evid(reference.ncc(obs[w0[i]:w0[i] + nlag + len(t) - 1].astype(np.float64), t), len(t))
        g = maps[off[i]:off[i] + nlag]
        dmax.append(abs(float(ev.max()) - float(mx[i])))
        cors.append(np.corrcoef(ev, g)[0, 1])
    print(f"evidence parity, {len(units)} units: |max diff| median {np.median(dmax):.4f} p99 "
          f"{np.percentile(dmax, 99):.4f}; map corr median {np.median(cors):.5f} min {np.min(cors):.5f}")
    big = rng.choice(cand, 90000)
    bw = rng.integers(0, len(obs) - 1600 - 1100, len(big))
    t0 = time.time()
    M.evidence(obs, big, bw, np.full(len(big), 1600), 1.0)
    dt = time.time() - t0
    t0 = time.time()
    for u, w in zip(big[:300], bw[:300]):
        t = reference.template(int(u))
        reference.evid(reference.ncc(obs[w:w + 1600 + len(t) - 1].astype(np.float64), t), len(t)).max()
    py = (time.time() - t0) / 300 * 90000
    print(f"90,000 tasks x 1,600 lags: GPU {dt:.2f} s vs Python ~{py:.0f} s (x{py / dt:.0f})")
    P, R = 10, 6000
    S, dur, pred = [], [], []
    for k in range(P):
        n = int(rng.integers(20, 60))
        S.append([np.where(rng.random(R) < 0.9, rng.normal(0, 1, R), M.NEG) for _ in range(n)])
        dur.append([int(rng.integers(100, 400)) for _ in range(n)])
        pred.append([int(rng.integers(0, len(S[k - 1]))) if k and rng.random() < 0.3 else -1 for _ in range(n)])
    t0 = time.time()
    scc, seqc = M.decode([[a.astype(np.float32) for a in s] for s in S], dur, pred, 0, 8)
    tc = time.time() - t0
    Sr = [[np.where(a <= M.NEG / 2, reference.NEG, a) for a in s] for s in S]
    t0 = time.time()
    scp, seqp = reference.decode(Sr, dur, [[None if p < 0 else p for p in pr] for pr in pred], np.arange(9), R)
    tp = time.time() - t0
    same = seqc == seqp and abs(scc - scp) < 1e-3
    print(f"decoder parity: {'IDENTICAL' if same else 'DIFFERENT'} (C {scc:.3f} vs Py {scp:.3f}); "
          f"C {tc * 1000:.0f} ms vs Python {tp * 1000:.0f} ms")
    nopt = [len(s) for s in S]
    ntot = sum(nopt)
    pr_py = [[None if p < 0 else p for p in pr] for pr in pred]
    # truly sparse windows: option o only has evidence on [sr0, sr0 + slen), clipped to [0, R)
    sr0 = rng.integers(-300, R - 600, ntot).astype(np.int32)
    slen = rng.integers(400, 3000, ntot).astype(np.int32)
    pieces, soff, Sw, o = [], [], [], 0
    pos = 0
    for k in range(P):
        row = []
        for a in S[k]:
            r = np.arange(sr0[o], sr0[o] + slen[o])
            ok_r = (r >= 0) & (r < R)
            piece = np.full(slen[o], M.NEG, np.float32)
            piece[ok_r] = a[r[ok_r]]
            pieces.append(piece)
            soff.append(pos)
            pos += slen[o]
            d = np.full(R, reference.NEG)
            d[r[ok_r]] = np.where(a[r[ok_r]] <= M.NEG / 2, reference.NEG, a[r[ok_r]])
            row.append(d)
            o += 1
        Sw.append(row)
    flat = np.concatenate(pieces)
    soff = np.array(soff, np.int64)
    s_lo, s_hi = 0, 2000
    starts = np.arange(s_lo, s_hi + 1)
    for D, Dc in ((8, 0), (8, 24), (48, 48)):
        t0 = time.time()
        scs, seqs, cfs = M.decode_sparse(flat, nopt, soff, sr0, slen, R, np.concatenate(dur), np.concatenate(pred),
                                         s_lo, s_hi, D=D, conf=True, Dc=Dc)
        tc = time.time() - t0
        scq, seqq = reference.decode(Sw, dur, pr_py, starts, R, D=D, Dc=Dc)
        ok = seqs == seqq and scs is not None and abs(scs - scq) < 1e-3
        cfq = []
        for k in range(P):
            alt, _ = reference.decode(Sw, dur, pr_py, starts, R, D=D, Dc=Dc, forbid=(k, seqq[k]))
            cfq.append(99.0 if alt <= reference.NEG / 2 else scq - alt)
        cd = float(np.max(np.abs(np.array(cfs) - np.array(cfq))))
        ok = ok and cd < 1e-3
        same = same and ok
        print(f"sparse decoder + confidence parity D {D} Dc {Dc}: {'IDENTICAL' if ok else 'DIFFERENT'} "
              f"(C {scs:.3f} vs Py {scq:.3f}; confidence |max diff| {cd:.2e}); C decode + confidence {tc * 1000:.0f} ms")
    return 0 if same and np.percentile(dmax, 99) < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
