"""Parity of the WSOLA frame tracker: GPU emissions vs mtcuf.frame_ref (band-passed haystack slices), and the C Viterbi
score vs the pure-Python Viterbi on the same emissions, over random small lattices on a real archive take. Exit 0 = ok.
  python tools/parity_frame.py [CLIP.wav] [TRIALS=4]"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import frame_ref, paths, voicedb  # noqa: E402


def main():
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].endswith(".wav") else \
        sorted((paths.DATA / "cues" / "tom_transmitted" / "clips").glob("*.wav"))[0]
    trials = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 4
    M.lib()
    y, _ = sf.read(clip, dtype="float32")
    obs = M.bandpass(y)
    st, du, _, _ = voicedb.units()
    X = voicedb.tom8()
    rng = np.random.default_rng(7)
    cand = np.where((du >= 80) & (du <= 240) & (st >= 6000))[0]
    worst_e, bad = 0.0, 0
    for tr in range(trials):
        nopt = rng.integers(2, 4, 3)
        G = int(nopt.sum())
        units = rng.choice(cand, G, replace=False)
        nq = (du[units] + 1) // 2
        K = 24
        ka = rng.integers(0, 6, G)
        nf = np.minimum(K - ka, rng.integers(14, 20, G))
        T0 = int(rng.integers(800, len(obs) - K * 40 - 2000))
        sign = np.full(G, 1.0 if tr % 2 == 0 else -1.0, np.float32)
        E, eoff = M.frame_evidence(obs, units, T0 + ka * 40, nf, nq, sign)
        hay, starts = [], []
        for u in units:
            s = int(st[u])
            hay.append(M.bandpass(np.asarray(X[s - 4000:s + int(du[u]) + 4000], np.float32)))
            starts.append(4000)
        ref = [frame_ref.emissions(obs, h, [s0], [T0 + int(a) * 40], [int(f)], [int(q)], [float(sg)])[0]
               for h, s0, a, f, q, sg in zip(hay, starts, ka, nf, nq, sign)]
        Eg = [E[eoff[g]:eoff[g] + nf[g] * nq[g]].reshape(nf[g], nq[g]) for g in range(G)]
        ok = [(r > -1e29) & (e > -1e29) for r, e in zip(ref, Eg)]
        err = max(float(np.max(np.abs(r[o] - e[o]))) if o.any() else 0.0 for r, e, o in zip(ref, Eg, ok))
        fm = M.frame_max(obs, units, T0 + ka * 40, nf, nq, sign)
        err = max(err, float(np.max(np.abs(fm - np.array([e.max() for e in Eg])))))
        worst_e = max(worst_e, err)
        pred = np.full(G, -1, np.int32)
        first = np.r_[0, np.cumsum(nopt)]
        for j in range(1, 3):
            for i in range(nopt[j]):
                if i < nopt[j - 1]:
                    pred[first[j] + i] = i
        t1 = time.time()
        r = M.frame_decode(nopt, K, nq, ka, nf, eoff, E, pred, conf=True)
        t_c = time.time() - t1
        s_ref = frame_ref.viterbi(nopt, K, nq, ka, nf, Eg, pred)
        s_c = r[0] if r else -1e30
        d = abs(s_c - s_ref)
        bad += d > 1e-3 * max(1.0, abs(s_ref))
        if r:
            cr = np.zeros(3, np.float64)
            M.lib().mt_frame_confidence_rerun(3, np.ascontiguousarray(nopt, np.int32), K, np.ascontiguousarray(nq, np.int32),
                                              np.ascontiguousarray(ka, np.int32), np.ascontiguousarray(nf, np.int32),
                                              eoff, E, pred, M.HOP, -80, 140, 1.0, 1.0, r[0],
                                              np.ascontiguousarray(r[1], np.int32), cr, 1)
            dc = float(np.max(np.abs(cr - np.array(r[3]))))
            bad += dc > 1e-3
            print(f"   confidence forward-backward vs rerun: max |diff| {dc:.2e}")
        print(f"trial {tr}: emissions max |diff| {err:.2e}; viterbi C {s_c:.4f} ref {s_ref:.4f} "
              f"(C {t_c * 1000:.1f} ms, conf {['%.2f' % c for c in r[3]] if r else '-'})")
    print(f"worst emission diff {worst_e:.2e}; viterbi mismatches {bad}/{trials}")
    sys.exit(0 if worst_e < 2e-2 and bad == 0 else 1)


if __name__ == "__main__":
    main()
