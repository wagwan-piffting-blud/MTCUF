"""Speed-changed stations: does frame-wise (WSOLA-aware) coherence keep identifying the exact tom8 unit?
2.1.5 changes rate in SWIttsWsola (spfy RE: W = 80-sample Hann frames, output hop 40, lag search +-80 on a 160-sample
correlation window). Wayback clips (2.1.5 at 1.0) are slowed/sped with that geometry at each RHO (output / input
duration), passed through the Phase A channel, and every landmark-known unit is scored against 30 same-label rivals:
  WHOLE  max |NCC| of the whole unit template over +-LAG around the expected (rho-scaled) position (current method)
  FRAME  mean over the unit's 80-sample frames (hop 40) of atanh(max |NCC| within +-DELTA of start + 40*j*rho),
         maximised over the start (+-LAG)
  python research/speed_sim.py [N_CLIPS=60] [SEV=1.0] [RHOS=0.9,1.0,1.1,1.2,1.3] [DELTA=96]"""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ARGS = sys.argv[1:]
os.environ.setdefault("SS_ARGS", "|".join(ARGS))
ARGS = [a for a in os.environ["SS_ARGS"].split("|") if a]
N_CLIPS = int(ARGS[0]) if len(ARGS) > 0 else 60
SEV = float(ARGS[1]) if len(ARGS) > 1 else 1.0
RHOS = [float(r) for r in (ARGS[2] if len(ARGS) > 2 else "0.9,1.0,1.1,1.2,1.3").split(",")]
DELTA = int(ARGS[3]) if len(ARGS) > 3 else 96
sys.argv = ["phaseA.py", "12", "1", str(SEV)]

import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402

import phaseA as A  # noqa: E402
from mtcuf import engine, paths, voicedb  # noqa: E402
from mtcuf.wsola import HS, wsola  # noqa: E402

LAG, N_ALT, MINLEN, FR = 400, 30, 240, 80
SIM = paths.DATA / "phaseA" / "simclips"
G = {}


def init():
    A.init()
    G["x"] = voicedb.tom8()
    G["ut"] = voicedb.unit_table()
    st, du, lab, labs = voicedb.units()
    G["lab"] = lab
    pools = collections.defaultdict(list)
    for u in np.where((st >= 0) & (du >= MINLEN) & (du <= 4000))[0]:
        pools[int(lab[u])].append(int(u))
    G["pools"] = {k: np.array(v) for k, v in pools.items()}


def tpl(u, off, n):
    st = int(G["ut"]["start"][u]) + off
    lo = max(0, st - 200)
    t = engine.bandpass(G["x"][lo:st + n + 200])[st - lo:][:n].astype(np.float64)
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-12)


def ncc_map(w, t):
    L = len(t)
    if len(w) <= L:
        return np.zeros(1)
    c = ss.fftconvolve(w, t[::-1], "valid")
    e2 = np.r_[0.0, np.cumsum(w * w)]
    return np.abs(c) / (np.sqrt(np.maximum(e2[L:] - e2[:-L], 0)) + 1e-9)


def score_whole(obs, t, c, rho):
    a = max(0, c - LAG)
    m = ncc_map(obs[a:c + int(len(t) * rho) + LAG + len(t)], t)
    return float(m.max())


def score_frame(obs, t, c, rho):
    a = max(0, c - LAG - DELTA)
    w = obs[a:c + int(len(t) * rho) + LAG + DELTA + FR]
    nfr = max(1, (len(t) - FR) // HS + 1)
    tot = None
    for j in range(nfr):
        f = t[j * HS:j * HS + FR]
        f = f - f.mean()
        f = f / (np.linalg.norm(f) + 1e-12)
        m = maximum_filter1d(np.arctanh(np.minimum(ncc_map(w, f), 0.99)), 2 * DELTA + 1)
        sh = int(round(j * HS * rho))
        n = 2 * LAG + 1
        seg = m[c - a - LAG + sh:c - a - LAG + sh + n] if c - a - LAG + sh >= 0 else None
        if seg is None or len(seg) < n:
            seg = np.pad(seg if seg is not None else np.zeros(0), (0, n - (0 if seg is None else len(seg))))
        tot = seg.copy() if tot is None else tot + seg
    return float(tot.max() / nfr)


def job(item):
    stem, runs, seed = item
    p = SIM / "raw" / f"{stem}.wav"
    y, _ = sf.read(p, dtype="float32")
    rng = np.random.default_rng(seed)
    st, du = G["ut"]["start"], G["ut"]["dur"]
    tests = []
    for r in runs:
        (c0, _), (s0, s1) = r["clip_t"], r["src"]
        best = None
        for s in range(s0, s1, 40):
            u = voicedb.uid_at(G["ut"], s)
            if u < 0:
                continue
            a, b = max(s0, int(st[u])), min(s1, int(st[u] + du[u]))
            if best is None or b - a > best[2] - best[1]:
                best = (u, a, b)
        if best is None or best[2] - best[1] < MINLEN:
            continue
        u, a, b = best
        pool = G["pools"].get(int(G["lab"][u]), np.array([], int))
        pool = pool[(pool != u) & (du[pool] >= (a - st[u]) + (b - a))]
        if len(pool) >= 5:
            tests.append((u, a - int(st[u]), b - a, c0 + (a - s0), rng.choice(pool, min(N_ALT, len(pool)),
                                                                                  replace=False)))
    out = collections.defaultdict(list)
    for rho in RHOS:
        A.SEV = SEV
        z = A.channel(wsola(y, rho), rng, 1.0)
        obs = engine.bandpass(z).astype(np.float64)
        for u, off, n, c, alts in tests:
            c2 = int(round(c * rho))
            if c2 + int(n * rho) + LAG + DELTA + FR >= len(obs):
                continue
            T = tpl(u, off, n)
            R = [tpl(int(v), off, n) for v in alts]
            for name, fn in (("WHOLE", score_whole), ("FRAME", score_frame)):
                t = fn(obs, T, c2, rho)
                al = np.array([fn(obs, x, c2, rho) for x in R])
                out[f"{rho:.2f}_{name}"].append((t > al.max(), (t - al.mean()) / (al.std() + 1e-9)))
    return dict(out)


def main():
    rows = json.loads((SIM / "raw.vs_tom8.json").read_text())
    items = []
    for i, (stem, _, rs) in enumerate(rows[:N_CLIPS]):
        keep = [r for r in rs if r["votes"] >= 10][:6]
        if keep:
            items.append((stem, keep, i))
    with ProcessPoolExecutor(20, initializer=init) as ex:
        res = list(ex.map(job, items))
    agg = collections.defaultdict(list)
    for r in res:
        for k, v in r.items():
            agg[k] += v
    print(f"{len(items)} clips, channel severity {SEV}, frame lag tolerance +-{DELTA} samples")
    print(f"{'rho':>5s}  {'WHOLE beats all':>16s} {'z':>6s}   {'FRAME beats all':>16s} {'z':>6s}   n")
    for rho in RHOS:
        w, f = agg[f"{rho:.2f}_WHOLE"], agg[f"{rho:.2f}_FRAME"]
        if not w:
            continue
        print(f"{rho:5.2f}  {np.mean([x[0] for x in w]):16.1%} {np.median([x[1] for x in w]):6.2f}   "
              f"{np.mean([x[0] for x in f]):16.1%} {np.median([x[1] for x in f]):6.2f}   {len(w)}")


if __name__ == "__main__":
    main()
