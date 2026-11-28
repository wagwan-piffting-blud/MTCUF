"""Does waveform coherence identify the exact tom8 unit through the channel? Single take, no consensus.
For each landmark run (truth by landmark match; real archive also needs >= AGREE takes on the same haystack bin), take
the unit with the largest overlap with the run, cut that overlap from the clip and from clean tom8, band-pass both
(LO-HI Hz) and score max |NCC| over +-LAG samples. Rivals: up to N_ALT other tom8 units with the same half-phone label,
cut at the same offset. Reports how often the true unit beats every rival and its z vs the rival distribution.
  python coherence_test.py LABEL=CLIPDIR:VS.json[:MINV[:AGREE]] ..."""
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402
from mtcuf.voicedb import unit_table  # noqa: E402

F32 = paths.TOM8
LO, HI = int(os.environ.get("CO_LO", 200)), int(os.environ.get("CO_HI", 1800))
LAG, N_ALT, MINLEN, BIN = 96, 30, 240, 2000
SOS = ss.butter(4, [LO, HI], "bandpass", fs=8000, output="sos")
G = {}


def init():
    G["x"] = np.memmap(F32, dtype=np.float32, mode="r")
    ut = unit_table()
    G["st"], G["du"], ph = ut["start"], ut["dur"], ut["phone"]
    n = len(G["st"])
    G["lab"] = [ph.get(u, "?") for u in range(n)]
    pools = collections.defaultdict(list)
    for u in range(n):
        if G["st"][u] >= 0 and G["du"][u] >= MINLEN:
            pools[G["lab"][u]].append(u)
    G["pools"] = {k: np.array(v) for k, v in pools.items()}
    G["order"] = np.argsort(G["st"])


def uid_at(s):
    st, o = G["st"], G["order"]
    k = np.searchsorted(st[o], s, side="right") - 1
    if k < 0:
        return -1
    u = o[k]
    return u if s < st[u] + G["du"][u] else -1


def bp(v):
    return ss.sosfiltfilt(SOS, np.asarray(v, np.float64))


def max_ncc(tpl, win):
    t = tpl - tpl.mean()
    t /= np.linalg.norm(t) + 1e-12
    c = np.correlate(win, t, "valid")
    e = np.sqrt(np.convolve(win ** 2, np.ones(len(t)), "valid")) + 1e-12
    return float(np.max(np.abs(c / e)))


def job(item):
    clipdir, stem, runs, seed = item
    p = Path(clipdir) / f"{stem}.wav"
    if not p.exists():
        return []
    y, _ = sf.read(p, dtype="float32")
    yb = bp(y)
    rng = np.random.default_rng(seed)
    st, du, x = G["st"], G["du"], G["x"]
    out = []
    for r in runs:
        (c0, c1), (s0, s1) = r["clip_t"], r["src"]
        best = None
        for s in range(s0, s1, 40):
            u = uid_at(s)
            if u < 0:
                continue
            a, b = max(s0, int(st[u])), min(s1, int(st[u] + du[u]))
            if best is None or b - a > best[2] - best[1]:
                best = (u, a, b)
        if best is None or best[2] - best[1] < MINLEN:
            continue
        u, a, b = best
        n, off = b - a, a - int(st[u])
        ca = c0 + (a - s0)
        if ca - LAG < 0 or ca + n + LAG > len(y):
            continue
        win = yb[ca - LAG:ca + n + LAG]
        pool = G["pools"].get(G["lab"][u], np.array([], int))
        pool = pool[(pool != u) & (du[pool] >= off + n)]
        if len(pool) < 5:
            continue
        alts = rng.choice(pool, min(N_ALT, len(pool)), replace=False)

        def score(v):
            s = int(st[v]) + off
            return max_ncc(bp(x[max(0, s - 200):s + n + 200])[s - max(0, s - 200):][:n], win)

        t = score(u)
        al = np.array([score(v) for v in alts])
        out.append({"truth": t, "alt_max": float(al.max()), "alt_mean": float(al.mean()), "alt_sd": float(al.std()),
                    "beat_all": bool(t > al.max()), "rank": int((al >= t).sum()), "n": n, "votes": r["votes"]})
    return out


def runs_for(vs, minv, agree):
    rows = json.loads(Path(vs).read_text(encoding="utf-8"))
    takes = collections.defaultdict(set)
    for stem, _, rs in rows:
        for r in rs:
            if r["votes"] >= minv:
                for b in range(r["src"][0] // BIN, r["src"][1] // BIN + 1):
                    takes[b].add(stem)
    items = []
    for i, (stem, _, rs) in enumerate(rows):
        keep = [r for r in rs if r["votes"] >= minv and
                min(len(takes[b]) for b in range(r["src"][0] // BIN, r["src"][1] // BIN + 1)) >= agree]
        if keep:
            items.append((stem, keep, i))
    return items


def main():
    jobs = []
    for arg in sys.argv[1:]:
        lab, spec = arg.split("=", 1)
        parts = spec.split(":")
        clipdir, vs = parts[0] + ":" + parts[1], parts[2] + ":" + parts[3]
        minv = int(parts[4]) if len(parts) > 4 else 10
        agree = int(parts[5]) if len(parts) > 5 else 1
        for stem, keep, i in runs_for(vs, minv, agree):
            jobs.append((lab, (clipdir, stem, keep, i)))
    with ProcessPoolExecutor(20, initializer=init) as ex:
        res = list(ex.map(job, [j for _, j in jobs]))
    by = collections.defaultdict(list)
    for (lab, _), r in zip(jobs, res):
        by[lab] += r
    print(f"band {LO}-{HI} Hz, lag +-{LAG} samples, up to {N_ALT} same-label rivals per test")
    print(f"{'set':10s} {'tests':>6s} {'truth beats all':>16s} {'median rank':>12s} {'truth NCC':>10s} "
          f"{'best rival':>11s} {'rival mean':>11s} {'z median':>9s}")
    for lab, v in by.items():
        if not v:
            print(f"{lab:10s} no tests")
            continue
        z = [(t["truth"] - t["alt_mean"]) / (t["alt_sd"] + 1e-9) for t in v]
        print(f"{lab:10s} {len(v):6d} {np.mean([t['beat_all'] for t in v]):16.1%} {np.median([t['rank'] for t in v]):12.1f} "
              f"{np.median([t['truth'] for t in v]):10.3f} {np.median([t['alt_max'] for t in v]):11.3f} "
              f"{np.median([t['alt_mean'] for t in v]):11.3f} {np.median(z):9.2f}")
    (paths.DATA / "phaseA" / "coherence.json").write_text(json.dumps(by))


if __name__ == "__main__":
    main()
