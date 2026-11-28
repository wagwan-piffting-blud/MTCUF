"""MTCUF Phase B: which tom8 units did 2.1.5 play for a word, from real archive takes (mtcuf.dll: GPU + C).
Per take: locate the anchor chain (contiguous tom8 uids) by full-clip waveform NCC, then decode the following half-phone
positions from the anchor's end. Options per position = every tom8 unit whose label is in that position's label set,
pruned to TOPN by evidence summed over takes (+ reference chains + u+1 successors of kept units). Takes are decoded
separately and combined by confidence-weighted votes. Optional spec "text": regex a cue's text must match.

Station speed (--rho LO:HI:STEP): 2.1.5's speed setting WSOLA-time-scales the output (mtcuf.wsola), per station and
per period. With a grid, the anchor is searched with WSOLA-scaled templates, search windows widen with distance, and
every take is decoded at each rho (durations * rho, joins slip +-SLACK): the best-scoring rho is the take's speed.
SLACK 48 won the simulation (research/speed_matrix.ps1); it blurs the rho estimate but not unit identity.
The grid is on by default; --rho 1: exact durations at rho = 1 (the original decoder).
Close votes are then settled without the decoder (verify): rival contiguous runs matched whole in every take.
  python tools/phase_b.py SPEC.json [TOPN=150] [MIN_ANCHOR=0.3] [WIN_MS=150] [--rho 0.84:1.36:0.04] [--slack 48]
                          [--beta 1.0] [--verify 0.25 (0 = off)] [--out NAME]
Writes <cues>/<NAME or phase_b>.json (kept options, per-take chains + confidence + rho, consensus)."""
import collections
import functools
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402


def flag(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


RHO = flag("--rho", "0.84:1.36:0.04")
RHO = "" if RHO in ("", "1", "1.0") else RHO
SLACK = int(flag("--slack", "48"))
BETA = float(flag("--beta", "1.0"))
VERIFY = float(flag("--verify", "0.25"))
VPAD = 400
OUTNAME = flag("--out", "phase_b")
SPEC = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
CUES = paths.data_path(SPEC["cues"])
TOPN = int(sys.argv[2]) if len(sys.argv) > 2 else 150
MIN_ANCHOR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
WIN = (int(sys.argv[4]) if len(sys.argv) > 4 else 150) * 8
if RHO:
    lo, hi, step = (float(v) for v in RHO.split(":"))
    GRID = sorted(set(np.round(np.arange(lo, hi + 1e-9, step), 3).tolist()) | {1.0})
    D, DC = SLACK, SLACK
else:
    GRID, D, DC = [1.0], 8, 0
SPREAD = max(abs(r - 1.0) for r in GRID)

ST, DU, LAB, LABS = voicedb.units()
CONTIG = voicedb.contiguous()
X = voicedb.tom8()


def pool(labset):
    ids = [LABS.index(l) for l in labset]
    return np.where(np.isin(LAB, ids) & (ST >= 0) & (DU >= 40) & (DU <= 4000))[0]


def offsets():
    """Expected start of each position after the anchor: the first reference chain's durations, else the median
    duration of each position's label pool."""
    if SPEC.get("ref"):
        d = [int(DU[u]) for u in SPEC["ref"][next(iter(SPEC["ref"]))]]
    else:
        d = [int(np.median(DU[pool(ls)])) for ls in SPEC["labels"]]
    return np.r_[0, np.cumsum(d)][:-1].astype(np.int64)


def norm_ncc(obs, e2, t):
    t = t.astype(np.float64)
    t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    return c / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)


@functools.lru_cache(maxsize=None)
def stretched(a0, a1):
    """{rho: band-passed WSOLA-scaled template of the contiguous tom8 run a0..a1}"""
    s0, s1 = int(ST[a0]), int(ST[a1] + DU[a1])
    out = {}
    for rho in GRID:
        if rho == 1.0:
            out[rho] = M.bandpass(X[s0 - 200:s1 + 200])[200:-200]
        else:
            z = M.bandpass(wsola(X[s0 - 600:s1 + 600], rho))
            pad = int(round(600 * rho))
            out[rho] = z[pad:len(z) - pad] if len(z) > 2 * pad + 400 else z
    return out


def locate(stem):
    """-> (stem, obs, anchor ncc, anchor end sample, rho of the best anchor template)."""
    y, _ = sf.read(CUES / "clips" / f"{stem}.wav", dtype="float32")
    obs = M.bandpass(y).astype(np.float64)
    e2 = np.r_[0.0, np.cumsum(obs ** 2)]
    best = (0.0, 0, 1.0)
    for rho, at in stretched(*SPEC["anchor"]).items():
        c = norm_ncc(obs, e2, at)
        p = int(np.argmax(np.abs(c)))
        if abs(c[p]) > abs(best[0]):
            best = (float(c[p]), p + len(at), rho)
    return stem, obs.astype(np.float32), best[0], best[1], best[2]


def span(c, k, weight):
    """Positions a..b over which c continues contiguously among the top-5 weighted units of its neighbours."""
    a, b = k, k
    while a > 0 and CONTIG[c - (k - a)] and (c - (k - a) - 1) in dict(weight[a - 1].most_common(5)):
        a -= 1
    while b + 1 < len(weight) and CONTIG[c + (b + 1 - k)] and (c + (b + 1 - k)) in dict(weight[b + 1].most_common(5)):
        b += 1
    return a, b


def verify(good, takes, weight, cons):
    """Decoder-free check of every close vote: the rivals' contiguous runs over their common positions are each one
    WSOLA-scaled template (rho grid), matched by full NCC in every decoded take, within +-VPAD of where that take's
    decode placed the span; the run that wins more takes takes the positions. Wide join slack lets long contiguous
    runs collect the contiguity bonus spuriously; this cannot."""
    contests, done = [], set()
    for k in range(len(weight)):
        top = weight[k].most_common(2)
        if k in done or len(top) < 2 or top[1][1] < VERIFY * top[0][1]:
            continue
        cands = [u for u, _ in top]
        sp = [span(c, k, weight) for c in cands]
        a, b = max(s[0] for s in sp), min(s[1] for s in sp)
        while a in done:
            a += 1
        runs = [(c - (k - a), c + (b - k)) for c in cands]
        tpls = [stretched(*r) for r in runs]
        tmax = max(len(t) for tp in tpls for t in tp.values())

        def one(g):
            stem, obs, ac, end, _ = g
            lo = max(0, end + takes[stem]["start"][a] - VPAD)
            seg = obs[lo:lo + tmax + 2 * VPAD].astype(np.float64)
            e2 = np.r_[0.0, np.cumsum(seg ** 2)]
            sc = []
            for tp in tpls:
                v = [float((np.sign(ac) * norm_ncc(seg, e2, t)).max()) for t in tp.values() if len(t) < len(seg)]
                sc.append(max(v) if v else -1.0)
            return sc

        with ThreadPoolExecutor(os.cpu_count()) as ex:
            scores = list(ex.map(one, [g for g in good if g[0] in takes]))
        wins = collections.Counter(int(np.argmax(s)) for s in scores)
        w = max(range(len(runs)), key=lambda i: (wins[i], -i))
        for p in range(a, b + 1):
            cons[p].update({"unit": runs[w][0] + (p - a), "verified": True})
            done.add(p)
        contests.append({"positions": [a, b], "runs": runs, "wins": [wins[i] for i in range(len(runs))],
                         "winner": runs[w]})
        print(f"    positions {a}-{b}: " + "  vs  ".join(f"{r[0]}-{r[1]} wins {wins[i]}" for i, r in enumerate(runs)) +
              f"   -> {runs[w][0]}-{runs[w][1]}")
    return contests


def station(cue):
    name = Path(cue.get("audio", "")).name
    m = re.match(r"([A-Z]{3}\d{2})", name)
    yr = re.search(r"(19|20)\d\d", name)
    return f"{m.group(1) if m else name[:12]}{'_' + yr.group(0) if yr else ''}"


def main():
    t_all = time.time()
    M.lib()
    cues = json.loads((CUES / "cues.json").read_text(encoding="utf-8"))
    pat = re.compile(SPEC.get("text", ""), re.I)
    sel = {f"c{c['id']}": c for c in cues if pat.search(c["text"] or "")}
    stretched(*SPEC["anchor"])
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        loc = list(ex.map(locate, sel))
    good = [l for l in loc if abs(l[2]) >= MIN_ANCHOR]
    print(f"{len(good)} of {len(loc)} takes with anchor |NCC| >= {MIN_ANCHOR} "
          f"(median {np.median([abs(l[2]) for l in good]):.3f}); rho grid {GRID[0]}-{GRID[-1]} ({len(GRID)}); "
          f"located in {time.time() - t_all:.1f} s")
    labels = SPEC["labels"]
    pools = [pool(ls) for ls in labels]
    offs = offsets()
    wk = [WIN + int(o * SPREAD) for o in offs]
    obs_all = np.concatenate([l[1] for l in good])
    starts = np.r_[0, np.cumsum([len(l[1]) for l in good])][:-1]
    unit, w0, nlag, sign = [], [], [], []
    for ti, (_, _, ac, end, _) in enumerate(good):
        for k in range(len(labels)):
            n = len(pools[k])
            unit.append(pools[k])
            w0.append(np.full(n, starts[ti] + end + offs[k] - wk[k], np.int64))
            nlag.append(np.full(n, 2 * wk[k] + 1))
            sign.append(np.full(n, np.sign(ac), np.float32))
    unit, w0, nlag, sign = (np.concatenate(v) for v in (unit, w0, nlag, sign))
    t0 = time.time()
    mx = M.evidence(obs_all, unit, w0, nlag, sign)
    print(f"pass 1: {len(unit):,} unit x take tasks on GPU in {time.time() - t0:.2f} s")
    sums = [np.zeros(len(p), np.float64) for p in pools]
    pos = 0
    for _ in good:
        for k in range(len(labels)):
            n = len(pools[k])
            sums[k] += np.maximum(mx[pos:pos + n], -2.0)
            pos += n
    refs = {int(u) for chain in SPEC["ref"].values() for u in chain}
    kept = []
    for k in range(len(labels)):
        pk = set(pools[k].tolist())
        keep = set(int(u) for u in pools[k][np.argsort(-sums[k])[:TOPN]]) | (refs & pk)
        if k:
            keep |= {u + 1 for u in kept[k - 1] if (u + 1) in pk}
        kept.append(sorted(keep))
    print(f"kept options per position: {[len(k) for k in kept]}")
    nopt = [len(us) for us in kept]
    ntot = sum(nopt)
    unit = np.array([u for _ in good for us in kept for u in us])
    w0 = np.array([starts[ti] + end + offs[k] - wk[k] for ti, (_, _, _, end, _) in enumerate(good)
                   for k, us in enumerate(kept) for _ in us], np.int64)
    sign = np.array([np.sign(ac) for _, _, ac, _, _ in good for us in kept for _ in us], np.float32)
    nl = np.array([2 * wk[k] + 1 for _ in good for k, us in enumerate(kept) for _ in us])
    t0 = time.time()
    flat, off = M.evidence(obs_all, unit, w0, nl, sign, full=True)
    print(f"pass 2: {len(unit):,} full maps on GPU in {time.time() - t0:.2f} s")
    R = int(offs[-1] * (1 + SPREAD) + max(wk) + 4000)
    dur0 = np.array([int(DU[u]) for us in kept for u in us])
    pred = []
    for k, us in enumerate(kept):
        idx = {int(u): i for i, u in enumerate(kept[k - 1])} if k else {}
        pred += [idx.get(int(u) - 1, -1) if k and CONTIG[u] else -1 for u in us]
    pred = np.array(pred, np.int32)
    sr0 = np.array([int(offs[k] - wk[k]) for k, us in enumerate(kept) for _ in us], np.int32)
    slen = nl[:ntot].astype(np.int32)
    refs_by = SPEC["ref"]
    report = {"spec": SPEC, "grid": GRID, "kept": kept, "takes": {}}
    votes = [collections.Counter() for _ in kept]
    weight = [collections.Counter() for _ in kept]
    durs = {rho: np.maximum(1, np.round(dur0 * rho)).astype(np.int32) for rho in GRID}
    soffs = [np.ascontiguousarray(off[ti * ntot:(ti + 1) * ntot]) for ti in range(len(good))]

    def scan(job):
        ti, rho = job
        sc = M.decode_sparse(flat, nopt, soffs[ti], sr0, slen, R, durs[rho], pred, 0, D, D=D, beta=BETA, Dc=DC,
                             score_only=True)
        return ti, rho, sc if sc is not None else -1e30

    def final(ti):
        rho = max(scores[ti], key=scores[ti].get)
        return rho, M.decode_sparse(flat, nopt, soffs[ti], sr0, slen, R, durs[rho], pred, 0, D, D=D, beta=BETA, Dc=DC,
                                    times=True)

    # ctypes releases the GIL: one core per decode across a thread pool beats OpenMP inside each small decode
    M.set_threads(1)
    t0 = time.time()
    scores = [{} for _ in good]
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        for ti, rho, sc in ex.map(scan, [(ti, rho) for ti in range(len(good)) for rho in GRID]):
            scores[ti][rho] = sc
        t1 = time.time()
        fin = list(ex.map(final, range(len(good))))
    M.set_threads(0)
    for ti, (rho, (sc, seq, cf, tst)) in enumerate(fin):
        stem, _, ac, _, rho_a = good[ti]
        if seq is None:
            continue
        sq = [int(kept[k][j]) for k, j in enumerate(seq)]
        report["takes"][stem] = {"text": sel[stem]["text"], "station": station(sel[stem]), "anchor_ncc": ac,
                                 "rho": rho, "rho_anchor": rho_a, "seq": sq, "conf": cf, "score": sc, "start": tst,
                                 "scores": {str(k): v for k, v in scores[ti].items()}}
        for k, u in enumerate(sq):
            votes[k][u] += 1
            weight[k][u] += min(cf[k], 10.0)
    print(f"per-take decodes ({len(report['takes'])} takes x {len(GRID)} rho in {t1 - t0:.1f} s, "
          f"+ best rho with confidence in {time.time() - t1:.1f} s)")
    if len(GRID) > 1:
        by = collections.defaultdict(list)
        for t in report["takes"].values():
            by[t["station"]].append((t["rho"], t["rho_anchor"]))
        print("  station speed (decoder rho / anchor rho per take):")
        for s, v in sorted(by.items(), key=lambda kv: np.median([x[0] for x in kv[1]])):
            print(f"    {s:16s} " + "  ".join(f"{a:.2f}/{b:.2f}" for a, b in sorted(v)))
    print("  per position: top units by confidence-weighted votes  [votes, weight]")
    cons = []
    for k, w in enumerate(weight):
        top = w.most_common(3)
        tw = sum(w.values()) or 1.0
        cons.append({"unit": top[0][0], "share": top[0][1] / tw, "votes": votes[k][top[0][0]]})
        print(f"    {k:2d} {'/'.join(labels[k]):5s} " +
              "  ".join(f"{u}[{votes[k][u]}, {x:.1f}]" for u, x in top) +
              f"   share {top[0][1] / tw:4.0%}   refs " + " ".join(f"{rn}={rc[k]}" for rn, rc in refs_by.items()))
    print("  vote chain: " + " ".join(str(c["unit"]) for c in cons))
    if VERIFY > 0:
        t0 = time.time()
        print(f"  verify (runner-up weight >= {VERIFY:.0%} of the top):")
        report["verify"] = verify(good, report["takes"], weight, cons)
        print(f"  verify: {time.time() - t0:.1f} s")
    report["consensus"] = cons
    print("  consensus chain: " + " ".join(str(c["unit"]) for c in cons))
    for rn, rc in refs_by.items():
        print(f"  {rn} agrees at {sum(c['unit'] == u for c, u in zip(cons, rc))}/{len(rc)} positions")
    out = CUES / f"{OUTNAME}.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}; total {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
