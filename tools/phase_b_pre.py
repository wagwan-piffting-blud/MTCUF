"""Phase B BEFORE the anchor: which tom8 units 2.1.5 played for the half-phones that precede a located anchor chain
(e.g. "the" before "national"). Per take the anchor is located as in phase_b (WSOLA-scaled templates over the rho grid);
the tiling then runs over PRE positions + the anchor's own units, each anchor unit pinned to its located place, so the
pre positions have to end exactly where the anchor starts. Durations are scaled by the anchor's rho; joins slip +-D.
Options per pre position: TOPN by evidence summed over takes + u-1 predecessors of the next position's options (walking
back from the anchor) + optional reference units. Votes are split by the word before the first pre word.
  python tools/phase_b_pre.py SPEC.json [TOPN=150] [MIN_ANCHOR=0.3]
SPEC: {"cues", "anchor": [a0, a1], "pre_labels": [[..], ...], "text": regex cues must match, "ctx_split": phrase,
       "pre_pin": {"k": [units]} (position k may only take these),
       "ref_units": [...]}   -> <cues>/<spec name>.json"""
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

SPEC_P = Path(sys.argv[1])
SPEC = json.loads(SPEC_P.read_text(encoding="utf-8"))
CUES = paths.data_path(SPEC["cues"])
TOPN = int(sys.argv[2]) if len(sys.argv) > 2 else 150
MIN_ANCHOR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
GRID = sorted(set(np.round(np.arange(0.84, 1.36 + 1e-9, 0.04), 3).tolist()) | {1.0})
J = 480
WK = 480
WKA = 64
D = 48
BETA = 1.0

ST, DU, LAB, LABS = voicedb.units()
CONTIG = voicedb.contiguous()
X = voicedb.tom8()


def pool(labset):
    ids = [LABS.index(l) for l in labset if l in LABS]
    return np.where(np.isin(LAB, ids) & (ST >= 0) & (DU >= 40) & (DU <= 4000))[0]


def norm_ncc(obs, e2, t):
    t = t.astype(np.float64)
    t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    return c / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)


@functools.lru_cache(maxsize=None)
def stretched(a0, a1):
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
    """-> (stem, obs, anchor ncc, anchor START sample, rho)."""
    y, _ = sf.read(CUES / "clips" / f"{stem}.wav", dtype="float32")
    obs = M.bandpass(y).astype(np.float64)
    e2 = np.r_[0.0, np.cumsum(obs ** 2)]
    best = (0.0, 0, 1.0)
    for rho, at in stretched(*SPEC["anchor"]).items():
        if len(at) >= len(obs):
            continue
        c = norm_ncc(obs, e2, at)
        p = int(np.argmax(np.abs(c)))
        if abs(c[p]) > abs(best[0]):
            best = (float(c[p]), p, rho)
    return stem, obs.astype(np.float32), best[0], best[1], best[2]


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
    anchor = list(range(SPEC["anchor"][0], SPEC["anchor"][1] + 1))
    pre = SPEC["pre_labels"]
    npre = len(pre)
    pools = [pool(ls) for ls in pre]
    med = [float(np.median(DU[p])) for p in pools]
    print(f"{len(good)} of {len(loc)} takes with anchor |NCC| >= {MIN_ANCHOR}; located in {time.time() - t_all:.1f} s",
          flush=True)
    # per take: origin, expected offsets (pre: median durations back from the anchor start; anchor: exact)
    geo = []
    for _, obs, ac, a_s, rho in good:
        pre_d = [m * rho for m in med]
        origin = int(a_s - sum(pre_d) - J)
        offs = list(np.round(J + np.r_[0, np.cumsum(pre_d)][:-1]).astype(int))
        aoff = a_s - origin + np.r_[0, np.cumsum([DU[u] * rho for u in anchor])][:-1]
        offs += list(np.round(aoff).astype(int))
        geo.append((origin, offs, rho, ac))
    # a window reaching before the clip start would read the previous take in the concatenated buffer
    keep_t = [i for i, g in enumerate(geo) if g[0] - WK >= 0]
    good, geo = [good[i] for i in keep_t], [geo[i] for i in keep_t]
    obs_all = np.concatenate([l[1] for l in good])
    starts = np.r_[0, np.cumsum([len(l[1]) for l in good])][:-1]
    unit, w0, nlag, sign = [], [], [], []
    for ti, (origin, offs, _, ac) in enumerate(geo):
        for k in range(npre):
            n = len(pools[k])
            unit.append(pools[k])
            w0.append(np.full(n, starts[ti] + origin + offs[k] - WK, np.int64))
            nlag.append(np.full(n, 2 * WK + 1))
            sign.append(np.full(n, np.sign(ac), np.float32))
    unit, w0, nlag, sign = (np.concatenate(v) for v in (unit, w0, nlag, sign))
    t0 = time.time()
    mx = M.evidence(obs_all, unit, w0, nlag, sign)
    print(f"pass 1: {len(unit):,} unit x take tasks in {time.time() - t0:.1f} s", flush=True)
    sums = [np.zeros(len(p)) for p in pools]
    pos = 0
    for _ in good:
        for k in range(npre):
            n = len(pools[k])
            sums[k] += np.maximum(mx[pos:pos + n], -2.0)
            pos += n
    refs = set(SPEC.get("ref_units", []))
    pins = SPEC.get("pre_pin", {})
    kept = [None] * npre
    nxt = [anchor[0]]
    for k in range(npre - 1, -1, -1):
        pk = set(pools[k].tolist())
        keep = set(int(u) for u in pools[k][np.argsort(-sums[k])[:TOPN]]) | (refs & pk)
        keep |= {u - 1 for u in nxt if (u - 1) in pk}
        if str(k) in pins:
            keep = set(pins[str(k)])
        kept[k] = sorted(keep)
        nxt = kept[k]
    layers = kept + [[u] for u in anchor]
    print(f"kept options per pre position: {[len(k) for k in kept]}", flush=True)
    nopt = [len(us) for us in layers]
    ntot = sum(nopt)
    wks = [WK] * npre + [WKA] * len(anchor)
    unit = np.array([u for _ in good for us in layers for u in us])
    w0 = np.array([starts[ti] + g[0] + g[1][k] - wks[k] for ti, g in enumerate(geo) for k, us in enumerate(layers)
                   for _ in us], np.int64)
    sign = np.array([np.sign(g[3]) for g in geo for us in layers for _ in us], np.float32)
    nl = np.array([2 * wks[k] + 1 for _ in good for k, us in enumerate(layers) for _ in us])
    t0 = time.time()
    flat, off = M.evidence(obs_all, unit, w0, nl, sign, full=True)
    print(f"pass 2: {len(unit):,} full maps in {time.time() - t0:.1f} s", flush=True)
    pred = []
    for k, us in enumerate(layers):
        idx = {int(u): i for i, u in enumerate(layers[k - 1])} if k else {}
        pred += [idx.get(int(u) - 1, -1) if k and CONTIG[u] else -1 for u in us]
    pred = np.array(pred, np.int32)
    dur0 = np.array([int(DU[u]) for us in layers for u in us])
    slen = nl[:ntot].astype(np.int32)

    def one(ti):
        origin, offs, rho, _ = geo[ti]
        sr0 = np.array([int(offs[k] - wks[k]) for k, us in enumerate(layers) for _ in us], np.int32)
        R = int(offs[-1] + WKA + 4000)
        du = np.maximum(1, np.round(dur0 * rho)).astype(np.int32)
        so = np.ascontiguousarray(off[ti * ntot:(ti + 1) * ntot])
        return M.decode_sparse(flat, nopt, so, sr0, slen, R, du, pred, 0, 2 * J, D=D, beta=BETA, Dc=D)

    M.set_threads(1)
    t0 = time.time()
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, range(len(good))))
    M.set_threads(0)
    print(f"decodes: {len(good)} takes in {time.time() - t0:.1f} s", flush=True)
    split = SPEC.get("ctx_split", "").lower()
    votes = [collections.Counter() for _ in range(npre)]
    weight = [collections.Counter() for _ in range(npre)]
    by_ctx = collections.defaultdict(collections.Counter)
    takes = {}
    for ti, (sc, seq, cf) in enumerate(res):
        if seq is None:
            continue
        stem = good[ti][0]
        sq = [int(layers[k][j]) for k, j in enumerate(seq[:npre])]
        text = sel[stem]["text"] or ""
        head = text.lower().split(split, 1)[0].split() if split and split in text.lower() else []
        ctx = re.sub(r"[^a-z0-9']", "", head[-1]) if head else "<start>"
        takes[stem] = {"text": text, "ctx": ctx, "rho": geo[ti][2], "anchor_ncc": geo[ti][3],
                       "anchor_start": int(good[ti][3]), "seq": sq,
                       "conf": cf[:npre], "score": sc}
        for k, u in enumerate(sq):
            votes[k][u] += 1
            weight[k][u] += min(cf[k], 10.0)
        by_ctx[ctx][tuple(sq)] += 1
    print(f"{len(takes)} takes decoded")
    for k in range(npre):
        tw = sum(weight[k].values()) or 1.0
        print(f"  {k} {'/'.join(pre[k]):6s} " + "  ".join(f"{u}[{votes[k][u]}, {w / tw:.0%}]"
                                                         for u, w in weight[k].most_common(4)))
    print(f"by the word before '{split}':")
    for ctx, c in sorted(by_ctx.items(), key=lambda kv: -sum(kv[1].values()))[:12]:
        n = sum(c.values())
        print(f"  {ctx:10s} {n:5d}  " + "   ".join(f"{' '.join(map(str, ch))} ({k / n:.0%})" for ch, k in c.most_common(3)))
    out = CUES / f"{SPEC_P.stem}.json"
    out.write_text(json.dumps({"spec": SPEC, "kept": kept, "takes": takes}, indent=1), encoding="utf-8")
    print(f"-> {out}; total {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
