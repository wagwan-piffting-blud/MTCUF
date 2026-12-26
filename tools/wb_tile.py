"""Whole-phrase MTCUF decode of clean Wayback 2.1.5 clips: every half-phone of the phrase, in 2.1.5's own phone
string (the clip's .fe), gets one tom8 unit. Coherent evidence (engine) + the sample-exact semi-Markov tiling over the
rho grid, like phase_b, but with no anchor: the phrase start comes from the clip's TextGrid (+-J), and each position's
search window is centred on its MFA half-phone time (MFA times are broadcast times, so they already include rho).
  python tools/wb_tile.py "the national weather service" STEM [STEM ...] [--rho 1.0] [--initial] [--out wb_tile/NAME.json]
  --initial: only an occurrence that follows a pause in the .fe (sentence / phrase start)
A phrase with a pause inside (a .fe pau, or more than PAUSE_GAP of silence between two TextGrid words) is decoded
piece by piece between the pauses and merged (decode_split); each piece is anchored on its own MFA times.
Per stem: rho, polarity, per position {label, unit, start (clip sample), conf}."""
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402

SR = 8000
J = 320
WK = 480
TOPN = 150
# pass 1 in two stages (env MTCUF_COARSE_STEP, 1 = one exact stage): a label pool holds ~15,000 units of which
# TOPN survive, so the whole pool is scored on every COARSE_STEP-th lag and only the COARSE_KEEP best on every lag
COARSE_STEP = int(os.environ.get("MTCUF_COARSE_STEP", 2))
COARSE_KEEP = 2000
D = 48
BETA = 1.0
# slip allowed at contiguous joins at rho 1.0 (None = D); a seamless run is sample-exact there, so 0 keeps it rigid
DC1 = None
# keep each option's best-path-through score (summed max-marginals across takes); options further than
# THROUGH_KEEP below the take's best path are dropped from the table
THROUGH = False
THROUGH_KEEP = 8.0
GRID = sorted(set(np.round(np.arange(0.84, 1.36 + 1e-9, 0.04), 3).tolist()) | {1.0})
FLAP = {"t": ["t", "dx"], "d": ["d", "dx"], "dx": ["dx", "t", "d"]}
USE_ALLOPHONES = os.environ.get("MTCUF_ALLOPHONES", "0") == "1"
ALLOPHONES = {
    **FLAP,
    "ix": ["ix", "ax", "ih"],
    "ax": ["ax", "ix"],
    "ih": ["ih", "ix"],
    "el": ["el", "l"],
    "en": ["en", "n"],
    "er": ["er", "r"],
}
CALIBRATE_NO_ALT = os.environ.get("MTCUF_RAW_99", "0") != "1"
# 2.1.5 phones an inventory may lack (AT&T Crystal has no ix); used only when the phone itself is not a label
ALIAS = {"ix": ["ih", "ax"], "axr": ["er"], "em": ["m"], "nx": ["n"], "hv": ["hh"]}


def label_set(p):
    table = ALLOPHONES if USE_ALLOPHONES else FLAP
    return table.get(p, [p]) if p in LABS else ALIAS.get(p, [p])
INITIAL = False
# env MTCUF_MODE=frame: the WSOLA frame tracker instead of the unit tiling over a rho grid
MODE = os.environ.get("MTCUF_MODE", "unit")
FRAME_DMIN, FRAME_DMAX = int(os.environ.get("FRAME_DMIN", -80)), int(os.environ.get("FRAME_DMAX", 140))
FRAME_PEN = float(os.environ.get("FRAME_PEN", 2.0))
FRAME_THREADS = int(os.environ.get("FRAME_THREADS", 0))
# env MTCUF_WAYBACK: the Wayback speaker folder (default Tom); MTCUF_DATA selects the inventory (e.g. data_crystal)
WAYBACK = Path(os.environ.get("MTCUF_WAYBACK", str(paths.WAYBACK_TOM)))
# "(?d,N)" or "()": number words ("<wun () noun,2 [...") carry the empty form
FE_WORD = re.compile(r"<(\S+) \([^)]*\)[^\[]*\[([^\]]*)\]")
# silence between two TextGrid words (s) that counts as a pause: the tiling has no pause positions, so a phrase is
# decoded piece by piece between pauses (2.1.5 pauses in places the 3.0.5 .fe does not mark)
PAUSE_GAP = 0.04
FE_PHONE = re.compile(r"([a-z]+)\(p")
WORD = re.compile(r"[a-z0-9']+")

ST, DU, LAB, LABS = voicedb.units()
CONTIG = voicedb.contiguous()


def fe_words(stem, pauses=False):
    """[(word, phones)] from the clip's .fe; pauses: + whether a pau token precedes the word."""
    t = (WAYBACK / f"{stem}.fe").read_text(encoding="utf-8", errors="replace")
    out, last = [], 0
    for m in FE_WORD.finditer(t):
        w = ("".join(WORD.findall(m[1].lower())), FE_PHONE.findall(m[2]))
        out.append(w + ("pau(" in t[last:m.start()],) if pauses else w)
        last = m.end()
    return out


def tg_tiers(stem):
    """-> words [(w, t0, t1)], phones [(p, t0, t1)] from the clip's TextGrid (non-empty intervals)."""
    out, tier, rec = {"words": [], "phones": []}, None, {}
    for line in (WAYBACK / f"{stem}.TextGrid").read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("name ="):
            tier = line.split("=", 1)[1].strip().strip('"')
        elif tier in out and line.startswith(("xmin", "xmax", "text")):
            k, v = (s.strip() for s in line.split("=", 1))
            rec[k] = v.strip('"')
            if k == "text":
                if rec.get("text") and rec["text"] not in ("sil", "sp", "spn") and "xmin" in rec:
                    out[tier].append((rec["text"].lower(), float(rec["xmin"]), float(rec["xmax"])))
                rec = {}
    return out["words"], out["phones"]


def find_all(seq, target):
    return [i for i in range(len(seq) - len(target) + 1) if seq[i:i + len(target)] == target]


def find(seq, target):
    hits = find_all(seq, target)
    return hits[0] if hits else -1


def positions(stem, phrase):
    """-> (labels per half-phone position, expected start per position in clip samples). INITIAL: the first .fe
    occurrence with a pause before it, mapped to the TextGrid occurrence of the same ordinal."""
    target = phrase.split()
    fw = fe_words(stem, pauses=True)
    occ = find_all([w for w, _, _ in fw], target)
    if INITIAL:
        occ = [i for i in occ if fw[i][2]][:1]
    if not occ:
        raise ValueError(f"{stem}: phrase not in .fe")
    i = occ[0]
    nth = find_all([w for w, _, _ in fw], target).index(i)
    words, phones = tg_tiers(stem)
    tocc = find_all(["".join(WORD.findall(w)) for w, _, _ in words], target)
    if len(tocc) <= nth:
        raise ValueError(f"{stem}: phrase occurrence {nth} not in TextGrid")
    j = tocc[nth]
    labels, starts, wix, cuts = [], [], [], []
    for wi, ((w, ph, pau), (_, t0, t1)) in enumerate(zip(fw[i:i + len(target)], words[j:j + len(target)])):
        if wi and (pau or t0 - words[j + wi - 1][2] > PAUSE_GAP):
            cuts.append(len(labels))
        tp = [(a, b) for _, a, b in phones if a >= t0 - 1e-6 and b <= t1 + 1e-6]
        if len(tp) != len(ph):
            med = np.array([np.median(DU[np.isin(LAB, [LABS.index(p)])]) if p in LABS else 400 for p in ph])
            edges = t0 + (t1 - t0) * np.r_[0, np.cumsum(med)] / med.sum()
            tp = list(zip(edges[:-1], edges[1:]))
        for p, (a, b) in zip(ph, tp):
            m = (a + b) / 2
            for h0 in (a, m):
                labels.append(label_set(p))
                starts.append(int(round(h0 * SR)))
                wix.append(wi)
    positions.wix = wix
    positions.cuts = cuts
    return labels, np.array(starts, np.int64)


_POOLS = {}


def pool(labset):
    """the label set's units, sorted; kept per label set (read-only) since the inventory is fixed per process"""
    key = tuple(labset)
    if key not in _POOLS:
        ids = [LABS.index(l) for l in labset if l in LABS]
        p = np.where(np.isin(LAB, ids) & (ST >= 0) & (DU >= 40) & (DU <= 4000))[0]
        p.setflags(write=False)
        _POOLS[key] = p
    return _POOLS[key]


def _in(p, v):
    """mask: which of v are in p (p sorted ascending, as pool() gives; np.isin otherwise)"""
    v = np.asarray(v)
    if len(p) == 0 or len(v) == 0:
        return np.zeros(len(v), bool)
    if len(p) > 1 and not np.all(p[1:] >= p[:-1]):
        return np.isin(v, p)
    i = np.searchsorted(p, v)
    ok = i < len(p)
    ok[ok] = p[i[ok]] == v[ok]
    return ok


def decode(stem, phrase):
    x, sr = sf.read(WAYBACK / f"{stem}.wav", dtype="float32")
    if sr != SR:
        raise ValueError(f"{stem}: {sr} Hz")
    labels, starts = positions(stem, phrase)
    return stem, decode_split(M.bandpass(x), labels, starts, positions.wix, positions.cuts)


def decode_split(obs, labels, starts, wix, cuts, wk=None, j=None):
    """decode_obs on each pause-free piece (cuts: position indices where a piece starts), merged into one result.
    A piece with no path keeps its positions as unit -1, conf 0, so position indices stay those of the phrase.
    -> None only when every piece fails."""
    if not cuts:
        return decode_obs(obs, labels, starts, wix, wk, j)
    edges = [0] + list(cuts) + [len(labels)]
    out, parts = None, []
    for pi, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        r = decode_obs(obs, labels[a:b], starts[a:b], wix[a:b], wk, j)
        if r is None:
            pos = [{"label": labels[k][0], "unit": -1, "word": wix[k], "start": int(starts[k]), "conf": 0.0,
                    "contig": False, "piece": pi} for k in range(a, b)]
        else:
            pos = [dict(p, piece=pi) for p in r["positions"]]
            parts.append(r)
            if out is None:
                out = {"sign": r["sign"], "origin": r["origin"]}
        if a and pos:
            pos[0]["contig"] = False
        out_pos = pos if pi == 0 else out_pos + pos
    if not parts:
        return None
    out.update(rho=float(np.median([r["rho"] for r in parts])), score=float(sum(r["score"] for r in parts)),
               positions=out_pos, pieces=len(edges) - 1, failed_pieces=len(edges) - 1 - len(parts))
    return out


def evidence_sums(obs, labels, starts, wk=None, j=None, sign=None, pools=None):
    """Pass 1: per position, every unit of its label pool scored (max evidence in its window), for the polarity that
    explains the observation better (sign: a polarity already known for this clip; halves the work).
    pools: the unit pool per position when it is not the label pool (wb_dense --cands).
    -> (sign, [scores per pool unit, per position], pools)."""
    WK, J = wk or globals()["WK"], j or globals()["J"]
    origin = int(starts[0]) - J
    offs = starts - origin
    if pools is None:
        pools = [pool(ls) for ls in labels]
    best = None
    for sgn in ((1.0, -1.0) if sign is None else (sign,)):
        unit = np.concatenate(pools)
        w0 = np.concatenate([np.full(len(p), origin + offs[k] - WK, np.int64) for k, p in enumerate(pools)])
        nl = np.full(len(unit), 2 * WK + 1)
        if COARSE_STEP > 1:
            # every COARSE_STEP-th lag for the whole pool, then every lag for each position's COARSE_KEEP best;
            # the others keep the coarse value, a lower bound that only ranks them below
            mx = M.evidence(obs, unit, w0, nl, sgn, step=COARSE_STEP).copy()
            idx, pos = [], 0
            for p in pools:
                s = mx[pos:pos + len(p)]
                top = np.argpartition(-s, COARSE_KEEP)[:COARSE_KEEP] if len(p) > COARSE_KEEP else np.arange(len(p))
                idx.append(pos + top)
                pos += len(p)
            idx = np.concatenate(idx)
            mx[idx] = M.evidence(obs, unit[idx], w0[idx], nl[idx], sgn)
        else:
            mx = M.evidence(obs, unit, w0, nl, sgn)
        tot, sums, pos = 0.0, [], 0
        for p in pools:
            s = mx[pos:pos + len(p)]
            sums.append(s)
            tot += float(s.max())
            pos += len(p)
        if best is None or tot > best[0]:
            best = (tot, sgn, sums)
    return best[1], best[2], pools


def _top(s, n):
    """Indices of the n largest of s: the set np.argsort(-s)[:n] gives. A partition when the n-th and (n+1)-th
    values differ (the set is then the same whatever the order); the full argsort when they tie."""
    if len(s) <= n:
        return np.arange(len(s))
    neg = -s
    part = np.argpartition(neg, n)
    if neg[part[:n]].max() < neg[part[n]]:
        return part[:n]
    return np.argsort(neg)[:n]


def prune(pools, sums):
    """TOPN units per position by score, plus the u+1 successors of the previous position's kept units."""
    kept = []
    for k, p in enumerate(pools):
        keep = np.asarray(p[_top(sums[k], TOPN)], np.int64)
        if k:
            nxt = kept[k - 1] + 1
            keep = np.concatenate([keep, nxt[_in(p, nxt)]])
        kept.append(np.unique(keep))
    return [k.tolist() for k in kept]


RUN_LENS = (3, 4, 6, 8)
RUN_TOPN = 20
RUN_CAP = 4000


def run_cands(pools, lens=None):
    """Inventory runs that fit the label sequence: per (k, n), start units a with a+i in pool k+i and contiguous for
    i = 1..n-1 (span <= 12000 samples). Lengths with more than RUN_CAP runs at k are skipped (not selective)."""
    lens = lens or RUN_LENS
    out = []
    masks = {}

    def member(k):
        # pool membership as a mask over the inventory: a lookup instead of np.isin's sort (13x faster on a chunk)
        if k not in masks:
            m = np.zeros(len(CONTIG), bool)
            m[pools[k]] = True
            masks[k] = m
        return masks[k]

    for k in range(len(pools)):
        a = pools[k]
        alive = np.ones(len(a), bool)
        for i in range(1, max(lens)):
            if k + i >= len(pools):
                break
            v = a + i
            alive &= v < len(CONTIG)
            va = v[alive]
            alive[alive] = member(k + i)[va] & CONTIG[va]
            if i + 1 in lens:
                s = a[alive]
                span = ST[s + i].astype(np.int64) + DU[s + i] - ST[s]
                s = s[span <= 12000]
                if 0 < len(s) <= RUN_CAP:
                    out.append((k, i + 1, s))
    return out


def span_cal(obs, sst, slen, centers, sgn, WK):
    """Calibrated evidence: max over +-WK of the span forward minus the same span time-reversed (decoy)."""
    w0 = np.asarray(centers, np.int64) - WK
    nl = np.full(len(sst), 2 * WK + 1, np.int32)
    fw = M.evidence_span(obs, sst, slen, w0, nl, sgn)
    rv = M.evidence_span(obs, sst, slen, w0, nl, sgn, rev=np.ones(len(sst), np.int32))
    return np.where((fw > -1e29) & (rv > -1e29), fw - rv, -2.0)


def run_sums(obs, starts, cands, sgn, WK):
    """Per run candidate set: calibrated whole-run evidence in the window of its first position."""
    if not cands:
        return []
    sst, slen, ctr, split = [], [], [], []
    for k, n, s in cands:
        sst.append(ST[s].astype(np.int64))
        slen.append((ST[s + n - 1].astype(np.int64) + DU[s + n - 1] - ST[s]).astype(np.int32))
        ctr.append(np.full(len(s), int(starts[k]), np.int64))
        split.append(len(s))
    v = span_cal(obs, np.concatenate(sst), np.concatenate(slen), np.concatenate(ctr), sgn, WK)
    return np.split(v, np.cumsum(split)[:-1])


def unit_cal(obs, starts, pools, sgn, WK):
    """Per position: calibrated (forward - reversed) evidence of every pool unit."""
    ctr = np.concatenate([np.full(len(p), int(starts[k]), np.int64) for k, p in enumerate(pools)])
    u = np.concatenate(pools)
    v = span_cal(obs, ST[u].astype(np.int64), DU[u].astype(np.int32), ctr, sgn, WK)
    return np.split(v, np.cumsum([len(p) for p in pools])[:-1])


def prune_runs(pools, sums, cands, rsums, topn=None):
    """prune(), plus every member of the topn runs per (k, n) by summed run evidence, plus u-1 predecessors of kept
    units (a run whose first half-phone matches weakly can still start)."""
    topn = topn or RUN_TOPN
    kept = [set(k) for k in prune(pools, sums)]
    for (k, n, s), r in zip(cands, rsums):
        for a in s[np.argsort(-r)[:topn]]:
            for i in range(n):
                kept[k + i].add(int(a) + i)
    for k in range(len(kept) - 1, 0, -1):
        a = np.fromiter(kept[k], np.int64, len(kept[k]))
        prev = a[CONTIG[a]] - 1
        kept[k - 1] |= set(prev[_in(pools[k - 1], prev)].tolist())
    for k in range(1, len(kept)):
        nxt = np.fromiter(kept[k - 1], np.int64, len(kept[k - 1])) + 1
        kept[k] |= set(nxt[_in(pools[k], nxt)].tolist())
    return [sorted(k) for k in kept]


def frame_sums(obs, starts, pools, sgn, WK):
    """Frame-level candidate ranking: per position, each pool unit's best frame emission inside its window (expected
    start +- WK, through 1.4 x its length)."""
    unit, t0, nf, nq, split = [], [], [], [], []
    for k, p in enumerate(pools):
        du = DU[p].astype(np.int64)
        a = int(starts[k]) - WK
        unit.append(p)
        t0.append(np.full(len(p), a, np.int64))
        nf.append(np.maximum(1, np.ceil((2 * WK + 1.4 * du) / M.HOP)).astype(np.int32))
        nq.append(((du + 1) // 2).astype(np.int32))
        split.append(len(p))
    mx = M.frame_max(obs, np.concatenate(unit), np.concatenate(t0), np.concatenate(nf), np.concatenate(nq), sgn)
    return np.split(mx, np.cumsum(split)[:-1])


def prune_union(pools, sums, fsums, topn_f):
    """prune() on the unit evidence, plus the topn_f best units by frame evidence at each position."""
    kept = prune(pools, sums)
    for k, p in enumerate(pools):
        kept[k] = sorted(set(kept[k]) | {int(u) for u in p[np.argsort(-fsums[k])[:topn_f]]})
    return kept


def _calibrate_no_alt(obs, pos, sgn, reach):
    """Replace the 99.0 lone-survivor sentinel (no rival survived window pruning) with forward-vs-reversed decoy evidence."""
    if not CALIBRATE_NO_ALT:
        return
    idx = [k for k, q in enumerate(pos) if q["conf"] >= 98.5 and q["unit"] >= 0]
    if not idx:
        return
    us = np.array([pos[k]["unit"] for k in idx], np.int64)
    ctrs = np.array([pos[k]["start"] for k in idx], np.int64)
    cal = span_cal(obs, ST[us].astype(np.int64), DU[us].astype(np.int32), ctrs, sgn, max(16, int(reach)))
    for k, c in zip(idx, cal):
        pos[k]["no_alt"] = True
        pos[k]["conf"] = round(float(np.clip(c, 0.0, THROUGH_KEEP)), 3)


def decode_frames(obs, starts, wix, WK, J, kept, sgn):
    """WSOLA frame tracker (mtcuf.h mt_frame_*): every 5 ms output frame is a verbatim copy of an input frame at
    ST[unit] + q; q advances FRAME_HOP per frame (other steps in [FRAME_DMIN, FRAME_DMAX] cost FRAME_PEN), so station
    speed is tracked frame by frame. Option windows: expected start +- WK, through 1.4 x the unit's length."""
    K = int(np.ceil((int(starts[-1]) + 1.4 * max(int(DU[u]) for u in kept[-1]) + WK + J - (int(starts[0]) - J))
                    / M.HOP))
    T0 = int(starts[0]) - J
    nopt, unit, ka, nf, nq = [len(us) for us in kept], [], [], [], []
    for k, us in enumerate(kept):
        for u in us:
            a = max(0, int(np.floor((int(starts[k]) - WK - T0) / M.HOP)))
            b = min(K, int(np.ceil((int(starts[k]) + WK + 1.4 * int(DU[u]) - T0) / M.HOP)))
            unit.append(u)
            ka.append(a)
            nf.append(max(1, b - a))
            nq.append((int(DU[u]) + 1) // 2)
    unit, ka, nf, nq = (np.array(v) for v in (unit, ka, nf, nq))
    E, eoff = M.frame_evidence(obs, unit, T0 + ka * M.HOP, nf, nq, sgn)
    pred = []
    for k, us in enumerate(kept):
        idx = {int(u): i for i, u in enumerate(kept[k - 1])} if k else {}
        pred += [idx.get(int(u) - 1, -1) if k and CONTIG[u] else -1 for u in us]
    r = M.frame_decode(nopt, K, nq, ka, nf, eoff, E, pred, dmin=FRAME_DMIN, dmax=FRAME_DMAX, pen=FRAME_PEN,
                       beta=BETA, threads=FRAME_THREADS, through=THROUGH)
    if r is None or min(r[1]) < 0:
        return None
    score, seq, ent, conf, (pk, pg, pq) = r[:5]
    first = np.r_[0, np.cumsum(nopt)]
    src = np.array([int(ST[unit[g]]) + 2 * int(q) for g, q in zip(pg, pq)], np.int64)
    # most frames continue the copy (+HOP); the speed shows in the occasional pitch-period jumps, so use the mean
    adv = np.diff(src)[np.diff(pg) == 0]
    adv = adv[(adv > -200) & (adv < 300)]
    rho = M.HOP / float(np.mean(adv)) if len(adv) and np.mean(adv) > 0 else 1.0
    pos = []
    for k, i in enumerate(seq):
        g = first[k] + i
        u = int(unit[g])
        hit = np.flatnonzero(pg == g)
        q0 = int(pq[hit[0]]) * 2 if len(hit) else 0
        pos.append({"label": LABS[LAB[u]], "unit": u, "word": wix[k], "start": T0 + ent[k] * M.HOP - q0,
                    "conf": round(float(conf[k]), 3), "contig": bool(k and CONTIG[u] and pos[-1]["unit"] == u - 1)})
    _calibrate_no_alt(obs, pos, sgn, D)
    out = {"rho": round(rho, 3), "sign": sgn, "score": score, "origin": T0, "positions": pos,
           "path": {"out": (T0 + pk.astype(np.int64) * M.HOP).tolist(), "src": src.tolist()}}
    if THROUGH:
        out["through"] = through_table(r[5], kept, score)
    return out


def dc(rho):
    return D if DC1 is None or rho != 1.0 else DC1


def decode_obs(obs, labels, starts, wix, wk=None, j=None, kept=None, sgn=None, prior=None):
    """The tiling over any band-passed 8 kHz observation: labels / expected start samples / word index per position;
    wk, j: search half-widths (default WK, J); kept + sgn: a shared option set and polarity (e.g. pruned on evidence
    summed over many takes) instead of this observation's own pass 1. prior: ([units or None per position], bonus):
    those options' evidence is raised by bonus at every start, so path score and confidence include it (unit tiling
    only). -> dict (rho, sign, positions ...) or None."""
    WK, J = wk or globals()["WK"], j or globals()["J"]
    origin = int(starts[0]) - J
    offs = starts - origin
    if kept is None:
        sgn, sums, pools = evidence_sums(obs, labels, starts, wk, j)
        kept = prune(pools, sums)
    if MODE == "frame":
        return decode_frames(obs, starts, wix, WK, J, kept, sgn)
    nopt = [len(us) for us in kept]
    unit = np.array([u for us in kept for u in us])
    w0 = np.array([origin + offs[k] - WK for k, us in enumerate(kept) for _ in us], np.int64)
    nl = np.full(len(unit), 2 * WK + 1)
    flat, off = M.evidence(obs, unit, w0, nl, sgn, full=True)
    if prior is not None:
        g = 0
        for k, us in enumerate(kept):
            fav = prior[0][k]
            for u in us:
                if fav is not None and u in fav:
                    # out-of-range starts hold MT_NEG (-1e30), which a float32 bonus leaves unchanged
                    flat[off[g]:off[g] + nl[g]] += prior[1]
                g += 1
    sr0 = np.array([int(offs[k] - WK) for k, us in enumerate(kept) for _ in us], np.int32)
    slen = nl.astype(np.int32)
    R = int(offs[-1] + WK + 4000)
    dur0 = np.array([int(DU[u]) for us in kept for u in us])
    pred = []
    for k, us in enumerate(kept):
        idx = {int(u): i for i, u in enumerate(kept[k - 1])} if k else {}
        pred += [idx.get(int(u) - 1, -1) if k and CONTIG[u] else -1 for u in us]
    pred = np.array(pred, np.int32)
    durs = {rho: np.maximum(1, np.round(dur0 * rho)).astype(np.int32) for rho in GRID}
    # a one-value grid (speed already known) needs no scoring pass
    sc = {} if len(GRID) == 1 else {
        rho: M.decode_sparse(flat, nopt, off, sr0, slen, R, durs[rho], pred, 0, 2 * J, D=D, beta=BETA, Dc=dc(rho),
                             score_only=True) or -1e30 for rho in GRID}
    rho = max(sc, key=sc.get) if sc else GRID[0]
    r = M.decode_sparse(flat, nopt, off, sr0, slen, R, durs[rho], pred, 0, 2 * J, D=D, beta=BETA, Dc=dc(rho),
                        times=True, through=THROUGH)
    score, seq, conf, tst = r[:4]
    if seq is None:
        return None
    pos = []
    for k, j in enumerate(seq):
        u = int(kept[k][j])
        pos.append({"label": LABS[LAB[u]], "unit": u, "word": wix[k], "start": origin + int(tst[k]),
                    "conf": round(float(conf[k]), 3),
                    "contig": bool(k and CONTIG[u] and pos[-1]["unit"] == u - 1)})
    _calibrate_no_alt(obs, pos, sgn, dc(rho) or D)
    out = {"rho": rho, "sign": sgn, "score": score, "origin": origin, "positions": pos,
           "scores": {str(k): v for k, v in sc.items()}}
    if THROUGH:
        out["through"] = through_table(r[4], kept, score)
    return out


def through_table(thr, kept, best):
    """Per position {unit: thr - best} for options within THROUGH_KEEP of the take's best path (others: absent)."""
    out, g = [], 0
    for us in kept:
        row = {}
        for u in us:
            lo = float(thr[g]) - best
            if lo >= -THROUGH_KEEP:
                row[str(int(u))] = round(lo, 2)
            g += 1
        out.append(row)
    return out


def main():
    global GRID, INITIAL
    args = sys.argv[1:]
    if "--initial" in args:
        args.remove("--initial")
        INITIAL = True
    if "--rho" in args:
        i = args.index("--rho")
        GRID = [float(v) for v in args[i + 1].split(",")]
        del args[i:i + 2]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = Path(args[i + 1])
        del args[i:i + 2]
    phrase, stems = args[0].lower(), args[1:]
    M.lib()
    t0 = time.time()
    res = {}
    for stem in stems:
        try:
            _, r = decode(stem, phrase)
        except ValueError as e:
            print(f"skip: {e}")
            continue
        res[stem] = r
        if r is None:
            print(f"{stem}: no path")
            continue
        ps = r["positions"]
        runs = 1 + sum(not p["contig"] for p in ps[1:])
        print(f"{stem}: rho {r['rho']:.2f} sign {r['sign']:+.0f}  {len(ps)} positions in {runs} runs, "
              f"median conf {np.median([p['conf'] for p in ps]):.2f}", flush=True)
        print("   " + " ".join(f"{p['label']}:{p['unit']}{'' if p['contig'] else '|'}" for p in ps), flush=True)
    print(f"{time.time() - t0:.1f} s")
    if out:
        out = paths.data_path(out) if not out.is_absolute() else out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"phrase": phrase, "takes": res}, indent=1), encoding="utf-8")
        print(f"-> {out}")


if __name__ == "__main__":
    main()
