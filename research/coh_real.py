"""Coherent unit decoding on real archive takes (MTCUF Phase B).
Per take: locate the anchor chain (contiguous tom8 uids) by full-clip waveform NCC, then decode the following
half-phone positions sample-exactly from the anchor's end. Options per position = every tom8 unit whose label is in
that position's label set; pruned to the TOPN best by coherent evidence (summed over the takes of the same text) plus the
reference chains and u+1 successors of kept units. Decodes jointly per identical text (2.1.5 is deterministic) and per
take. Reports the decoded chain, per-position confidence (score loss when the pick is forbidden) and the reference
chains' agreement.
  python coh_real.py SPEC.json [TOPN=60] [MIN_ANCHOR=0.3]"""
import collections
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ARGS = sys.argv[1:]
os.environ.setdefault("CR_ARGS", "|".join(ARGS))
ARGS = os.environ["CR_ARGS"].split("|")
SPEC = json.loads(Path(ARGS[0]).read_text(encoding="utf-8"))
TOPN = int(ARGS[1]) if len(ARGS) > 1 else 60
MIN_ANCHOR = float(ARGS[2]) if len(ARGS) > 2 else 0.3
sys.argv = ["coh_decode.py"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

import numpy as np  # noqa: E402
import scipy.signal as ss  # noqa: E402
import soundfile as sf  # noqa: E402

SR, D, WIN, BETA = 8000, 8, 800, 1.0
SOS = ss.butter(4, [200, 1800], "bandpass", fs=SR, output="sos")
NEG = -1e18
F32 = paths.TOM8
G = {}


def bp(v):
    return ss.sosfiltfilt(SOS, np.asarray(v, np.float64))


def init():
    from mtcuf.voicedb import unit_table
    G["x"] = np.memmap(F32, dtype=np.float32, mode="r")
    ut = unit_table()
    st, du, ph = ut["start"], ut["dur"], ut["phone"]
    G["st"], G["du"] = st, du
    labs = {l for ls in SPEC["labels"] for l in ls}
    G["pool"] = {l: np.array([u for u in range(len(st)) if ph.get(u) == l and st[u] >= 0 and 40 <= du[u] <= 4000])
                 for l in labs}
    G["contig"] = np.r_[False, (st[1:] >= 0) & (np.abs(st[1:] - st[:-1] - du[:-1]) < 8)]
    G["tpl"] = {}


def tpl(u):
    if u not in G["tpl"]:
        st, du = int(G["st"][u]), int(G["du"][u])
        lo = max(0, st - 200)
        t = bp(G["x"][lo:st + du + 200])[st - lo:][:du]
        t = t - t.mean()
        G["tpl"][u] = t / (np.linalg.norm(t) + 1e-12)
    return G["tpl"][u]


def ncc(obs, t):
    L = len(t)
    if len(obs) <= L or L < 1:
        return np.zeros(0)
    c = ss.fftconvolve(obs, t[::-1], "valid")
    e2 = np.concatenate([[0.0], np.cumsum(obs ** 2)])
    return c / (np.sqrt(np.maximum(e2[L:] - e2[:-L], 0)) + 1e-9)


def evid(c, L):
    return np.arctanh(np.clip(c, -0.99, 0.99)) * np.sqrt(L / 80)


def offsets():
    ref = SPEC["ref"][next(iter(SPEC["ref"]))]
    return np.r_[0, np.cumsum([int(G["du"][u]) for u in ref])][:-1]


def locate(stem):
    y, _ = sf.read(paths.data_path(SPEC["cues"]) / "clips" / f"{stem}.wav", dtype="float32")
    obs = bp(y)
    a0, a1 = SPEC["anchor"]
    st, du = G["st"], G["du"]
    at = bp(G["x"][int(st[a0]) - 200:int(st[a1] + du[a1]) + 200])[200:-200]
    at = (at - at.mean()) / (np.linalg.norm(at - at.mean()) + 1e-12)
    c = ncc(obs, at)
    p = int(np.argmax(np.abs(c)))
    return obs, float(c[p]), p + len(at)


def pass1(stem):
    """max evidence of every pooled option per position, in the take's polarity."""
    obs, ac, end = locate(stem)
    if abs(ac) < MIN_ANCHOR:
        return stem, ac, None
    sgn = np.sign(ac)
    offs = offsets()
    out = []
    for k, labs in enumerate(SPEC["labels"]):
        pool = np.concatenate([G["pool"][l] for l in labs])
        lo = end + offs[k] - WIN
        m = np.full(len(pool), -9.0)
        for i, u in enumerate(pool):
            t = tpl(int(u))
            seg = obs[max(0, lo):end + offs[k] + WIN + len(t)]
            c = ncc(seg, t)
            if len(c):
                m[i] = float(evid(sgn * c, len(t)).max())
        out.append(m)
    return stem, ac, out


def pass2(item):
    """evidence arrays over relative start r (0 = anchor end) for the kept options."""
    stem, kept = item
    obs, ac, end = locate(stem)
    sgn = np.sign(ac)
    offs = offsets()
    R = int(offs[-1] + 2 * WIN + 4000)
    out = []
    for k, us in enumerate(kept):
        arrs = []
        for u in us:
            t = tpl(int(u))
            a = np.full(R, NEG)
            lo = max(0, end + offs[k] - WIN)
            seg = obs[lo:end + offs[k] + WIN + len(t)]
            c = ncc(seg, t)
            r0 = lo - end
            if len(c):
                idx = np.arange(len(c)) + r0
                ok = (idx >= 0) & (idx < R)
                a[idx[ok]] = evid(sgn * c[ok], len(t))
            arrs.append(a)
        out.append(arrs)
    return stem, out


def decode(S, dur, pred, starts, R, forbid=None):
    P = len(S)
    prev = None
    hist = []
    for k in range(P):
        cur, bk = {}, {}
        if k:
            keys = list(prev)
            stack = np.stack([prev[i] for i in keys])
            am = stack.argmax(0)
            best = stack[am, np.arange(stack.shape[1])]
            from scipy.ndimage import maximum_filter1d
            bs = maximum_filter1d(best, 2 * D + 1, mode="constant", cval=NEG)
            hist.append((keys, am, best))
        for j, s in enumerate(S[k]):
            if forbid is not None and forbid[0] == k and forbid[1] == j:
                continue
            L = dur[k][j]
            n = R - L
            v = np.full(R, NEG)
            src = np.full(n, -1)
            if k == 0:
                cand = np.full(n, NEG)
                cand[starts[starts < n]] = 0.0
            else:
                cand = bs[:n].copy()
                pj = pred[k][j]
                if pj is not None and pj in prev:
                    cv = prev[pj][:n] + BETA
                    w = cv > cand
                    cand[w] = cv[w]
                    src[w] = pj
            v[L:] = cand + s[:n]
            cur[j] = v
            bk[j] = src
        prev = cur
        hist_bk = bk
        if k == 0:
            back = [bk]
        else:
            back.append(hist_bk)
    jbest, tbest, vbest = None, None, NEG
    for j, v in prev.items():
        t = int(np.argmax(v))
        if v[t] > vbest:
            jbest, tbest, vbest = j, t, float(v[t])
    if jbest is None or vbest <= NEG / 2:
        return NEG, None
    seq, j, t = [jbest], jbest, tbest
    for k in range(P - 1, 0, -1):
        start = t - dur[k][j]
        src = back[k][j][start]
        if src >= 0:
            j, t = int(src), start
        else:
            keys, am, best = hist[k - 1]
            lo, hi = max(0, start - D), min(len(best), start + D + 1)
            tt = lo + int(np.argmax(best[lo:hi]))
            j, t = keys[am[tt]], tt
        seq.append(j)
    return vbest, seq[::-1]


def run_decode(kept, S, label):
    P = len(kept)
    dur = [[int(G["du"][u]) for u in us] for us in kept]
    pred = []
    for k in range(P):
        if k == 0:
            pred.append([None] * len(kept[k]))
            continue
        idx = {int(u): i for i, u in enumerate(kept[k - 1])}
        pred.append([idx.get(int(u) - 1) if G["contig"][u] else None for u in kept[k]])
    R = len(S[0][0])
    starts = np.arange(0, D + 1)
    sc, seq = decode(S, dur, pred, starts, R)
    if seq is None:
        return [-1] * P, [0.0] * P
    conf = []
    for k in range(P):
        sc2, s2 = decode(S, dur, pred, starts, R, forbid=(k, seq[k]))
        conf.append(99.0 if s2 is None else sc - sc2)
    return [int(kept[k][seq[k]]) for k in range(P)], conf


def norm_text(t):
    return re.sub(r"[^a-z ]", "", (t or "").lower()).strip()


def main():
    init()
    cues = json.loads((paths.data_path(SPEC["cues"]) / "cues.json").read_text(encoding="utf-8"))
    stems = [f"c{c['id']}" for c in cues]
    text = {f"c{c['id']}": norm_text(c["text"]) for c in cues}
    with ProcessPoolExecutor(20, initializer=init) as ex:
        p1 = list(ex.map(pass1, stems))
    good = [(s, ac, m) for s, ac, m in p1 if m is not None]
    print(f"{len(good)} of {len(stems)} takes with anchor |NCC| >= {MIN_ANCHOR} "
          f"(anchor NCC median {np.median([abs(a) for _, a, _ in good]):.3f})")
    labels = SPEC["labels"]
    pools = [np.concatenate([G["pool"][l] for l in labs]) for labs in labels]
    tot = [np.sum([m[k] for _, _, m in good], 0) for k in range(len(labels))]
    refs = {int(u) for chain in SPEC["ref"].values() for u in chain}
    kept = []
    for k in range(len(labels)):
        keep = set(int(u) for u in pools[k][np.argsort(-tot[k])[:TOPN]])
        keep |= {u for u in refs if u in set(pools[k].tolist())}
        if k:
            keep |= {u + 1 for u in kept[k - 1] if (u + 1) in set(pools[k].tolist())}
        kept.append(sorted(keep))
    with ProcessPoolExecutor(20, initializer=init) as ex:
        p2 = dict(ex.map(pass2, [(s, kept) for s, _, _ in good]))
    groups = collections.defaultdict(list)
    for s, _, _ in good:
        groups[text[s]].append(s)
    report = {"kept": kept, "groups": {}, "takes": {}}
    refs_by = SPEC["ref"]

    def show(name, seq, conf, n):
        tags = []
        for rn, rc in refs_by.items():
            tags.append(f"{rn} {sum(a == b for a, b in zip(seq, rc))}/{len(rc)}")
        print(f"  {name} ({n} takes; {', '.join(tags)})")
        print("    " + " ".join(f"{u}({c:.1f})" for u, c in zip(seq, conf)))

    for g, ss_ in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        S = [[np.sum([p2[s][k][i] for s in ss_], 0) for i in range(len(kept[k]))] for k in range(len(kept))]
        seq, conf = run_decode(kept, S, g)
        report["groups"][g] = {"takes": ss_, "seq": seq, "conf": conf}
        if len(ss_) >= 2:
            show(f"JOINT '{g[:60]}'", seq, conf, len(ss_))
    S = [[np.sum([p2[s][k][i] for s, _, _ in good], 0) for i in range(len(kept[k]))] for k in range(len(kept))]
    seq, conf = run_decode(kept, S, "ALL")
    report["all"] = {"seq": seq, "conf": conf}
    show("ALL TAKES (assumes one unit chain for every text)", seq, conf, len(good))
    votes = [collections.Counter() for _ in kept]
    for s, _, _ in good:
        S1 = [[p2[s][k][i] for i in range(len(kept[k]))] for k in range(len(kept))]
        sq, cf = run_decode(kept, S1, s)
        report["takes"][s] = {"seq": sq, "conf": cf}
        for k, u in enumerate(sq):
            votes[k][u] += 1
    print("  per-take votes per position (top 3):")
    for k, v in enumerate(votes):
        ref_marks = {rn: rc[k] for rn, rc in refs_by.items()}
        print(f"    {k:2d} {'/'.join(labels[k]):5s} " + "  ".join(f"{u}:{c}" for u, c in v.most_common(3)) +
              "   refs " + " ".join(f"{rn}={u}" for rn, u in ref_marks.items()))
    out = paths.data_path(SPEC["cues"]) / "coh_real.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
