"""Decoder-free vote between candidate chains for the half-phones before an anchor (phase_b_pre output): each candidate
+ the anchor run becomes ONE template (tom8 pieces butted together, WSOLA-scaled by the take's rho, band-passed) and is
matched by full NCC in every take, within +-VPAD of where the anchor was located. Long templates separate chains that
short units can't. Per context: wins per candidate and the median NCC margin of the winner over the runner-up.
  python tools/chain_vote.py PRE_OUT.json "NAME=u,u,u,u" ... [--ctx C1,C2,...]"""
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

VPAD = 400
ST, DU, LAB, LABS = voicedb.units()
X = voicedb.tom8()


def raw(chain):
    out, run = [], [chain[0]]
    for u in chain[1:]:
        if u == run[-1] + 1:
            run.append(u)
        else:
            out.append(run)
            run = [u]
    out.append(run)
    return np.concatenate([np.asarray(X[ST[r[0]]:ST[r[-1]] + DU[r[-1]]], np.float64) for r in out])


def template(chain, rho):
    x = raw(chain)
    if rho != 1.0:
        x = np.asarray(wsola(np.r_[np.zeros(600), x, np.zeros(600)], rho), np.float64)
        pad = int(round(600 * rho))
        x = x[pad:len(x) - pad]
    return M.bandpass(x).astype(np.float64)


def norm_ncc(obs, t):
    t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
    e2 = np.r_[0.0, np.cumsum(obs ** 2)]
    c = ss.fftconvolve(obs, t[::-1], "valid")
    return c / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)


def main():
    args = sys.argv[1:]
    ctxs = None
    if "--ctx" in args:
        i = args.index("--ctx")
        ctxs = set(args[i + 1].split(","))
        del args[i:i + 2]
    d = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    cues = paths.data_path(d["spec"]["cues"])
    anchor = list(range(d["spec"]["anchor"][0], d["spec"]["anchor"][1] + 1))
    cands = {}
    for a in args[1:]:
        n, us = a.split("=", 1)
        cands[n] = [int(u) for u in us.split(",")]
    pre_len = {n: sum(int(DU[u]) for u in c) for n, c in cands.items()}
    cache = {}

    def tpl(n, rho):
        if (n, rho) not in cache:
            cache[n, rho] = template(cands[n] + anchor, rho)
        return cache[n, rho]

    takes = [(s, t) for s, t in d["takes"].items() if ctxs is None or t["ctx"] in ctxs]
    for s, t in takes:
        for n in cands:
            tpl(n, t["rho"])

    def one(item):
        stem, t = item
        y, _ = sf.read(cues / "clips" / f"{stem}.wav", dtype="float64")
        obs = M.bandpass(y).astype(np.float64)
        sg = np.sign(t["anchor_ncc"]) or 1.0
        sc = {}
        for n in cands:
            tp = tpl(n, t["rho"])
            st = t["anchor_start"] - int(round(pre_len[n] * t["rho"]))
            lo = max(0, st - VPAD)
            seg = obs[lo:st + len(tp) + VPAD]
            sc[n] = float((sg * norm_ncc(seg, tp)).max()) if len(seg) > len(tp) else -1.0
        return t["ctx"], sc

    with ThreadPoolExecutor(os.cpu_count()) as ex:
        res = list(ex.map(one, takes))
    by = collections.defaultdict(list)
    for ctx, sc in res:
        by[ctx].append(sc)
    print("candidates: " + "  ".join(f"{n}={' '.join(map(str, c))}" for n, c in cands.items()))
    for ctx, scs in sorted(by.items(), key=lambda kv: -len(kv[1])):
        wins = collections.Counter()
        margin = collections.defaultdict(list)
        for sc in scs:
            r = sorted(sc.items(), key=lambda kv: -kv[1])
            wins[r[0][0]] += 1
            margin[r[0][0]].append(r[0][1] - r[1][1])
        print(f"  {ctx:10s} {len(scs):5d}  " + "  ".join(
            f"{n} {k} ({k / len(scs):.0%}, margin {np.median(margin[n]):.3f})" for n, k in wins.most_common(4)))


if __name__ == "__main__":
    main()
