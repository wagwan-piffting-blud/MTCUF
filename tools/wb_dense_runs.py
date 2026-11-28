"""wb_dense.py with a confidence per whole RUN (same arguments, same output plus three keys per position).

wb_dense's confidence is per half-phone: how much the best path loses when that one unit is forbidden. On off-air
audio one half-phone carries too little evidence for that, yet the units of a run (consecutive inventory units,
i.e. a stretch of one recording) stand or fall together, and their evidence adds up. So for every decoded run of
RUN_MIN or more positions the chunk is decoded once more with ALL the run's units forbidden at their positions:
    run_conf = best path score - best path score without the run
Each position gets "run" (index of its run in the chunk), "run_len" and "run_conf" (a run shorter than RUN_MIN: its
own conf; a run with no other option at some position: null). wb_dense.py itself is not changed: this wraps
wb_tile.decode_obs to see what a chunk was decoded with.
  python tools/wb_dense_runs.py OUT_DIR ...      (env RUN_MIN, default 3; MTCUF_MODE=frame works the same)"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_dense as WD  # noqa: E402
import wb_tile as W  # noqa: E402

RUN_MIN = int(os.environ.get("RUN_MIN", 3))
LAST, RUNS = {}, {}
_decode_obs = W.decode_obs
_decode_chunk = WD.decode_chunk
_clip = WD.clip


def decode_obs(obs, labels, starts, wix, wk=None, j=None, kept=None, sgn=None, prior=None):
    r = _decode_obs(obs, labels, starts, wix, wk=wk, j=j, kept=kept, sgn=sgn, prior=prior)
    LAST.update(obs=obs, labels=labels, starts=starts, wix=wix, wk=wk, j=j, kept=kept, sgn=sgn, prior=prior, r=r)
    return r


def decode_chunk(obs, fw, words, phones, pairs, extra, wk=None):
    LAST.clear()
    r, key = _decode_chunk(obs, fw, words, phones, pairs, extra, wk=wk)
    if r is None or LAST.get("r") is not r or LAST.get("kept") is None:
        return r, key
    ps, kept = r["positions"], LAST["kept"]
    runs, cur = [], [0]
    for k in range(1, len(ps)):
        if ps[k]["contig"]:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    grid = W.GRID
    try:
        if W.MODE != "frame":
            W.GRID = [r["rho"]]
        for ri, run in enumerate(runs):
            rc = None
            if len(run) < RUN_MIN:
                rc = ps[run[0]]["conf"] if len(run) == 1 else min(ps[k]["conf"] for k in run)
            else:
                k2 = [list(us) for us in kept]
                for k in run:
                    k2[k] = [u for u in k2[k] if int(u) != ps[k]["unit"]]
                if all(len(us) for us in k2):
                    r2 = _decode_obs(LAST["obs"], LAST["labels"], LAST["starts"], LAST["wix"], wk=LAST["wk"], j=LAST["j"],
                                     kept=k2, sgn=r["sign"], prior=LAST["prior"])
                    rc = 99.0 if r2 is None else round(float(r["score"] - r2["score"]), 3)
            for k in run:
                # a position decoded more than once (speed probe, halved chunk) keeps its last decode, as wb_dense does
                RUNS[tuple(key[k])] = (ri, len(run), rc)
    finally:
        W.GRID = grid
    return r, key


def clip(stem, fe_dir, extra_dir, cands_dir=None):
    RUNS.clear()
    out = _clip(stem, fe_dir, extra_dir, cands_dir)
    for q in out["positions"]:
        ri, n, rc = RUNS.get((q["p"], q["h"]), (None, 1, q["conf"]))
        q.update(run=ri, run_len=n, run_conf=rc)
    return out


W.decode_obs = decode_obs
WD.decode_chunk = decode_chunk
WD.clip = clip

if __name__ == "__main__":
    WD.main()
