"""Candidate chains for the first positions of a wb_tile decode, scored on that clean clip run by run: each contiguous
run is one WSOLA-scaled template (rigid inside a run is valid), placed where the previous run ended +-SLIP, best NCC;
score = length-weighted mean NCC. The anchor = the decode's own placement of position N.
  python tools/run_check.py WB_TILE.json STEM N "NAME=u,u,..." ..."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
from mtcuf.wsola import wsola  # noqa: E402

SLIP = 48
ST, DU, _, _ = voicedb.units()
X = voicedb.tom8()


def runs(chain):
    out = [[chain[0]]]
    for u in chain[1:]:
        if u == out[-1][-1] + 1:
            out[-1].append(u)
        else:
            out.append([u])
    return out


def tpl(run, rho):
    """wsola output runs ~320 samples short of len * rho, so the right side gets extra context."""
    s0, s1 = int(ST[run[0]]), int(ST[run[-1]] + DU[run[-1]])
    x = np.asarray(X[s0 - 600:s1 + 1000], np.float64)
    if rho != 1.0:
        x = np.asarray(wsola(x, rho), np.float64)
    pad = int(round(600 * rho))
    return M.bandpass(x)[pad:pad + int(round((s1 - s0) * rho))].astype(np.float64)


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a @ a) * (b @ b))
    return float(a @ b / d) if d > 0 else -1.0


d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
stem, n = sys.argv[2], int(sys.argv[3])
t = d["takes"][stem]
rho, sg = t["rho"], t["sign"]
x, _ = sf.read(paths.WAYBACK_TOM / f"{stem}.wav", dtype="float64")
obs = M.bandpass(x).astype(np.float64)
end = t["positions"][n]["start"]
for arg in sys.argv[4:]:
    name, us = arg.split("=")
    chain = [int(u) for u in us.split(",")]
    # walk backwards from the anchor: each run must end where the next one starts (+-SLIP)
    tot, wsum, nxt, parts = 0.0, 0.0, end, []
    for r in reversed(runs(chain)):
        tp = tpl(r, rho)
        best = (-2.0, 0)
        for s in range(nxt - len(tp) - SLIP, nxt - len(tp) + SLIP + 1):
            if s >= 0 and len(tp) > 16:
                v = sg * ncc(obs[s:s + len(tp)], tp)
                if v > best[0]:
                    best = (v, s)
        tot += best[0] * len(tp)
        wsum += len(tp)
        nxt = best[1]
        parts.append(f"{r[0]}{'-' + str(r[-1]) if len(r) > 1 else ''}:{best[0]:.2f}")
    print(f"{name:10s} {tot / wsum:6.3f}   " + "  ".join(reversed(parts)))
