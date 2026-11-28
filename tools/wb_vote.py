"""Candidate "pre" chains + anchor matched whole against clean Wayback clips (wb_tile output gives where the anchor's
first unit was placed).  python tools/wb_vote.py WB_TILE.json ANCHOR_POS "NAME=u,u,..." ..."""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chain_vote import DU, M, VPAD, norm_ncc, template  # noqa: E402
from mtcuf import paths  # noqa: E402

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
k0 = int(sys.argv[2])
cands = {a.split("=")[0]: [int(u) for u in a.split("=")[1].split(",")] for a in sys.argv[3:]}
for stem, t in d["takes"].items():
    ps = t["positions"]
    anchor = [p["unit"] for p in ps[k0:k0 + 6]]
    x, _ = sf.read(paths.WAYBACK_TOM / f"{stem}.wav", dtype="float64")
    obs = M.bandpass(x).astype(np.float64)
    sc = {}
    for n, c in cands.items():
        tp = template(c + anchor, t["rho"])
        st = ps[k0]["start"] - int(round(sum(int(DU[u]) for u in c) * t["rho"]))
        seg = obs[max(0, st - VPAD):st + len(tp) + VPAD]
        sc[n] = float((t["sign"] * norm_ncc(seg, tp)).max())
    print(f"{stem}: anchor {anchor[0]}-{anchor[-1]}  " + "  ".join(f"{n} {v:.3f}" for n, v in
                                                                  sorted(sc.items(), key=lambda kv: -kv[1])))
