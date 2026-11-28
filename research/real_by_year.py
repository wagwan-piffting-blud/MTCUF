"""Per-take top landmark votes of real archive takes vs tom8, grouped by recording year (voice-version drift check).
  python real_by_year.py CUEDIR"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
cues = {f"c{c['id']}": c for c in json.loads((D / "cues.json").read_text(encoding="utf-8"))}
rows = json.loads((D / "vs_tom8.json").read_text(encoding="utf-8"))
by = collections.defaultdict(list)
for stem, n, rs in rows:
    m = re.search(r"(20\d\d|19\d\d)", Path(cues[stem]["audio"]).name)
    top = max((r["votes"] for r in rs), default=0)
    r10 = sum(1 for r in rs if r["votes"] >= 10) / (n / 8000)
    by[m.group(1) if m else "?"].append((top, r10, Path(cues[stem]["audio"]).name))
for y in sorted(by):
    v = by[y]
    print(f"{y}: takes {len(v):3d}  top-votes med {np.median([t for t, _, _ in v]):5.1f} max {max(t for t, _, _ in v):3d}  "
          f">=10-vote runs/s {np.mean([r for _, r, _ in v]):.3f}")
allv = sorted((t, f) for v in by.values() for t, _, f in v)
print("best takes:", allv[-6:])
