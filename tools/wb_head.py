"""First N positions of wb_tile outputs: unit, confidence and rho per clip, plus the chain tally.
  python tools/wb_head.py N WB_TILE.json [...]"""
import collections
import json
import sys
from pathlib import Path

n = int(sys.argv[1])
tally = collections.Counter()
for p in sys.argv[2:]:
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    for stem, t in d["takes"].items():
        if not t:
            continue
        ps = t["positions"][:n + 1]
        tally[tuple(q["unit"] for q in ps[:n])] += 1
        print(f"{stem:36s} rho {t['rho']:.2f}  " + "  ".join(f"{q['label']}:{q['unit']}({q['conf']:.1f})" for q in ps))
print("chains:")
for ch, k in tally.most_common():
    print(f"  {k:3d}  {' '.join(map(str, ch))}")
