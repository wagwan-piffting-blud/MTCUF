"""phase_b_pre output: per context, the chain vote among CONFIDENT takes only (every pre position's confidence >= MIN).
  python tools/pre_conf.py OUT.json [MIN=1.0] [CTX ...]"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
mn = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
want = set(sys.argv[3:])
by = collections.defaultdict(list)
for t in d["takes"].values():
    by[t["ctx"]].append(t)
for ctx, ts in sorted(by.items(), key=lambda kv: -len(kv[1])):
    if want and ctx not in want:
        continue
    conf = [min(t["conf"]) for t in ts]
    ok = [t for t in ts if min(t["conf"]) >= mn]
    c = collections.Counter(tuple(t["seq"]) for t in ok)
    print(f"{ctx:10s} {len(ts):5d} takes, median min-conf {np.median(conf):.2f}; {len(ok)} confident:  " +
          "   ".join(f"{' '.join(map(str, ch))} ({k})" for ch, k in c.most_common(3)))
