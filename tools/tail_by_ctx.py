"""Most common decoded chains over positions A..B of a phase_b_all.json, split by the word after a split phrase.
  python tools/tail_by_ctx.py PHASE_B_ALL.json A B "weather service" [TOP_CTX=8] [TOP_CHAINS=3]"""
import collections
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
a, b, split = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].lower()
nctx = int(sys.argv[5]) if len(sys.argv) > 5 else 8
nch = int(sys.argv[6]) if len(sys.argv) > 6 else 3
by = collections.defaultdict(collections.Counter)
conf = collections.defaultdict(list)
for t in d["takes"].values():
    tail = t["text"].lower().split(split, 1)[-1].strip().split()
    ctx = tail[0].strip(".,") if tail else "<end>"
    ch = tuple(t["seq"][a:b + 1])
    by[ctx][ch] += 1
    conf[ctx, ch].append(sum(t["conf"][a:b + 1]) / (b - a + 1))
refs = {tuple(v[a:b + 1]): k for k, v in d["spec"]["ref"].items()}
for ctx, c in sorted(by.items(), key=lambda kv: -sum(kv[1].values()))[:nctx]:
    n = sum(c.values())
    print(f"{ctx:10s} {n:5d} takes")
    for ch, k in c.most_common(nch):
        tag = refs.get(ch, "")
        mc = sorted(conf[ctx, ch])[len(conf[ctx, ch]) // 2]
        print(f"    {k:4d} ({k / n:4.0%}) conf {mc:5.2f}  {' '.join(map(str, ch))}  {tag}")
