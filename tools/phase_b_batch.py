"""Phase B over a large cue set in batches (full evidence maps for thousands of takes don't fit in memory at once):
the spec's cues are split into BATCH-sized sets (clips hard-linked into data/<cues>_b<k>/), phase_b.py runs on each,
then every take's chain is merged: per position, units by confidence-weighted votes over ALL takes; per take, the
reference chain it agrees with best, and the cue text that follows the decoded span (its context).
  python tools/phase_b_batch.py SPEC.json [BATCH=300] [phase_b args ...]   -> data/<cues>/phase_b_all.json"""
import collections
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

PY = r"C:\Program Files\Python312\python.exe"
HERE = Path(__file__).resolve().parent


def main():
    spec_p = Path(sys.argv[1])
    batch = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    extra = sys.argv[3:]
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    cues_dir = paths.data_path(spec["cues"])
    cues = json.loads((cues_dir / "cues.json").read_text(encoding="utf-8"))
    parts = [cues[i:i + batch] for i in range(0, len(cues), batch)]
    takes = {}
    for k, part in enumerate(parts):
        bd = paths.data_path(f"{spec['cues']}_b{k}")
        out = bd / "phase_b.json"
        if not out.exists():
            (bd / "clips").mkdir(parents=True, exist_ok=True)
            for c in part:
                src, dst = cues_dir / "clips" / f"c{c['id']}.wav", bd / "clips" / f"c{c['id']}.wav"
                if not dst.exists():
                    os.link(src, dst)
            (bd / "cues.json").write_text(json.dumps(part), encoding="utf-8")
            bs = dict(spec, cues=f"{spec['cues']}_b{k}")
            bsp = bd / "spec.json"
            bsp.write_text(json.dumps(bs, indent=1), encoding="utf-8")
            print(f"batch {k + 1}/{len(parts)}: {len(part)} cues", flush=True)
            with open(bd / "phase_b.log", "w", encoding="utf-8") as log:
                r = subprocess.run([PY, str(HERE / "phase_b.py"), str(bsp)] + extra, stdout=log, stderr=subprocess.STDOUT)
            if r.returncode:
                raise SystemExit(f"batch {k} failed, see {bd / 'phase_b.log'}")
        takes.update(json.loads(out.read_text(encoding="utf-8"))["takes"])
    n = len(spec["labels"])
    weight = [collections.Counter() for _ in range(n)]
    votes = [collections.Counter() for _ in range(n)]
    best_ref = collections.Counter()
    by_ctx = collections.defaultdict(collections.Counter)
    for stem, t in takes.items():
        for p, (u, c) in enumerate(zip(t["seq"], t["conf"])):
            votes[p][u] += 1
            weight[p][u] += min(c, 10.0)
        agree = {rn: sum(a == b for a, b in zip(t["seq"], rc)) for rn, rc in spec["ref"].items()}
        rn = max(agree, key=agree.get)
        t["best_ref"], t["best_agree"] = rn, agree[rn]
        best_ref[rn if agree[rn] >= n - 2 else "none"] += 1
        tail = t["text"].lower().split("weather service", 1)[-1].strip().split()
        ctx = tail[0].strip(".,") if tail else "<end>"
        by_ctx[ctx][rn if agree[rn] >= n - 2 else "none"] += 1
    cons = []
    print(f"{len(takes)} takes decoded")
    for p in range(n):
        top = weight[p].most_common(3)
        tw = sum(weight[p].values()) or 1.0
        cons.append({"unit": top[0][0], "share": top[0][1] / tw, "votes": votes[p][top[0][0]],
                     "top": [[u, votes[p][u], round(w / tw, 3)] for u, w in top]})
        refs = " ".join(f"{rn}={rc[p]}" for rn, rc in spec["ref"].items())
        print(f"  {p:2d} {'/'.join(spec['labels'][p]):4s} " +
              "  ".join(f"{u}[{votes[p][u]}, {w / tw:.0%}]" for u, w in top) + f"   refs {refs}")
    print("takes matching a reference chain within 2 positions: " + ", ".join(f"{k} {v}" for k, v in best_ref.most_common()))
    print("by the word after 'weather service':")
    for ctx, c in sorted(by_ctx.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
        print(f"  {ctx:12s} {sum(c.values()):5d}  " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    (cues_dir / "phase_b_all.json").write_text(json.dumps({"spec": spec, "consensus": cons, "takes": takes,
                                                           "best_ref": best_ref, "by_ctx": by_ctx}, indent=1),
                                               encoding="utf-8")
    print(f"-> {cues_dir / 'phase_b_all.json'}")


if __name__ == "__main__":
    main()
