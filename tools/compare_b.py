"""Compare phase_b reports: per-position consensus share, and how takes split at one position (by following words).
  python tools/compare_b.py CUES_DIR NAME [NAME...] [--split K] [--word WORD]"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402


def flag(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


SPLIT = int(flag("--split", "10"))
WORD = flag("--word", "transmitted")


def after(text, n=3):
    m = re.search(WORD + r"\W+(.*)", text or "", re.I)
    return " ".join(m.group(1).lower().split()[:n]) if m else "-"


def main():
    cues = paths.data_path(sys.argv[1])
    reps = {n: json.loads((cues / f"{n}.json").read_text(encoding="utf-8")) for n in sys.argv[2:]}
    names = list(reps)
    P = len(next(iter(reps.values()))["consensus"])
    print("pos  " + "  ".join(f"{n:>22s}" for n in names))
    for k in range(P):
        print(f"{k:3d}  " + "  ".join(f"{r['consensus'][k]['unit']:>9d} {r['consensus'][k]['share']:4.0%} "
                                      f"v{r['consensus'][k]['votes']:<3d}   " for r in reps.values()))
    for n, r in reps.items():
        print(f"\n{n}: takes split at position {SPLIT} (unit -> following words / rho)")
        by = collections.defaultdict(list)
        for t in r["takes"].values():
            by[t["seq"][SPLIT]].append(t)
        for u, ts in sorted(by.items(), key=lambda kv: -len(kv[1]))[:4]:
            words = collections.Counter(after(t["text"]) for t in ts)
            rhos = sorted(t["rho"] for t in ts)
            print(f"  {u:>7d} [{len(ts):2d}]  rho median {rhos[len(rhos) // 2]:.2f}  " +
                  "; ".join(f"{w} x{c}" for w, c in words.most_common(5)))
    a, b = reps[names[0]]["takes"], reps[names[-1]]["takes"]
    cross = collections.Counter((a[s]["seq"][SPLIT] if s in a else None, b[s]["seq"][SPLIT], b[s]["rho"]) for s in b)
    print(f"\n{names[0]} -> {names[-1]} at position {SPLIT}: (unit before, unit after, rho after) x takes")
    for (u0, u1, rh), c in sorted(cross.items(), key=lambda kv: (-kv[1], kv[0][2])):
        if c > 1 or u0 != u1:
            print(f"  {u0} -> {u1} @ {rh:.2f}  x{c}")


if __name__ == "__main__":
    main()
