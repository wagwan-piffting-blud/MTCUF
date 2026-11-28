"""Diff two patchwork rank.json files: words whose AT&T break count or rank moved, and the new top 25.
  python tools/rank_diff.py OLD.json NEW.json"""
import json
import sys


def main():
    old = {r["word"]: (i, r) for i, r in enumerate(json.load(open(sys.argv[1], encoding="utf-8")))}
    new = json.load(open(sys.argv[2], encoding="utf-8"))
    moved = []
    for i, r in enumerate(new):
        if r["word"] in old:
            j, o = old[r["word"]]
            moved.append((abs(r["breaks"] - o["breaks"]), r["word"], o["breaks"], r["breaks"], j, i, r["renders"]))
    ch = [m for m in moved if m[0] > 1e-9]
    print(f"{len(new)} words ({len(old)} before); {len(ch)} changed their mean AT&T breaks")
    print(f"{'word':>16s} {'brk old':>7s} {'brk new':>7s} {'rank old':>8s} {'rank new':>8s} {'renders':>7s}")
    for d, w, a, b, j, i, n in sorted(ch, reverse=True)[:25]:
        print(f"{w:>16s} {a:7.2f} {b:7.2f} {j:8d} {i:8d} {n:7d}")
    print("\nnew top 25:")
    for i, r in enumerate(new[:25]):
        j = old[r["word"]][0] if r["word"] in old else -1
        ex = f"{r['excess']:6.2f}" if r["excess"] is not None else "     -"
        print(f"  {i + 1:2d} {r['word']:>16s}  exposure {r['exposure']:6d}  breaks {r['breaks']:5.2f}  excess {ex}"
              f"  (was #{j + 1})")


if __name__ == "__main__":
    main()
