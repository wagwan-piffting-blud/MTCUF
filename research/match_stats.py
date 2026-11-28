"""Landmark-matcher statistics per *_vs_tom8.json, for matching simulated severities to the real archive.
  python match_stats.py LABEL=FILE [LABEL=FILE ...]"""
import json
import sys

import numpy as np


def stats(path):
    rows = json.loads(open(path, encoding="utf-8").read())
    secs = sum(n for _, n, _ in rows) / 8000
    top = np.array([max((r["votes"] for r in rs), default=0) for _, _, rs in rows])
    out = {"clips": len(rows), "top_med": np.median(top), "top_p90": np.percentile(top, 90)}
    for v in (5, 10, 20):
        L = np.array([r["clip_t"][1] - r["clip_t"][0] for _, _, rs in rows for r in rs if r["votes"] >= v]) / 8
        out[f"r{v}_per_s"] = len(L) / secs
        out[f"r{v}_ms"] = np.median(L) if len(L) else 0
        out[f"cov{v}"] = L.sum() / 1000 / secs
    return out


def main():
    cols = None
    for arg in sys.argv[1:]:
        lab, f = arg.split("=", 1)
        s = stats(f)
        if cols is None:
            cols = list(s)
            print(f"{'set':10s} " + " ".join(f"{c:>9s}" for c in cols))
        print(f"{lab:10s} " + " ".join(f"{s[c]:9.3f}" if isinstance(s[c], float) else f"{s[c]:9}" for c in cols))


if __name__ == "__main__":
    main()
