"""Landmark runs of one clip against tom8, in clip-time order, as tom8 uid label strings (to find a word's units).
  python tools/runs_text.py VS.json STEM [T0_S] [T1_S] [MIN_VOTES=6]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import voicedb  # noqa: E402


def main():
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    stem = sys.argv[2]
    t0 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    t1 = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
    minv = int(sys.argv[5]) if len(sys.argv) > 5 else 6
    ut = voicedb.unit_table()
    for s, _, rs in rows:
        if s != stem:
            continue
        for r in sorted(rs, key=lambda r: r["clip_t"][0]):
            a = r["clip_t"][0] / 8000
            if r["votes"] < minv or not t0 <= a <= t1:
                continue
            us = sorted({voicedb.uid_at(ut, x) for x in range(r["src"][0], r["src"][1], 40)} - {-1})
            lab = " ".join(f"{ut['phone'].get(u, '?')}" for u in us)
            print(f"  {a:7.2f}-{r['clip_t'][1] / 8000:6.2f} s  votes {r['votes']:3d}  uids {us[0] if us else -1}-"
                  f"{us[-1] if us else -1}  [{lab}]")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
