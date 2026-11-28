"""A station's 2.1.5 TTS speed from landmark-run pairs of one clip: two runs whose tom8 positions are 0.1-4 s apart in
the same recording region, ratio = clip spacing / tom8 spacing (> 1 = slower than tom8). The mode of the ratios is
the speed factor; unrelated pairs scatter.
  python tools/speed_pairs.py VS.json STEM [MIN_VOTES=8]"""
import json
import sys
from pathlib import Path

import numpy as np


def main():
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    stem = sys.argv[2]
    minv = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    rs = next(r for s, _, r in rows if s == stem)
    rs = sorted((r for r in rs if r["votes"] >= minv), key=lambda r: r["src"][0])
    rat = []
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            ds = rs[j]["src"][0] - rs[i]["src"][0]
            if ds > 32000:
                break
            dc = rs[j]["clip_t"][0] - rs[i]["clip_t"][0]
            if ds >= 800 and dc > 0 and 0.7 <= dc / ds <= 1.5:
                rat.append(dc / ds)
    rat = np.array(rat)
    print(f"{len(rs)} runs >= {minv} votes; {len(rat)} same-region pairs")
    if len(rat):
        h, e = np.histogram(rat, bins=np.arange(0.7, 1.5001, 0.01))
        for k in np.argsort(-h)[:6]:
            print(f"  clip/tom8 = {e[k] + 0.005:.3f}: {h[k]} pairs")
        print(f"  median of pairs within 0.03 of the mode: "
              f"{np.median(rat[np.abs(rat - (e[np.argmax(h)] + 0.005)) < 0.03]):.4f}")


if __name__ == "__main__":
    main()
