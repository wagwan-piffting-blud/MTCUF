"""Which tom8 units sound in a time window of a clip: every unit carrying each given label is scored by coherent
evidence at every lag in [T0, T1] (GPU), best placement per unit; prints the top N per label with their time, so the
true chain shows up as consecutive uids at consecutive times. Works on slowed stations (units are short).
  python tools/unit_scan.py CLIP.wav T0 T1 LABEL[,ALT] [LABEL ...] [--top 5]"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine, voicedb  # noqa: E402


def main():
    args = sys.argv[1:]
    top = 5
    if "--top" in args:
        i = args.index("--top")
        top = int(args[i + 1])
        args = args[:i] + args[i + 2:]
    clip, t0, t1, labsets = args[0], float(args[1]), float(args[2]), [a.split(",") for a in args[3:]]
    y, sr = sf.read(clip, dtype="float32")
    obs = engine.bandpass(y)
    st, du, lab, labs = voicedb.units()
    a, b = int(t0 * sr), int(t1 * sr)
    seen = {}
    for ls in labsets:
        key = ",".join(ls)
        if key in seen:
            continue
        ids = [labs.index(l) for l in ls if l in labs]
        us = np.where(np.isin(lab, ids) & (st >= 0) & (du >= 40) & (du <= 4000))[0]
        maps, off = engine.evidence(obs, us, np.full(len(us), a), np.full(len(us), b - a), 1.0, full=True)
        best = np.array([maps[o:o + (b - a)].max() for o in off])
        pos = np.array([int(np.argmax(maps[o:o + (b - a)])) for o in off])
        neg = engine.evidence(obs, us, np.full(len(us), a), np.full(len(us), b - a), -1.0)
        order = np.argsort(-np.maximum(best, neg))[:top]
        seen[key] = [(int(us[i]), float(max(best[i], neg[i])), (a + pos[i]) / sr, "+" if best[i] >= neg[i] else "-")
                     for i in order]
        print(f"{key:8s} ({len(us)} units): " + "  ".join(f"{u}@{t:.3f}s {e:.2f}{s}" for u, e, t, s in seen[key]))


if __name__ == "__main__":
    main()
