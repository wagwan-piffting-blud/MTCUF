"""Does a clip keep waveform phase? For its strongest landmark runs (real tom8 audio), max |NCC| of the band-passed
tom8 run against the band-passed clip (+-LAG), vs the same run placed at a random tom8 position (null).
  python tools/phase_check.py VS.json STEM CLIP.wav [MIN_VOTES=15]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine, reference, voicedb  # noqa: E402

LAG = 400


def ncc_at(obs, tpl, c0):
    w = obs[max(0, c0 - LAG):c0 + len(tpl) + LAG].astype(np.float64)
    t = tpl - tpl.mean()
    t /= np.linalg.norm(t) + 1e-12
    c = reference.ncc(w, t)
    return float(np.abs(c).max()) if len(c) else 0.0


def main():
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rs = next(r for s, _, r in rows if s == sys.argv[2])
    minv = int(sys.argv[4]) if len(sys.argv) > 4 else 15
    y, _ = sf.read(sys.argv[3], dtype="float32")
    obs = engine.bandpass(y).astype(np.float64)
    x = voicedb.tom8()
    rng = np.random.default_rng(0)
    for r in sorted((r for r in rs if r["votes"] >= minv), key=lambda r: -r["votes"]):
        (c0, c1), (s0, s1) = r["clip_t"], r["src"]
        tpl = engine.bandpass(x[s0 - 200:s1 + 200])[200:-200].astype(np.float64)
        true = ncc_at(obs, tpl, c0)
        null = []
        for _ in range(20):
            q = int(rng.integers(1000, len(x) - 10000))
            null.append(ncc_at(obs, engine.bandpass(x[q - 200:q + (s1 - s0) + 200])[200:-200].astype(np.float64), c0))
        print(f"  t {c0 / 8000:6.2f} s  votes {r['votes']:3d}  {(s1 - s0) / 8:4.0f} ms  NCC true {true:.3f}  "
              f"random-position null {np.median(null):.3f} (max {np.max(null):.3f})")


if __name__ == "__main__":
    main()
