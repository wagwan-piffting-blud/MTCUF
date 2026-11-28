"""Find a station's 2.1.5 TTS speed: speed a clip up by each candidate factor (pitch-preserving), landmark-match every
version against tom8 (spfy2 wb_match.py), and report match strength per factor. The true factor gives the strongest runs.
  python tools/speed_scan.py CLIP.wav OUTDIR [F0=1.00] [F1=1.30] [STEP=0.02]"""
import json
import os
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402


def main():
    clip, out = Path(sys.argv[1]), paths.data_path(sys.argv[2])
    f0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.00
    f1 = float(sys.argv[4]) if len(sys.argv) > 4 else 1.30
    step = float(sys.argv[5]) if len(sys.argv) > 5 else 0.02
    y, sr = sf.read(clip, dtype="float32")
    (out / "clips").mkdir(parents=True, exist_ok=True)
    for f in np.arange(f0, f1 + 1e-9, step):
        z = librosa.effects.time_stretch(y, rate=float(f))
        sf.write(out / "clips" / f"s{f:.3f}.wav", z, sr, subtype="PCM_16")
    vs = out / "vs_tom8.json"
    env = dict(os.environ, SZ_WORKERS="16")
    subprocess.run([sys.executable, str(paths.WBMATCH / "wb_match.py"), "query", "tom8", str(out / "clips"), str(vs)],
                   check=True, env=env, capture_output=True)
    rows = json.loads(vs.read_text())
    print("speed-up   runs>=10  runs>=15  top votes  (true factor = strongest)")
    for stem, n, rs in sorted(rows):
        v = sorted((r["votes"] for r in rs), reverse=True)
        print(f"  {stem[1:]}   {sum(x >= 10 for x in v):6d}   {sum(x >= 15 for x in v):6d}   {v[:5]}")


if __name__ == "__main__":
    main()
