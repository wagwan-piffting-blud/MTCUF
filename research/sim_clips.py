"""Whole Wayback Tom clips through the Phase A broadcast chain (speed 1) at several severities, for landmark-matcher
calibration against real archive takes. Writes data/phaseA/simclips/{raw,sev0.5,...}/STEM.wav (8 kHz PCM16).
  python sim_clips.py [N=150]"""
import os
import sys

N = int(os.environ.get("SIM_N", sys.argv[1] if len(sys.argv) > 1 else 150))
os.environ["SIM_N"] = str(N)
sys.argv = ["phaseA.py", "120", "1", "1.0"]
import subprocess  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import phaseA as A  # noqa: E402

SEVS = (0.5, 1.0, 1.5, 2.0)
OUT = A.OUT / "simclips"


def job(item):
    stem, seed = item
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(A.WB / f"{stem}.mp3"), "-ac", "1", "-ar", "8000",
                                      "-f", "f32le", "-"], capture_output=True).stdout, np.float32).copy()
    sf.write(OUT / "raw" / f"{stem}.wav", y, 8000, subtype="PCM_16")
    for s in SEVS:
        A.SEV = s
        z = A.channel(y, np.random.default_rng(seed), 1.0)
        sf.write(OUT / f"sev{s}" / f"{stem}.wav", np.clip(z, -1, 1), 8000, subtype="PCM_16")
    return stem


def main():
    for d in ["raw"] + [f"sev{s}" for s in SEVS]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in A.WB.glob("*.mp3"))
    rng = np.random.default_rng(3)
    pick = rng.choice(stems, min(N, len(stems)), replace=False)
    with ProcessPoolExecutor(20) as ex:
        done = list(ex.map(job, [(s, int(rng.integers(1 << 30))) for s in pick]))
    print(f"{len(done)} clips -> {OUT}")


if __name__ == "__main__":
    main()
