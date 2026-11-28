"""Unit start / duration units of the Crystal 1.4 pack vs its extracted recordings (rec14/crystal, 16 kHz).
  python tools/crystal_probe.py"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

R = Path(r"/home/wags/Documents/ATTTomMara")
sys.path.insert(0, str(R))
import repo_paths  # noqa: E402,F401
from att_dat import Dat  # noqa: E402

d = Dat(R / "voices" / "data51_mara_bundle" / "en_us" / "Mara" / "Mara.dat")
u = d.units
print(f"units {len(u)}, recordings {len(d.rec_names)}")
for r in list(d.rec_names)[:8] + [d.rec_index["wsj1_003.14"]]:
    idx = np.flatnonzero(u["file"] == r)
    if not len(idx):
        continue
    p = R / "voices" / "rec14" / "crystal" / f"{d.rec_names[r]}.wav"
    n = sf.info(str(p)).frames if p.exists() else -1
    end = int((u["start"][idx].astype(np.int64) + u["dur"][idx]).max())
    gaps = np.diff(u["start"][idx].astype(np.int64))[:5]
    print(f"{d.rec_names[r]:14s} units {len(idx):4d} first start {int(u['start'][idx].min()):8d} max end {end:8d} "
          f"wav {n:8d} samples ({n / 16000 if n > 0 else 0:.2f} s)  durs {u['dur'][idx][:5]} start steps {gaps}")
