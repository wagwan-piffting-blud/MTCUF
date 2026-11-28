"""MTCUF data for AT&T Crystal (the recordings Speechify 2.1.5 Donna was cut from; the Mara pack keeps Crystal 1.4
unit numbering): every 1.4 recording (ATTTomMara rec14\\crystal, 16 kHz) resampled to 8 kHz and concatenated with
GAP silent samples between recordings, plus the unit table (Mara.dat: start / dur in ms within each recording,
half-phone labels -> phone names). Written as <OUT>\\tom8.f32 + <OUT>\\units.bin, the file names the engine loads,
so MTCUF_DATA=<OUT> points every tool at Crystal. Unit ids = Mara pack unit numbers.
  python tools/prepare_crystal.py [OUT=data_crystal]"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from mtcuf import voicedb  # noqa: E402

R = Path(r"/home/wags/Documents/ATTTomMara")
sys.path.insert(0, str(R))
import repo_paths  # noqa: E402,F401
from att_dat import PHONES, Dat  # noqa: E402

GAP = 320


def load(name):
    x, sr = sf.read(str(R / "voices" / "rec14" / "crystal" / f"{name}.wav"), dtype="float64", always_2d=True)
    x = x.mean(1)
    return resample_poly(x, 1, 2).astype(np.float32) if sr == 16000 else None


def main():
    out = REPO / (sys.argv[1] if len(sys.argv) > 1 else "data_crystal")
    out.mkdir(parents=True, exist_ok=True)
    d = Dat(R / "voices" / "data51_mara_bundle" / "en_us" / "Mara" / "Mara.dat")
    u = d.units
    recs = sorted(d.rec_names)
    with ThreadPoolExecutor(24) as ex:
        audio = dict(zip(recs, ex.map(load, [d.rec_names[r] for r in recs])))
    base, pos, parts = {}, 0, []
    for r in recs:
        x = audio[r]
        if x is None:
            continue
        base[r] = pos
        parts += [x, np.zeros(GAP, np.float32)]
        pos += len(x) + GAP
    pcm = np.concatenate(parts)
    pcm.tofile(out / "tom8.f32")
    start = np.full(len(u), -1, np.int64)
    dur = np.zeros(len(u), np.int64)
    phone = {}
    for k in range(len(u)):
        r = int(u["file"][k])
        if r not in base:
            continue
        s, n = int(u["start"][k]) * 8, int(u["dur"][k]) * 8
        if s + n > len(audio[r]):
            continue
        start[k], dur[k] = base[r] + s, n
        nm = int(u["name"][k]) // 2
        phone[k] = PHONES[nm] if nm < len(PHONES) else "?"
    n, nl = voicedb.write_units_bin(start, dur, phone, out / "units.bin")
    (out / "recordings.json").write_text(json.dumps({d.rec_names[r]: base[r] for r in base}), encoding="utf-8")
    print(f"{out}: {len(pcm):,} samples ({len(pcm) / 8000 / 3600:.2f} h), {len(base)} recordings; "
          f"{n:,} units ({int((start >= 0).sum()):,} located), {nl} labels")


if __name__ == "__main__":
    main()
