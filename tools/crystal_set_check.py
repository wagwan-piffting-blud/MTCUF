"""Which Crystal recording set was Donna cut from? For units an MTCUF decode placed in Donna Wayback clips: waveform NCC
(200-1800 Hz, best lag +-10 ms) of the broadcast span against the unit cut from the 2001 set (rec14, the Mara pack's
own recordings) and from the 2008 set (att_crystal_wavs, located by cross-correlating the 2001 recording into it).
  python tools/crystal_set_check.py WB_TILE.json   (run with MTCUF_DATA=data_crystal, MTCUF_WAYBACK=donna)"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.signal as ss
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402

R = Path(r"/home/wags/Documents/ATTTomMara")
sys.path.insert(0, str(R))
import repo_paths  # noqa: E402,F401
from att_dat import Dat  # noqa: E402

S01 = R / "voices" / "rec14" / "crystal"
S08 = Path(r"I:\tmp_old\~__OLD_SCRIPTS__.~\att_crystal_wavs")
WB = Path(r"D:\__crs\wayback_by_speaker\donna")
_rec, _off = {}, {}


def rec8(path):
    if path not in _rec:
        x, sr = sf.read(str(path), dtype="float64")
        _rec[path] = ss.resample_poly(x, 1, 2) if sr == 16000 else x
    return _rec[path]


def offset(name):
    """Samples (8 kHz) to add to a 2001-set position to land in the 2008 copy."""
    if name not in _off:
        a, b = rec8(S01 / f"{name}.wav"), rec8(S08 / f"{name}.wav")
        c = ss.fftconvolve(b, a[::-1], "valid") if len(b) >= len(a) else None
        _off[name] = int(np.argmax(c)) if c is not None else None
    return _off[name]


def ncc_best(obs, tpl, lag=80):
    t = (tpl - tpl.mean()) / (np.linalg.norm(tpl - tpl.mean()) + 1e-12)
    best = -1.0
    for d in range(-lag, lag + 1, 2):
        s = obs[max(0, d):max(0, d) + len(t)] if d >= 0 else None
        if s is None or len(s) < len(t):
            continue
        s = s - s.mean()
        best = max(best, float(s @ t / (np.linalg.norm(s) + 1e-12)))
    return best


def main():
    d = Dat(R / "voices" / "data51_mara_bundle" / "en_us" / "Mara" / "Mara.dat")
    takes = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["takes"]
    rows = []
    for stem, t in takes.items():
        if not t:
            continue
        x, _ = sf.read(WB / f"{stem}.wav", dtype="float64")
        xb = M.bandpass(x).astype(np.float64)
        for p in t["positions"]:
            u = p["unit"]
            name = d.rec_names[int(d.units["file"][u])]
            s, n = int(d.units["start"][u]) * 8, int(d.units["dur"][u]) * 8
            if n < 160 or not (S08 / f"{name}.wav").exists():
                continue
            a = rec8(S01 / f"{name}.wav")
            o = offset(name)
            if o is None:
                continue
            b = rec8(S08 / f"{name}.wav")
            seg = xb[p["start"] - 80:p["start"] + n + 80]
            v1 = ncc_best(seg, M.bandpass(a[s:s + n]).astype(np.float64))
            v8 = ncc_best(seg, M.bandpass(b[o + s:o + s + n]).astype(np.float64))
            rows.append((v1, v8))
            print(f"{stem[:30]:30s} {p['label']:3s} {u:7d} {name:14s} 2001 {v1:5.2f}  2008 {v8:5.2f}")
    a = np.array(rows)
    print(f"median NCC: 2001 set {np.median(a[:, 0]):.3f}, 2008 set {np.median(a[:, 1]):.3f} ({len(a)} units)")


if __name__ == "__main__":
    main()
