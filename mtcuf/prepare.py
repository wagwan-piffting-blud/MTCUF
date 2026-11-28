"""One-time data preparation: data/tom8.f32 (tom8.vdb u-law -> float32) and data/units.bin (tom.vin unit table +
spfy_dump_voice.exe labels).
  python -m mtcuf.prepare [--force]"""
import sys

import numpy as np

from . import paths, voicedb


def main():
    force = "--force" in sys.argv
    paths.DATA.mkdir(parents=True, exist_ok=True)
    if force or not paths.TOM8.exists():
        x = voicedb.tom8_pcm()
        x.astype(np.float32).tofile(paths.TOM8)
        print(f"{paths.TOM8}: {len(x):,} samples ({len(x) / voicedb.SR / 3600:.2f} h)")
    else:
        print(f"{paths.TOM8}: present")
    if force or not paths.UNITS.exists():
        st, du, ph = voicedb.build_unit_table()
        n, nl = voicedb.write_units_bin(st, du, ph)
        print(f"{paths.UNITS}: {n:,} units, {nl} labels, {int((st >= 0).sum()):,} located in tom8")
    else:
        print(f"{paths.UNITS}: present")


if __name__ == "__main__":
    main()
