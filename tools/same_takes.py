"""Do two phase_b reports decode every take identically? (rho, unit chain, score, confidence)
  python tools/same_takes.py CUES_DIR NAME_A NAME_B"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402


def main():
    cues = paths.data_path(sys.argv[1])
    a, b = (json.loads((cues / f"{n}.json").read_text(encoding="utf-8"))["takes"] for n in sys.argv[2:4])
    both = sorted(set(a) & set(b))
    rho = sum(a[s]["rho"] == b[s]["rho"] for s in both)
    seq = sum(a[s]["seq"] == b[s]["seq"] for s in both)
    dsc = max(abs(a[s]["score"] - b[s]["score"]) for s in both)
    dcf = max(float(np.max(np.abs(np.array(a[s]["conf"]) - np.array(b[s]["conf"])))) for s in both)
    print(f"takes {len(a)} / {len(b)}, in both {len(both)}: same rho {rho}, same chain {seq}; "
          f"|score diff| max {dsc:.2e}, |confidence diff| max {dcf:.2e}")
    return 0 if len(a) == len(b) == len(both) == rho == seq and dsc < 1e-3 and dcf < 1e-3 else 1


if __name__ == "__main__":
    sys.exit(main())
