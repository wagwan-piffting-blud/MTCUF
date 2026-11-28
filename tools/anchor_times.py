"""Where does a spec's anchor sound in each take? Full-clip NCC with WSOLA-scaled anchor templates (rho grid, as in
phase_b). Writes <cues>/anchor_times.json {stem: anchor start (s)} for takes with |NCC| >= MIN (default 0.3), the
format ATTTomMara tools/utab/build_crs_trials.py reads in place of landmark runs.
  python tools/anchor_times.py SPEC.json [MIN=0.3]"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import engine as M  # noqa: E402
from mtcuf import paths, voicedb  # noqa: E402
import make_spec as MS  # noqa: E402


def main():
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    mn = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
    cdir = paths.data_path(spec["cues"])
    st, du, _, _ = voicedb.units()
    M.lib()
    tpls = MS.stretched(*spec["anchor"], st, du, voicedb.tom8())

    def one(p):
        y, _ = sf.read(p, dtype="float32")
        obs = M.bandpass(y).astype(np.float64)
        e2 = np.r_[0.0, np.cumsum(obs ** 2)]
        best = (0.0, 0)
        for t in tpls:
            if len(t) >= len(obs):
                continue
            t = t.astype(np.float64)
            t = (t - t.mean()) / (np.linalg.norm(t - t.mean()) + 1e-12)
            c = MS.ss.fftconvolve(obs, t[::-1], "valid") / (np.sqrt(np.maximum(e2[len(t):] - e2[:-len(t)], 0)) + 1e-9)
            k = int(np.argmax(np.abs(c)))
            if abs(c[k]) > abs(best[0]):
                best = (float(c[k]), k)
        return p.stem, best

    clips = sorted((cdir / "clips").glob("*.wav"))
    with ThreadPoolExecutor(16) as ex:
        res = dict(ex.map(one, clips))
    out = {s: k / 8000 for s, (c, k) in res.items() if abs(c) >= mn}
    (cdir / "anchor_times.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{spec['cues']}: anchor located in {len(out)} of {len(clips)} takes -> {cdir / 'anchor_times.json'}")


if __name__ == "__main__":
    main()
