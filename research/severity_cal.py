"""Effective channel severity of the real CRS archive. Single-take fidelity rho = correlation of per-band z-scored
log-mel (take resampled to source length) against the clean tom8 source over the same run.
  real: landmark runs (votes >= MINV, >= 0.3 s) of archive takes in VS.json against tom8 (biased toward clean takes)
  sim:  Phase A truth segments through the simulated chain at each severity (speed 1), plus the raw Wayback clip
  python severity_cal.py VS.json CLIPDIR [MINV=5]"""
import json
import os
import sys

ARGS = sys.argv[1:]
VS = os.environ.get("SC_VS", ARGS[0] if ARGS else "")
CLIPS = os.environ.get("SC_CLIPS", ARGS[1] if len(ARGS) > 1 else "")
MINV = int(os.environ.get("SC_MINV", ARGS[2] if len(ARGS) > 2 else 5))
os.environ.update({"SC_VS": VS, "SC_CLIPS": CLIPS, "SC_MINV": str(MINV)})
sys.argv = ["phaseA.py", "120", "1", "1.0"]
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import phaseA as A  # noqa: E402

SEVS = (0.5, 1.0, 1.5, 2.0)


def rho(take, src):
    Fs = A.zband(A.lm(src))
    Ft = A.zband(A.to_source_time(A.lm(take), 1.0, Fs.shape[1]))
    return float(np.corrcoef(Fs.ravel(), Ft.ravel())[0, 1])


def real_job(item):
    stem, runs = item
    p = Path(CLIPS) / f"{stem}.wav"
    if not p.exists():
        return []
    y, _ = sf.read(p, dtype="float32")
    out = []
    for r in runs:
        c0, c1 = r["clip_t"]
        s0, s1 = r["src"]
        if c1 > len(y) or c1 - c0 < 2400:
            continue
        out.append(rho(y[c0:c1], np.asarray(A.G["x"][s0:s1])))
    return out


def sim_job(seg):
    rng = np.random.default_rng(seg["seed"])
    c0, c1 = seg["seg"]
    src = np.asarray(A.G["x"][seg["src"][0]:seg["src"][1]])
    out = {"raw": rho(seg["audio"][c0:c1], src)}
    for s in SEVS:
        A.SEV = s
        z = A.channel(seg["audio"], rng, 1.0)
        out[s] = rho(z[c0:c1], src)
    return out


def main():
    A.init()
    rows = json.loads(Path(VS).read_text(encoding="utf-8"))
    items = [(stem, [r for r in rs if r["votes"] >= MINV]) for stem, n, rs in rows]
    items = [it for it in items if it[1]]
    segs = A.segments()
    A.G.clear()
    with ProcessPoolExecutor(20, initializer=A.init) as ex:
        real = [x for lst in ex.map(real_job, items) for x in lst]
        sim = list(ex.map(sim_job, segs))
    q = lambda v: f"median {np.median(v):.3f}  IQR {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}  n={len(v)}"
    print(f"REAL archive runs ({len(items)} takes):  {q(real)}")
    print(f"sim raw Wayback (no channel):           {q([s['raw'] for s in sim])}")
    for s in SEVS:
        print(f"sim severity {s:3.1f}:                       {q([x[s] for x in sim])}")


if __name__ == "__main__":
    main()
