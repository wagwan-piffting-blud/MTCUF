"""Which tom8 units is a clean 8 kHz clip (e.g. a hand splice of tom8, or a 2.1.5 render) made of? Every tom8 unit is
scored against the whole clip on the GPU (max evidence -> NCC), the ones above MIN_NCC get their best lag from full
maps, and the strongest non-overlapping matches tile the clip in time order. --runs tiles with recording runs
instead (u, u+1, ... contiguous in tom8, each next unit's lag within +-60 samples of where the previous one ends):
2.1.5 / 3.0.5 output matches tom8 at ~0.87 per piece, so single short units tile badly but runs are reliable.
  python tools/clip_units.py CLIP.wav [MIN_NCC=0.9] [--runs] [--json OUT.json]"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import scipy.signal as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import engine as M  # noqa: E402
from mtcuf import voicedb  # noqa: E402


TOL = 60


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out:
        args.remove(out)
    clip = args[0]
    mn = float(args[1]) if len(args) > 1 else 0.9
    x, sr = sf.read(clip, dtype="float64", always_2d=True)
    x = x.mean(1)
    if sr != 8000:
        g = np.gcd(sr, 8000)
        x = ss.resample_poly(x, 8000 // g, sr // g)
    st, du, lab, labs = voicedb.units()
    contig = voicedb.contiguous()
    obs = M.bandpass(x)
    ok = np.flatnonzero((st >= 0) & (du >= 40) & (du <= min(4000, len(x))))
    nl = len(x) - du[ok] + 1
    mx = M.evidence(obs, ok, np.zeros(len(ok), np.int64), nl, 1.0)
    ncc = np.tanh(np.maximum(mx, 0) / np.sqrt(du[ok] / 80.0))
    keep = ok[ncc >= mn]
    maps, off = M.evidence(obs, keep, np.zeros(len(keep), np.int64), len(x) - du[keep] + 1, 1.0, full=True)
    hits = []
    for i, u in enumerate(keep):
        m = maps[off[i]:off[i] + len(x) - du[u] + 1]
        k = int(np.argmax(m))
        hits.append((int(u), k, int(du[u]), float(np.tanh(max(m[k], 0) / np.sqrt(du[u] / 80.0)))))
    ev = lambda h: np.arctanh(min(h[3], 0.999)) * np.sqrt(h[2] / 80)
    if "--runs" in sys.argv:
        # recording runs: u, u+1, ... contiguous in tom8 whose best lags follow each other (+-TOL samples)
        by = {h[0]: h for h in hits}
        runs = []
        for u in sorted(by):
            if u - 1 in by and contig[u] and abs(by[u][1] - (by[u - 1][1] + by[u - 1][2])) <= TOL:
                continue
            r = [by[u]]
            while r[-1][0] + 1 in by and contig[r[-1][0] + 1] and \
                    abs(by[r[-1][0] + 1][1] - (r[-1][1] + r[-1][2])) <= TOL:
                r.append(by[r[-1][0] + 1])
            if len(r) >= 2:
                runs.append(r)
        cand = [(sum(ev(h) for h in r), r) for r in runs]
    else:
        cand = [(ev(h), [h]) for h in hits]
    used = np.zeros(len(x), bool)
    chain = []
    for _, r in sorted(cand, key=lambda c: -c[0]):
        k0, k1 = r[0][1], r[-1][1] + r[-1][2]
        if used[k0:k1].mean() <= 0.15:
            chain += r
            used[k0:k1] = True
    chain.sort(key=lambda h: h[1])
    name = lambda u: labs[lab[u]] if lab[u] >= 0 else "?"
    print(f"{clip}: {len(x) / 8000:.3f} s; {len(hits)} units with NCC >= {mn}; tiles cover {used.mean():.0%}")
    prev = None
    for u, k, L, v in chain:
        join = "" if prev is None else ("  contiguous" if u == prev + 1 and contig[u] else "  BREAK")
        print(f"  {k / 8:7.1f}-{(k + L) / 8:7.1f} ms  uid {u:6d} [{name(u):3s}] {L / 8:5.1f} ms  NCC {v:.4f}{join}")
        prev = u
    if out:
        Path(out).write_text(json.dumps([{"uid": u, "start": k, "len": L, "ncc": v, "label": name(u)}
                                         for u, k, L, v in chain], indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
