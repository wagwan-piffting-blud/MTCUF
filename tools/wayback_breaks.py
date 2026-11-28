"""How many tom8 recording breaks does 2.1.5 put inside each word? Wayback Tom clips (TextGrid word tier) against the
landmark runs (wb_match tom_vs_tom8.json, 8 kHz). 2.1.5 plays tom8 verbatim, so a stretch cut from one recording
keeps a constant offset src - clip: runs with votes >= MIN_VOTES are merged into segments by offset (+-OFF_TOL) and
time gap (<= GAP). Per word occurrence covered >= MIN_COV by segments: breaks = segments overlapping it by >= 20 ms,
minus 1.
  python tools/wayback_breaks.py [OUT=patchwork]        -> data/<OUT>/wayback_words.json"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

VS =paths.WBMATCH / "wb_match" / "tom_vs_tom8.json"
TG = paths.WAYBACK_TOM
MIN_VOTES, OFF_TOL, GAP, MIN_COV, MIN_OVL = 6, 16, 800, 0.7, 160
SR = 8000


def words(tg):
    """[(word, t0, t1)] from the 'words' tier (seconds)."""
    out, tier, rec = [], None, {}
    for line in tg.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("name ="):
            tier = line.split("=", 1)[1].strip().strip('"')
        elif tier == "words" and line.startswith(("xmin", "xmax", "text")):
            k, v = (s.strip() for s in line.split("=", 1))
            rec[k] = v.strip('"')
            if k == "text":
                if rec.get("text") and "xmin" in rec:
                    out.append((rec["text"].lower(), float(rec["xmin"]), float(rec["xmax"])))
                rec = {}
    return out


def segments(runs):
    """Merge runs into constant-offset segments: [(clip0, clip1, offset)] in samples."""
    segs = []
    for r in sorted((r for r in runs if r["votes"] >= MIN_VOTES), key=lambda r: r["clip_t"][0]):
        c0, c1 = r["clip_t"]
        off = r["src"][0] - c0
        for s in segs[::-1][:4]:
            if abs(s[2] - off) <= OFF_TOL and c0 - s[1] <= GAP:
                s[1] = max(s[1], c1)
                break
        else:
            segs.append([c0, c1, off])
    return segs


def word_breaks(wlist, segs):
    """[(word, t0_s, t1_s)] x landmark segments -> [(word, t0, t1, coverage, breaks)] for words covered >= MIN_COV."""
    out = []
    for w, t0, t1 in wlist:
        w = "".join(re.findall(r"[a-z0-9']+", (w or "").lower()))
        if not w or t0 is None or t1 is None:
            continue
        a, b = int(t0 * SR), int(t1 * SR)
        if b - a < 400:
            continue
        ov = [min(b, s[1]) - max(a, s[0]) for s in segs]
        cov = np.zeros(b - a, bool)
        for s, o in zip(segs, ov):
            if o > 0:
                cov[max(a, s[0]) - a:min(b, s[1]) - a] = True
        c = float(cov.mean())
        if c >= MIN_COV:
            out.append((w, t0, t1, c, max(0, sum(o >= MIN_OVL for o in ov) - 1)))
    return out


def main():
    OUT = paths.data_path(sys.argv[1] if len(sys.argv) > 1 else "patchwork")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.loads(VS.read_text(encoding="utf-8"))
    per = collections.defaultdict(list)
    used = 0
    for stem, _, runs in rows:
        tg = TG / f"{stem}.TextGrid"
        if not tg.exists():
            continue
        used += 1
        for w, t0, t1, c, br in word_breaks(words(tg), segments(runs)):
            per[w].append({"stem": stem, "t": [t0, t1], "cov": c, "breaks": br})
    out = {w: {"n": len(v), "breaks": float(np.mean([x["breaks"] for x in v])),
               "cov": float(np.mean([x["cov"] for x in v])), "occ": v} for w, v in per.items()}
    (OUT / "wayback_words.json").write_text(json.dumps(out), encoding="utf-8")
    top = sorted(out.items(), key=lambda kv: -kv[1]["n"])[:15]
    print(f"{used} clips with TextGrids; {len(out):,} words with covered occurrences")
    for w, s in top:
        print(f"  {w:>14s} n {s['n']:4d}  breaks {s['breaks']:.2f}  cov {s['cov']:.2f}")


if __name__ == "__main__":
    main()
