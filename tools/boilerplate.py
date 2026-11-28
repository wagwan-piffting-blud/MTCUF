"""Boilerplate inventory for a CRS speaker: word n-grams (N_MIN..N_MAX words, no digits) heard in many cues across many
states, so local place names drop out. Mid-sentence capitalized words other than WHITELIST also drop the n-gram
(proper nouns = pronunciation work, not unit work). Kept n-grams are maximal: one is dropped when a longer one
containing it has >= KEEP of its cue count. Per phrase: cues, states, and how often it occurs in clean Wayback text
(all offices / 1.0-speed offices, where 2.1.5's units decode reliably).
  python tools/boilerplate.py [SPEAKER=Tom] [MIN_CUES=40] [MIN_STATES=6] [TOP=80]   -> data/boilerplate_<speaker>.json"""
import collections
import json
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

SPK = sys.argv[1] if len(sys.argv) > 1 else "Tom"
MIN_CUES = int(sys.argv[2]) if len(sys.argv) > 2 else 40
MIN_STATES = int(sys.argv[3]) if len(sys.argv) > 3 else 6
TOP = int(sys.argv[4]) if len(sys.argv) > 4 else 80
N_MIN, N_MAX, KEEP = 3, 9, 0.8
RHO1 = ("car", "mrx", "pbz", "rah", "lwx", "sgx")
WHITELIST = {"national", "weather", "service", "noaa", "doppler", "i", "eastern", "central", "mountain", "pacific",
             "standard", "daylight", "time", "fahrenheit", "celsius", "monday", "tuesday", "wednesday", "thursday",
             "friday", "saturday", "sunday", "january", "february", "march", "april", "may", "june", "july", "august",
             "september", "october", "november", "december", "noaa's", "nws", "am", "pm", "a.m", "p.m", "radio",
             "all", "hazards", "emergency", "alert", "system"}
TOK = re.compile(r"[A-Za-z][A-Za-z']*|\d\S*|[.!?;:,]")


def ngrams(text):
    """-> set of n-gram strings in one cue; n-grams never cross punctuation, digits or proper nouns."""
    out, seg = set(), []
    first = True
    for t in TOK.findall(text):
        bad = t[0].isdigit() or t in ".!?;:," or (t[0].isupper() and not first and t.lower() not in WHITELIST)
        if t in ".!?":
            first = True
        elif t[0].isalpha():
            first = False
        if bad:
            seg = []
            continue
        seg.append(t.lower())
        for n in range(N_MIN, min(N_MAX, len(seg)) + 1):
            out.add(" ".join(seg[-n:]))
    return out


def main():
    con = sqlite3.connect(f"file:{paths.CORPUS_DB.as_posix()}?mode=ro", uri=True)
    cnt, states = collections.Counter(), collections.defaultdict(set)
    n_cues = 0
    for text, st in con.execute("select text, state from cues where speaker = ?", (SPK,)):
        if not text:
            continue
        n_cues += 1
        for g in ngrams(text):
            cnt[g] += 1
            states[g].add(st)
    cand = {g: c for g, c in cnt.items() if c >= MIN_CUES and len(states[g]) >= MIN_STATES}
    by_len = sorted(cand, key=lambda g: -len(g.split()))
    kept = []
    for g in sorted(cand, key=lambda g: (-cand[g], -len(g))):
        if any(f" {g} " in f" {k} " and cand[k] >= KEEP * cand[g] for k in by_len if len(k) > len(g)):
            continue
        kept.append(g)
    wb_all, wb_r1 = collections.Counter(), collections.Counter()
    wb = {p.stem: " " + " ".join(re.findall(r"[a-z']+", p.read_text(encoding="utf-8", errors="replace").lower())) + " "
          for p in (paths.CRS / "wayback_by_speaker" / SPK.lower()).glob("*.lab")}
    rows = []
    for g in kept[:TOP]:
        for stem, t in wb.items():
            if f" {g} " in t:
                wb_all[g] += 1
                wb_r1[g] += stem.startswith(RHO1)
        rows.append({"phrase": g, "cues": cand[g], "states": len(states[g]), "wayback": wb_all[g],
                     "wayback_rho1": wb_r1[g]})
    print(f"{SPK}: {n_cues} cues, {len(cand)} n-grams pass, {len(kept)} maximal; top {len(rows)}:")
    print(f"  {'cues':>5s} {'st':>3s} {'wb':>4s} {'wb1':>4s}  phrase")
    for r in rows:
        print(f"  {r['cues']:5d} {r['states']:3d} {r['wayback']:4d} {r['wayback_rho1']:4d}  {r['phrase']}")
    out = paths.data_path(f"boilerplate_{SPK.lower()}.json")
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
