"""Overall per-word check, Tom: does AT&T play the tom8 recording 2.1.5 played, for every word of every text?
Same texts on both sides: data/<OUT>/calib/words.json (AT&T renders of the Wayback texts: played tom8 uids per word)
and the Wayback clips' landmark runs (2.1.5: constant-offset segments at the TextGrid word times -> tom8 uids).
Per occurrence, agreement = share of the 2.1.5-detected uids that AT&T also plays in that word (occurrences paired by
word and order of appearance in the text; only words where landmarks detected >= MIN_UIDS uids).
  python tools/word_agree.py [OUT=patchwork] [WORD ...]     -> data/<OUT>/word_agree.json; extra WORDs are reported"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mtcuf import paths, voicedb  # noqa: E402
import wayback_breaks as WB  # noqa: E402

MIN_UIDS = 2
NORM = lambda w: "".join(re.findall(r"[a-z0-9']+", (w or "").lower()))


def uids_215(segs, t0, t1, ut):
    a, b = int(t0 * WB.SR), int(t1 * WB.SR)
    out = set()
    for c0, c1, off in segs:
        lo, hi = max(a, c0), min(b, c1)
        if hi - lo >= WB.MIN_OVL:
            out |= {voicedb.uid_at(ut, x + off) for x in range(lo, hi, 20)} - {-1}
    return out


def main():
    base = paths.data_path(sys.argv[1] if len(sys.argv) > 1 else "patchwork")
    extra = [NORM(w) for w in sys.argv[2:]]
    rend = json.loads((base / "calib" / "words.json").read_text(encoding="utf-8"))
    vs = {s: runs for s, _, runs in json.loads(WB.VS.read_text(encoding="utf-8"))}
    ut = voicedb.unit_table()
    per = collections.defaultdict(list)
    for stem, r in rend.items():
        tg = WB.TG / f"{stem}.TextGrid"
        if stem not in vs or not tg.exists():
            continue
        segs = WB.segments(vs[stem])
        att = collections.defaultdict(list)
        for w, names, uids, *_ in r["words"]:
            att[NORM(w)].append(set(u for u in uids if u >= 0))
        seen = collections.Counter()
        for w, t0, t1 in WB.words(tg):
            w = NORM(w)
            k = seen[w]
            seen[w] += 1
            if not w or k >= len(att.get(w, [])):
                continue
            ref = uids_215(segs, t0, t1, ut)
            if len(ref) < MIN_UIDS:
                continue
            per[w].append(len(ref & att[w][k]) / len(ref))
    rows = []
    for w, v in per.items():
        v = np.array(v)
        rows.append({"word": w, "n": len(v), "agree": float(v.mean()), "same": float(np.mean(v >= 0.8)),
                     "diff": float(np.mean(v <= 0.2))})
    (base / "word_agree.json").write_text(json.dumps(sorted(rows, key=lambda r: -r["n"]), indent=1), encoding="utf-8")
    allv = np.concatenate([np.array(per[w]) for w in per])
    print(f"{len(rows)} words, {len(allv):,} occurrences with >= {MIN_UIDS} landmark-detected 2.1.5 uids; "
          f"overall agreement {allv.mean():.1%}; occurrences same (>= 80%) {np.mean(allv >= 0.8):.1%}, "
          f"different (<= 20%) {np.mean(allv <= 0.2):.1%}")
    common = [r for r in rows if r["n"] >= 30]
    print(f"\nwords with >= 30 occurrences: {len(common)}")
    for title, key, rev in (("MOST OFTEN THE SAME RECORDING", "agree", True), ("MOST OFTEN DIFFERENT", "agree", False)):
        print(f"\n{title}")
        for r in sorted(common, key=lambda r: r[key], reverse=rev)[:20]:
            print(f"  {r['word']:>14s}  n {r['n']:5d}  agreement {r['agree']:5.1%}  same {r['same']:5.1%}  "
                  f"different {r['diff']:5.1%}")
    if extra:
        print("\nrequested words")
        idx = {r["word"]: r for r in rows}
        for w in extra:
            r = idx.get(w)
            print(f"  {w:>14s}  " + (f"n {r['n']:5d}  agreement {r['agree']:5.1%}  same {r['same']:5.1%}  "
                                     f"different {r['diff']:5.1%}" if r else "not in the Wayback texts"))


if __name__ == "__main__":
    main()
