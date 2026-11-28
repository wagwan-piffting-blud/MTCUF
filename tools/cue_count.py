"""Count CRS cues (corpus.db, read-only) whose text matches a regex, per speaker, with example texts.
  python tools/cue_count.py "REGEX" [SPEAKER]"""
import collections
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

pat = re.compile(sys.argv[1], re.I)
spk = sys.argv[2] if len(sys.argv) > 2 else None
con = sqlite3.connect(f"file:{paths.CORPUS_DB.as_posix()}?mode=ro", uri=True)
rows = [r for r in con.execute("select speaker, text, audio_path from cues where text is not null")
        if pat.search(r[1]) and (spk is None or r[0] == spk)]
by = collections.Counter(r[0] for r in rows)
print(f"{len(rows)} cues: " + ", ".join(f"{s} {n}" for s, n in by.most_common()))
texts = collections.Counter(re.sub(r"\s+", " ", r[1]).strip() for r in rows)
for t, n in texts.most_common(8):
    print(f"  {n:4d}  {t[:140]}")
