"""Cut CRS archive cues whose text matches a regex into 8 kHz mono WAVs + cues.json (corpus.db opened read-only).
MAX > 0 keeps an even spread of at most MAX cues (sorted by recording path, so stations and years stay mixed).
  python tools/cut_cues.py "REGEX" SPEAKER OUTDIR [PAD_MS=250] [MAX=0]   OUTDIR relative = under data/ (cues/tom_x)"""
import json
import re
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths  # noqa: E402

PAT = re.compile(sys.argv[1], re.I)
SPK = sys.argv[2]
OUT = paths.data_path(sys.argv[3])
PAD = int(sys.argv[4]) if len(sys.argv) > 4 else 250
MAX = int(sys.argv[5]) if len(sys.argv) > 5 else 0


def cut(row):
    cid, path, s, e, _ = row
    dst = OUT / "clips" / f"c{cid}.wav"
    if dst.exists():
        return cid, True
    a = max(0, int(s) - PAD) / 1000
    d = (int(e) + PAD) / 1000 - a
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{d:.3f}", "-i", path, "-ac", "1", "-ar",
                        "8000", "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, np.float32)
    if r.returncode or len(x) < 800:
        return cid, False
    sf.write(dst, x, 8000, subtype="PCM_16")
    return cid, True


def main():
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{paths.CORPUS_DB.as_posix()}?mode=ro", uri=True)
    rows = [r for r in con.execute("select id, audio_path, start_ms, end_ms, text from cues where speaker = ?", (SPK,))
            if r[1] and r[2] is not None and r[3] is not None and PAT.search(r[4] or "")]
    if MAX and len(rows) > MAX:
        rows = sorted(rows, key=lambda r: (r[1], r[2]))
        rows = [rows[int(i * len(rows) / MAX)] for i in range(MAX)]
    with ThreadPoolExecutor(12) as ex:
        ok = dict(ex.map(cut, rows))
    meta = [{"id": r[0], "audio": r[1], "start_ms": int(r[2]), "end_ms": int(r[3]), "text": r[4], "pad_ms": PAD}
            for r in rows if ok.get(r[0])]
    (OUT / "cues.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(meta)} of {len(rows)} cues cut -> {OUT / 'clips'}")


if __name__ == "__main__":
    main()
