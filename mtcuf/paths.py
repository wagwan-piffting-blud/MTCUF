"""Locations used by mtcuf. Nothing user-specific is hardcoded: the repo root is the parent of this package, and
everything outside the repo comes from an environment variable with a default.

  MTCUF_DATA        generated data + run outputs (tom8.f32, units.bin, cues/, phaseA/)   default <repo>/data
  MTCUF_SPEECHIFY   Speechify repo (en-US/tom/tom8.vdb, tom.vin)                         default ~/Documents/Speechify
  MTCUF_SPFY_DUMP   spfy_dump_voice.exe (unit labels; prepare only)                      default <SPEECHIFY>/../spfy_build32/src/cli/spfy_dump_voice.exe if present, else C:/tmp/spfy_build32/...
  MTCUF_CRS         CRS corpus root (corpus.db read-only, wayback_by_speaker)            default D:/__crs (Windows), /mnt/d/__crs (Linux)
  MTCUF_WBMATCH     landmark matcher dir (wb_match.py, wb_match/tom_vs_tom8.json; research only)  default C:/tmp/spfy2"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HOME = Path.home()


def _env(name, default):
    v = os.environ.get(name)
    return Path(v) if v else Path(default)


DATA = _env("MTCUF_DATA", REPO / "data")
SPEECHIFY = _env("MTCUF_SPEECHIFY", HOME / "Documents" / "Speechify")
VOICE_TOM = SPEECHIFY / "en-US" / "tom"
_dump_default = SPEECHIFY.parent / "spfy_build32" / "src" / "cli" / "spfy_dump_voice.exe"
SPFY_DUMP = _env("MTCUF_SPFY_DUMP", _dump_default if _dump_default.exists() else
                 r"C:\tmp\spfy_build32\src\cli\spfy_dump_voice.exe")
CRS = _env("MTCUF_CRS", r"D:\__crs" if os.name == "nt" else "/mnt/d/__crs")
CORPUS_DB = CRS / "corpus.db"
WAYBACK_TOM = CRS / "wayback_by_speaker" / "tom"
WBMATCH = _env("MTCUF_WBMATCH", r"C:\tmp\spfy2")
WBMATCH_TOM = WBMATCH / "wb_match" / "tom_vs_tom8.json"

TOM8 = DATA / "tom8.f32"
UNITS = DATA / "units.bin"
# env MTCUF_DLL: load another build (a test build beside the installed one)
DLL = Path(os.environ.get("MTCUF_DLL") or Path(__file__).resolve().parent / ("mtcuf.dll" if os.name == "nt" else "libmtcuf.so"))


def data_path(p):
    """Absolute paths pass through; relative ones resolve against DATA (spec files use these)."""
    p = Path(p)
    return p if p.is_absolute() else DATA / p
