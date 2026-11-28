"""Print tom8 unit labels / durations / recording breaks for uid ranges.
  python tools/uid_labels.py A-B [C-D ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import voicedb  # noqa: E402


def main():
    for arg in sys.argv[1:]:
        a, b = (int(v) for v in arg.split("-"))
        print(" ".join(f"{d['uid']}:{d['label']}/{d['ms']}ms{'' if d['uid'] == a or d['joins_prev'] else '|BREAK'}"
                       for d in voicedb.describe(range(a, b + 1))))


if __name__ == "__main__":
    main()
