"""Word timestamps of a clip (faster-whisper on the GPU), optionally only around a regex match.
  python tools/asr_words.py CLIP.wav [REGEX] [MODEL=medium.en]"""
import re
import sys

from faster_whisper import WhisperModel


def main():
    clip = sys.argv[1]
    pat = re.compile(sys.argv[2], re.I) if len(sys.argv) > 2 else None
    model = WhisperModel(sys.argv[3] if len(sys.argv) > 3 else "medium.en", device="cuda", compute_type="float16")
    segs, _ = model.transcribe(clip, word_timestamps=True, beam_size=5)
    words = [w for s in segs for w in s.words]
    for i, w in enumerate(words):
        if pat is None or pat.search(w.word) or any(pat.search(x.word) for x in words[max(0, i - 2):i + 3]):
            print(f"  {w.start:7.2f}-{w.end:6.2f}  {w.word.strip()}")


if __name__ == "__main__":
    main()
