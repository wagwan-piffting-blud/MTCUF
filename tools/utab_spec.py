"""Turn decoded words into a build_crs_utab spec (ATTTomMara psola_utab, scope "any").
Per word: 2.1.5's full chain = head (half-phones before the anchor: the anchor's contiguous predecessors when their
labels fit, else AT&T's own unit there) + anchor + phase_b consensus. AT&T's half-phone segments for the word come from
data/patchwork/renders.jsonl (most common segment-name sequence); the chain must have the same length. The example
text is the shortest cue text in the word's cues.json.
  python tools/utab_spec.py OUT.json WORD [WORD ...]"""
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mtcuf import paths, voicedb  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FLAP = {"t": {"t", "dx"}, "d": {"d", "dx"}, "dx": {"dx", "t", "d"}}


def att_word(word):
    c = collections.Counter()
    for line in (paths.data_path("patchwork") / "renders.jsonl").read_text(encoding="utf-8").splitlines():
        for w, names, uids, *_ in json.loads(line)["words"]:
            if w == word:
                c[(tuple(names), tuple(uids))] += 1
    (names, uids), n = c.most_common(1)[0]
    return list(names), list(uids), n, sum(c.values())


def main():
    out = Path(sys.argv[1])
    _, _, lab, labs = voicedb.units()
    contig = voicedb.contiguous()
    name = lambda u: labs[lab[u]] if lab[u] >= 0 else "?"
    spec = []
    for word in sys.argv[2:]:
        key = re.sub(r"[^a-z0-9]", "_", word.lower())
        sp = json.loads((REPO / "specs" / f"{key}.json").read_text(encoding="utf-8"))
        rep = json.loads((paths.data_path(sp["cues"]) / "phase_b.json").read_text(encoding="utf-8"))
        hp = [p for p in sp["pronunciation"] for _ in (0, 1)]
        a0, a1 = sp["anchor"]
        s = sp["anchor_start"]
        names, att, n, tot = att_word(word)
        if len(names) != len(hp):
            print(f"{word}: SKIP, AT&T has {len(names)} half-phones {names}, 2.1.5 /{' '.join(sp['pronunciation'])}/")
            continue
        head = []
        for i in range(s):
            u = a0 - (s - i)
            run_ok = all(contig[v + 1] for v in range(u, a0))
            head.append(u if run_ok and name(u) in FLAP.get(hp[i], {hp[i]}) else att[i])
        chain = head + list(range(a0, a1 + 1)) + [c["unit"] for c in rep["consensus"]]
        if len(chain) != len(hp):
            print(f"{word}: SKIP, chain {len(chain)} vs {len(hp)} half-phones")
            continue
        cues = json.loads((paths.data_path(sp["cues"]) / "cues.json").read_text(encoding="utf-8"))
        text = min((re.sub(r"\s+", " ", c["text"]).strip() for c in cues), key=len)
        spec.append({"text": text, "words": [{"word": word, "scope": "any", "uids": chain}]})
        src = ["head" if i < s else "anchor" if i <= s + a1 - a0 else "decoded" for i in range(len(hp))]
        print(f"{word}: AT&T segments {' '.join(names)} ({n}/{tot} renders)")
        for i, (nm, u, v, how) in enumerate(zip(names, chain, att, src)):
            flag = "" if name(u) in FLAP.get(nm.rstrip("12"), {nm.rstrip("12")}) else "  <- label differs"
            print(f"    {nm:5s} 2.1.5 {u:7d} [{name(u):3s}] {how:7s}  AT&T {v:7d} [{name(v) if v >= 0 else '-':3s}]"
                  f"{'  same' if u == v else ''}{flag}")
        print(f"    example text: {text}")
    out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"wrote {out}: {len(spec)} words")


if __name__ == "__main__":
    main()
