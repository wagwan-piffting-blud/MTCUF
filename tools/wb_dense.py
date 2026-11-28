"""Dense unit chain for whole clean Wayback clips: every half-phone of every word gets one inventory unit, a start
sample and a confidence, so recording changes (junctions) are visible.

  python tools/wb_dense.py OUT_DIR [--fe DIR] [--jobs N] [--shard I/N] [--extra DIR] [--maxw 8] [--gap 0.04]
                           [--cands DIR [--cands-soft] [--cands-bonus 1.0]] [STEM ...]

No STEM: every clip of the .fe folder that has a .wav and a .TextGrid. Finished clips are skipped, so a run can be
restarted. --jobs N runs N processes side by side (each takes every N-th clip, log in OUT_DIR/shard_<k>.log);
--shard I/N is one of them by hand.

The clip is cut into chunks at every pause (wb_tile's rule: a pau in the .fe, or more than wb_tile.PAUSE_GAP of
silence between two TextGrid words) and after --maxw words; each chunk is anchored on its own MFA times. A chunk
that still fails is halved and retried, a single word once more with a doubled window. Station speed (rho) is
found over the whole grid on the first words of two chunks; when they agree every chunk uses that value alone,
otherwise the three nearest grid values.

Candidates per position: the label pool pruned by unit evidence (wb_tile.prune) plus the members of the best
contiguous inventory runs (wb_tile.prune_runs), so a unit that scores weakly alone survives inside its run.
--extra DIR adds <stem>.json {"cands": [[uid, ...] per half-phone position of the whole clip]} from another source.

--cands DIR: a shortlist per position from <stem>.json {"slots": {"<2*p + h>": [uid, ...]}} (p, h as in the output).
A listed position's pool IS its shortlist (the units of it that are in the label pool) from pass 1 on, so polarity,
speed, runs and confidence are all found among the listed units only: a confidence is then a margin over the other
listed units, not over the inventory. A position with no slot, or none of whose units is in the label pool, keeps the
whole label pool; so does every position of a clip that has no file. Positions get "restricted": true / false.
--cands-soft: the shortlist is a prior instead. Candidates are found as without --cands, the listed units are added,
and each listed unit's evidence is raised by --cands-bonus (default 1.0 = one contiguous join, wb_tile.BETA) at every
start. Path score and confidence include the bonus: a listed pick is up to the bonus more confident against an
unlisted rival, unchanged against a listed one. Positions get "listed": the pick is on its shortlist.
With --cands the clip also gets "cands": {mode: hard / soft, file: its shortlist file existed, bonus}; without
--cands nothing changes and none of these keys is written.

--fe DIR: read <stem>.fe from DIR instead of the clip's folder (same format). Environment as wb_tile: MTCUF_DATA
(inventory), MTCUF_WAYBACK (clip folder); MTCUF_THREADS = decoder threads per process (default 4; more is slower).

Output OUT_DIR/<stem>.json: rho, sign, n_phones (all .fe phones), positions [{p: phone index in the .fe, h: 0 / 1,
w: .fe word index, label, unit, start, conf, contig, chunk}], failed [word indices]."""
import difflib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wb_tile as W  # noqa: E402
from wb_tile import DU, LAB, LABS, M  # noqa: E402

# sign: the clip's polarity once the probe chunks agree on it (None = test both in every chunk)
# cands: the clip's shortlists {slot: [uid, ...]} (None = no --cands, or no file for this clip)
ARGS = {"maxw": 8, "gap": W.PAUSE_GAP, "sign": None, "cands": None, "soft": False, "bonus": 1.0}


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def fe_words(path):
    """[(word, phones, pause before, index of its first phone in the .fe)]; number words ("<wun () ...") included."""
    t = path.read_text(encoding="utf-8", errors="replace")
    out, last, p0 = [], 0, 0
    for m in W.FE_WORD.finditer(t):
        ph = W.FE_PHONE.findall(m[2])
        out.append(("".join(W.WORD.findall(m[1].lower())), ph, "pau(" in t[last:m.start()], p0))
        p0 += len(ph)
        last = m.end()
    return out, p0


def word_positions(ph, t0, t1, phones):
    """Label sets and expected start samples of a word's half-phones (as wb_tile.positions)."""
    tp = [(a, b) for _, a, b in phones if a >= t0 - 1e-6 and b <= t1 + 1e-6]
    if len(tp) != len(ph):
        med = np.array([np.median(DU[np.isin(LAB, [LABS.index(p)])]) if p in LABS else 400 for p in ph])
        edges = t0 + (t1 - t0) * np.r_[0, np.cumsum(med)] / med.sum()
        tp = list(zip(edges[:-1], edges[1:]))
    labels, starts = [], []
    for p, (a, b) in zip(ph, tp):
        for h0 in (a, (a + b) / 2):
            labels.append(W.FLAP.get(p, [p]) if p in LABS else W.ALIAS.get(p, [p]))
            starts.append(int(round(h0 * W.SR)))
    return labels, starts


def chunks(fw, words):
    """Runs of .fe words matched to consecutive TextGrid words with no pause inside, at most maxw words each."""
    sm = difflib.SequenceMatcher(None, [w for w, _, _, _ in fw], ["".join(W.WORD.findall(w)) for w, _, _ in words],
                                 autojunk=False)
    out, cur = [], []
    for tag, i1, i2, j1, _ in sm.get_opcodes():
        if tag != "equal":
            continue
        for i, j in zip(range(i1, i2), range(j1, j1 + i2 - i1)):
            brk = (not cur or cur[-1][0] != i - 1 or cur[-1][1] != j - 1 or fw[i][2]
                   or words[j][1] - words[j - 1][2] > ARGS["gap"] or len(cur) >= ARGS["maxw"])
            if brk and cur:
                out.append(cur)
                cur = []
            cur.append((i, j))
    if cur:
        out.append(cur)
    return out


def shortlist(pool, units):
    """The pool's units that are on the slot's list; None (no shortlist here) when there is no list or none is."""
    if units is None:
        return None
    s = pool[np.isin(pool, units)]
    return s if len(s) else None


def decode_chunk(obs, fw, words, phones, pairs, extra, wk=None):
    """-> (result dict from wb_tile.decode_obs or None, [(phone index, half)] per position)."""
    labels, starts, wix, key = [], [], [], []
    for i, j in pairs:
        _, ph, _, p0 = fw[i]
        ls, st = word_positions(ph, words[j][1], words[j][2], phones)
        labels += ls
        starts += st
        wix += [i] * len(ls)
        key += [(p0 + k // 2, k % 2) for k in range(len(ls))]
    if not labels:
        return None, key
    starts = np.array(starts, np.int64)
    if ARGS["cands"] is None:
        lists = None
        sgn, sums, pools = W.evidence_sums(obs, labels, starts, wk, sign=ARGS["sign"])
    else:
        pools = [W.pool(ls) for ls in labels]
        lists = [shortlist(pools[k], ARGS["cands"].get(2 * p + h)) for k, (p, h) in enumerate(key)]
        if not ARGS["soft"]:
            pools = [p if s is None else s for p, s in zip(pools, lists)]
        sgn, sums, pools = W.evidence_sums(obs, labels, starts, wk, sign=ARGS["sign"], pools=pools)
    if any(len(p) == 0 for p in pools):
        return None, key
    cands = W.run_cands(pools)
    kept = W.prune_runs(pools, sums, cands, W.run_sums(obs, starts, cands, sgn, wk or W.WK))
    if extra is not None:
        for k, (p, h) in enumerate(key):
            member = set(pools[k].tolist())
            more = [u for u in extra[2 * p + h] if u in member] if 2 * p + h < len(extra) else []
            kept[k] = sorted(set(kept[k]) | set(more))
    if lists is None:
        return W.decode_obs(obs, labels, starts, wix, wk=wk, kept=kept, sgn=sgn), key
    if not ARGS["soft"]:
        r = W.decode_obs(obs, labels, starts, wix, wk=wk, kept=kept, sgn=sgn)
        for q, s in zip(r["positions"] if r else [], lists):
            q["restricted"] = s is not None
        return r, key
    fav = [None if s is None else set(s.tolist()) for s in lists]
    kept = [us if f is None else sorted(set(us) | f) for us, f in zip(kept, fav)]
    r = W.decode_obs(obs, labels, starts, wix, wk=wk, kept=kept, sgn=sgn, prior=(fav, ARGS["bonus"]))
    for q, f in zip(r["positions"] if r else [], fav):
        q["listed"] = f is not None and q["unit"] in f
    return r, key


def solve(obs, fw, words, phones, pairs, extra, failed):
    """Decode a chunk; on failure halve it, and give a single word one more try with a doubled window."""
    r, key = decode_chunk(obs, fw, words, phones, pairs, extra)
    if r is not None:
        return [(r, key)]
    if len(pairs) == 1:
        r, key = decode_chunk(obs, fw, words, phones, pairs, extra, wk=2 * W.WK)
        if r is None:
            failed.append(pairs[0][0])
            return []
        return [(r, key)]
    mid = len(pairs) // 2
    return solve(obs, fw, words, phones, pairs[:mid], extra, failed) + solve(obs, fw, words, phones, pairs[mid:], extra, failed)


def clip(stem, fe_dir, extra_dir, cands_dir=None):
    ARGS["cands"] = None
    if cands_dir and (cands_dir / f"{stem}.json").exists():
        ARGS["cands"] = {int(k): v for k, v in json.loads((cands_dir / f"{stem}.json").read_text())["slots"].items()}
    x, sr = sf.read(W.WAYBACK / f"{stem}.wav", dtype="float32")
    if sr != W.SR:
        raise ValueError(f"{stem}: {sr} Hz")
    if x.ndim > 1:
        x = x.mean(axis=1)
    obs = M.bandpass(x)
    fw, n_phones = fe_words(fe_dir / f"{stem}.fe")
    words, phones = W.tg_tiers(stem)
    extra = None
    if extra_dir and (extra_dir / f"{stem}.json").exists():
        extra = json.loads((extra_dir / f"{stem}.json").read_text())["cands"]
    todo = chunks(fw, words)
    full = list(W.GRID)
    failed, done, rhos = [], [], []
    # speed: the whole grid on the first words of two chunks; if they agree every chunk uses that value alone
    probe = [c[:4] for c in todo if len(c) >= 3][:2] or [c[:4] for c in todo[:2]]
    ARGS["sign"] = None
    signs = set()
    # --rho-file: the clip's speed is known from outside; the probe then only settles the polarity
    fixed = ARGS.get("rho", {}).get(stem)
    if fixed is not None:
        W.GRID = sorted(sorted(full, key=lambda g: abs(g - fixed))[:2])
    for c in probe:
        for r, _ in solve(obs, fw, words, phones, c, extra, []):
            rhos.append(r["rho"])
            signs.add(r["sign"])
    ARGS["sign"] = signs.pop() if len(signs) == 1 else None
    rho = float(np.median(rhos)) if rhos else 1.0
    if fixed is not None:
        rho = float(fixed)
    near = sorted(full, key=lambda g: abs(g - rho))
    W.GRID = sorted(near[:2] if fixed is not None else (near[:1] if len(set(rhos)) == 1 and rhos else near[:3]))
    try:
        for c in todo:
            done += solve(obs, fw, words, phones, c, extra, failed)
    finally:
        W.GRID = full
    pos, sign = [], []
    for ci, (r, key) in enumerate(done):
        sign.append(r["sign"])
        for (p, h), q in zip(key, r["positions"]):
            pos.append({"p": p, "h": h, "w": q["word"], "label": q["label"], "unit": q["unit"], "start": q["start"],
                        "conf": q["conf"], "contig": q["contig"], "chunk": ci, "rho": r["rho"]})
            pos[-1].update({f: q[f] for f in ("restricted", "listed") if f in q})
    for a, b in zip(pos, pos[1:]):
        if b["chunk"] != a["chunk"] and b["unit"] == a["unit"] + 1 and W.CONTIG[b["unit"]]:
            b["contig"] = True
    out = {"stem": stem, "rho": rho, "sign": float(np.median(sign)) if sign else 0.0, "n_phones": n_phones,
           "n_fe_words": len(fw), "n_chunks": len(done), "positions": pos, "failed": sorted(set(failed))}
    if cands_dir:
        out["cands"] = {"mode": "soft" if ARGS["soft"] else "hard", "file": ARGS["cands"] is not None}
        if ARGS["soft"]:
            out["cands"]["bonus"] = ARGS["bonus"]
    return out


def main():
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fe_dir = Path(arg("--fe", str(W.WAYBACK)))
    extra_dir = Path(arg("--extra")) if arg("--extra") else None
    ARGS["maxw"] = int(arg("--maxw", ARGS["maxw"]))
    ARGS["gap"] = float(arg("--gap", ARGS["gap"]))
    cands_dir = Path(arg("--cands")) if arg("--cands") else None
    ARGS["soft"] = "--cands-soft" in sys.argv
    ARGS["bonus"] = float(arg("--cands-bonus", ARGS["bonus"]))
    ARGS["rho"] = json.loads(Path(arg("--rho-file")).read_text()) if arg("--rho-file") else {}
    if ARGS["soft"] and not cands_dir:
        sys.exit("--cands-soft needs --cands DIR")
    jobs = int(arg("--jobs", "1"))
    if jobs > 1 and "--shard" not in sys.argv:
        # one process per shard; the decoder gains nothing from many threads, the clips are independent
        i = sys.argv.index("--jobs")
        rest = sys.argv[1:i] + sys.argv[i + 2:]
        env = dict(os.environ, MTCUF_THREADS=os.environ.get("MTCUF_THREADS", str(max(1, min(4, 24 // jobs)))))
        procs = [subprocess.Popen([sys.executable, sys.argv[0]] + rest + ["--shard", f"{k}/{jobs}"], env=env,
                                  stdout=open(out_dir / f"shard_{k}.log", "w"), stderr=subprocess.STDOUT)
                 for k in range(jobs)]
        rc = max(p.wait() for p in procs)
        print(f"{len(list(out_dir.glob('*.json')))} clips in {out_dir} (logs: shard_<k>.log)")
        sys.exit(rc)
    si, sn = (int(v) for v in arg("--shard", "0/1").split("/"))
    skip = {sys.argv.index(f) + 1 for f in ("--fe", "--shard", "--extra", "--maxw", "--gap", "--jobs", "--cands",
                                            "--cands-bonus", "--rho-file") if f in sys.argv}
    stems = [a for i, a in enumerate(sys.argv[2:], 2) if not a.startswith("--") and i not in skip]
    if not stems:
        stems = [p.stem for p in fe_dir.glob("*.fe")
                 if (W.WAYBACK / f"{p.stem}.wav").exists() and (W.WAYBACK / f"{p.stem}.TextGrid").exists()]
    stems = [s for k, s in enumerate(sorted(stems)) if k % sn == si]
    M.lib()
    # the decoder's parallel regions are tiny: on all 24 threads a chunk takes 4-5 s, on 1 thread 0.2-0.3 s
    M.set_threads(int(os.environ.get("MTCUF_THREADS", "4")))
    for stem in stems:
        dst = out_dir / f"{stem}.json"
        if dst.exists():
            continue
        t0 = time.time()
        try:
            r = clip(stem, fe_dir, extra_dir, cands_dir)
        except (ValueError, OSError) as e:
            print(f"skip {stem}: {e}", flush=True)
            continue
        if cands_dir and ARGS["cands"] is None:
            print(f"{stem}: no shortlist file in {cands_dir}, decoded without", flush=True)
        dst.write_text(json.dumps(r), encoding="utf-8")
        ps = r["positions"]
        runs = 1 + sum(not p["contig"] for p in ps[1:]) if ps else 0
        print(f"{stem}: rho {r['rho']:.2f}  {len(ps)} of {2 * r['n_phones']} half-phones in {r['n_chunks']} chunks, "
              f"{runs} runs, median conf {np.median([p['conf'] for p in ps]) if ps else 0:.2f}, "
              f"{len(r['failed'])} words failed, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
