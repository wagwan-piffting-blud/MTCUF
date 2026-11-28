"""Does a per-position shortlist (wb_dense --cands) help the dense decode on degraded audio? Clean Wayback clips whose
dense decode is known (gold) go through the Phase A broadcast chain (research/phaseA.py channel(), speed 1, the
simulator of research/sim_clips.py) and are decoded again: unassisted, with --cands (hard) and with --cands-soft.

  python tools/wb_sim_eval.py OUT_DIR --gold DIR --cands DIR --fe DIR [--clean DIR] [--sev 1.0,1.5,2.0] [--jobs 6]
                              [--threads 2] [--bonus 1.0[,B2 ...]] [--thr 0.5,1,1.5,2,3] [--n N] [STEM ...]

No STEM: every clip that has a shortlist file (--n N: the first N). --gold: wb_dense output on the clean clips;
--clean: the clean clip folder (default MTCUF_WAYBACK), read only. --bonus: one soft condition per value.

OUT_DIR/sev<S>/audio/<stem>.wav is the degraded clip (seed = crc32 of the stem, the same draw at every severity);
its TextGrid is the clean clip's, so the alignment is as good as on clean audio. OUT_DIR/sev<S>/<condition>/ and
OUT_DIR/clean/<condition>/ hold the decodes (finished clips are kept, as in wb_dense), OUT_DIR/summary.json and
report.txt the scores.

Scores are over the gold positions (gold conf >= 1; their unit is taken as the truth), per confidence threshold t:
  rate   decoded here with conf >= t
  acc    of those, unit == gold unit
  yield  conf >= t and correct, of all gold positions (= rate * acc)
  top1   unit == gold unit at any confidence
  in:    the same rate / acc over the gold positions whose gold unit is on the shortlist
  out:   those whose gold unit is NOT on it: cw = confident and wrong, cr = confident and right, of all of them
         (cw is what a hard restriction risks: there it cannot be right)
  low:   positions the gold itself is unsure of (conf < 1; no truth): share that is confident here, and how many of
         those carry the gold's (unsure) unit
  miss   gold positions not decoded here; fail = words that failed to tile
Then, per condition, the threshold with the highest yield whose accuracy reaches a target (conditions differ in what
a confidence means, so this is the like-for-like comparison)."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SR = 8000
LOG_S = re.compile(r"^(\S+): rho .* (\d+) s$", re.M)
TARGETS = (0.998, 0.995, 0.99)
GRID_T = np.round(np.arange(0.0, 6.0001, 0.05), 2)


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def channel_module():
    # research/phaseA.py takes its settings from sys.argv at import (N_SEG, KS, SEVERITY)
    argv, sys.argv = sys.argv, ["phaseA.py", "120", "1", "1.0"]
    sys.path.insert(0, str(REPO / "research"))
    try:
        import phaseA
    finally:
        sys.argv = argv
    return phaseA


def degrade(item):
    stem, sev, clean, dst = item
    A = channel_module()
    y, sr = sf.read(clean / f"{stem}.wav", dtype="float32")
    if sr != SR:
        raise ValueError(f"{stem}: {sr} Hz")
    if y.ndim > 1:
        y = y.mean(axis=1)
    A.SEV = sev
    z = A.channel(y, np.random.default_rng(zlib.crc32(stem.encode())), 1.0)
    shutil.copyfile(clean / f"{stem}.TextGrid", dst / f"{stem}.TextGrid")
    sf.write(dst / f"{stem}.wav", np.clip(z, -1, 1), SR, subtype="PCM_16")
    return stem


def run_dense(out, wayback, fe, stems, jobs, threads, extra):
    """wb_dense on the stems not yet in out. -> per-clip seconds {stem: s} of every run so far (out/seconds.json)."""
    out.mkdir(parents=True, exist_ok=True)
    tfile = out / "seconds.json"
    secs = json.loads(tfile.read_text()) if tfile.exists() else {}
    if all((out / f"{s}.json").exists() for s in stems):
        return secs
    cmd = [sys.executable, str(REPO / "tools" / "wb_dense.py"), str(out), "--fe", str(fe), "--jobs", str(jobs)]
    cmd += extra + stems
    env = dict(os.environ, MTCUF_WAYBACK=str(wayback), MTCUF_THREADS=str(threads))
    print(f"MTCUF_WAYBACK={wayback} MTCUF_THREADS={threads} " + " ".join(cmd[:len(cmd) - len(stems)])
          + f" <{len(stems)} stems>", flush=True)
    t0 = time.time()
    if jobs > 1:
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
        logs = [p.read_text() for p in out.glob("shard_*.log")]
    else:
        logs = [subprocess.run(cmd, env=env, check=True, capture_output=True, text=True).stdout]
        (out / "shard_0.log").write_text(logs[0])
    for text in logs:
        secs.update({m[1]: int(m[2]) for m in LOG_S.finditer(text)})
    secs["_wall"] = secs.get("_wall", 0) + round(time.time() - t0, 1)
    tfile.write_text(json.dumps(secs))
    return secs


def collect(stems, gold_dir, cands_dir, dec_dir):
    """Per gold position (gold conf >= 1): this decode's conf (-1 = not decoded), unit == gold, group (0 gold unit on
    the shortlist, 1 not on it, 2 no shortlist); per unsure gold position (conf < 1): conf, same unit as gold."""
    g_conf, g_ok, g_grp, l_conf, l_same = [], [], [], [], []
    n = {"clips": 0, "positions": 0, "decoded": 0, "failed_words": 0, "restricted": 0, "listed": 0}
    for stem in stems:
        f = dec_dir / f"{stem}.json"
        if not f.exists():
            continue
        g = json.loads((gold_dir / f"{stem}.json").read_text())
        d = json.loads(f.read_text())
        sl = {int(k): set(v) for k, v in json.loads((cands_dir / f"{stem}.json").read_text())["slots"].items()}
        dec = {(q["p"], q["h"]): q for q in d["positions"]}
        n["clips"] += 1
        n["positions"] += len(g["positions"])
        n["decoded"] += len(dec)
        n["failed_words"] += len(d["failed"])
        n["restricted"] += sum(bool(q.get("restricted")) for q in d["positions"])
        n["listed"] += sum(bool(q.get("listed")) for q in d["positions"])
        for q in g["positions"]:
            lst = sl.get(2 * q["p"] + q["h"])
            r = dec.get((q["p"], q["h"]))
            conf, same = (r["conf"], r["unit"] == q["unit"]) if r else (-1.0, False)
            if q["conf"] < 1.0:
                l_conf.append(conf)
                l_same.append(same)
            else:
                g_conf.append(conf)
                g_ok.append(same)
                g_grp.append(2 if lst is None else 0 if q["unit"] in lst else 1)
    return dict(n, g_conf=np.array(g_conf), g_ok=np.array(g_ok, bool), g_grp=np.array(g_grp),
                l_conf=np.array(l_conf), l_same=np.array(l_same, bool))


def at(c, t):
    """Counts at threshold t."""
    on = c["g_conf"] >= t
    ok = on & c["g_ok"]
    lo = c["l_conf"] >= t
    out = {"t": float(t), "gold": len(on), "conf": int(on.sum()), "right": int(ok.sum()),
           "top1": int(c["g_ok"].sum()), "missing": int((c["g_conf"] < 0).sum()),
           "low": len(lo), "low_conf": int(lo.sum()), "low_same": int((lo & c["l_same"]).sum())}
    for i, k in enumerate(("in", "out", "none")):
        m = c["g_grp"] == i
        out.update({k: int(m.sum()), f"{k}_conf": int((on & m).sum()), f"{k}_right": int((ok & m).sum())})
    return out


def pct(a, b):
    return f"{100 * a / b:5.1f}" if b else "    -"


HEAD = ("condition     thr   rate   acc yield  top1 | in:rate   acc | out:cw    cr | low:conf same | "
        " miss fail | s/clip")


def row(name, c, t, secs, stems):
    n = at(c, t)
    per = [secs[s] for s in stems if s in secs]
    return (f"{name:12s} {t:4.2f}  {pct(n['conf'], n['gold'])} {pct(n['right'], n['conf'])} "
            f"{pct(n['right'], n['gold'])} {pct(n['top1'], n['gold'])} |   {pct(n['in_conf'], n['in'])} "
            f"{pct(n['in_right'], n['in_conf'])} |  {pct(n['out_conf'] - n['out_right'], n['out'])} "
            f"{pct(n['out_right'], n['out'])} |    {pct(n['low_conf'], n['low'])} {pct(n['low_same'], n['low_conf'])} | "
            f"{n['missing']:5d} {c['failed_words']:4d} | {np.mean(per) if per else 0:6.1f}")


def best_threshold(c, target):
    """The threshold on GRID_T with the highest yield whose accuracy over the gold positions is >= target."""
    best = None
    for t in GRID_T:
        on = c["g_conf"] >= t
        right = int((on & c["g_ok"]).sum())
        if on.sum() and right / on.sum() >= target and (best is None or right > best[1]):
            best = (float(t), right)
    return best[0] if best else None


def main():
    out = Path(sys.argv[1]).resolve()
    gold, cands, fe = (Path(arg(k)).resolve() for k in ("--gold", "--cands", "--fe"))
    clean = Path(arg("--clean", os.environ.get("MTCUF_WAYBACK", ""))).resolve()
    sevs = [float(v) for v in arg("--sev", "1.0,1.5,2.0").split(",")]
    thrs = sorted({float(v) for v in arg("--thr", "0.5,1,1.5,2,3").split(",")} | {1.0})
    bonus = [float(v) for v in arg("--bonus", "1.0").split(",")]
    jobs, threads = int(arg("--jobs", "6")), int(arg("--threads", "2"))
    skip = {sys.argv.index(f) + 1 for f in ("--gold", "--cands", "--fe", "--clean", "--sev", "--thr", "--bonus",
                                            "--jobs", "--threads", "--n") if f in sys.argv}
    stems = [a for i, a in enumerate(sys.argv[2:], 2) if not a.startswith("--") and i not in skip]
    if not stems:
        stems = sorted(p.stem for p in cands.glob("*.json"))[:int(arg("--n", "0")) or None]
    stems = [s for s in stems if (gold / f"{s}.json").exists() and (cands / f"{s}.json").exists()
             and (clean / f"{s}.wav").exists() and (clean / f"{s}.TextGrid").exists()]
    conds = [("unassisted", []), ("hard", ["--cands", str(cands)])]
    conds += [(f"soft_b{b:g}", ["--cands", str(cands), "--cands-soft", "--cands-bonus", f"{b:g}"]) for b in bonus]
    lines, summary = [], {}

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    def table(tag, wayback, which):
        res = {}
        for name, extra in which:
            secs = run_dense(out / tag / name, wayback, fe, stems, jobs, threads, extra)
            res[name] = (collect(stems, gold, cands, out / tag / name), secs)
        c0 = next(iter(res.values()))[0]
        n0 = at(c0, 1.0)
        emit(f"\n== {tag}: {c0['clips']} clips, {c0['positions']} gold-decoded positions, {n0['gold']} with gold conf "
             f">= 1 (gold unit on the shortlist: {n0['in']}, not on it: {n0['out']}, no shortlist: {n0['none']}), "
             f"{n0['low']} with gold conf < 1")
        emit(HEAD)
        for name, (c, secs) in res.items():
            emit(row(name, c, 1.0, secs, stems))
        emit("-- other thresholds")
        for name, (c, secs) in res.items():
            for t in thrs:
                if t != 1.0:
                    emit(row(name, c, t, secs, stems))
        for target in TARGETS:
            emit(f"-- highest yield at accuracy >= {100 * target:.1f}")
            for name, (c, secs) in res.items():
                t = best_threshold(c, target)
                emit(row(name, c, t, secs, stems) if t is not None else f"{name:12s} never")
        summary[tag] = {name: {"counts": {k: v for k, v in c.items() if not isinstance(v, np.ndarray)},
                               "thr": [at(c, t) for t in thrs],
                               "best": {str(a): best_threshold(c, a) for a in TARGETS}, "seconds": secs}
                        for name, (c, secs) in res.items()}

    emit(f"{len(stems)} clips; jobs {jobs}, MTCUF_THREADS {threads}; percentages; s/clip = mean of wb_dense's own "
         f"per-clip seconds")
    table("clean", clean, conds[1:])
    for s in sevs:
        dst = out / f"sev{s:g}" / "audio"
        dst.mkdir(parents=True, exist_ok=True)
        todo = [(st, s, clean, dst) for st in stems if not (dst / f"{st}.wav").exists()]
        if todo:
            with ProcessPoolExecutor(jobs) as ex:
                list(ex.map(degrade, todo))
        table(f"sev{s:g}", dst, conds)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
