"""MTCUF for VT Paul: which units does a Paul recording play, and what x-cmu phoneme string does that spell?
Paul copies units verbatim at pitch/rate 100 (only edge periods are smoothed at non-contiguous joins), so every
unit, and each of its two halves, is cross-correlated with the target on the GPU (torch FFT, NCC with the target's
mean-removed window energy). The strongest non-overlapping matches tile the target; their centre-phone labels
(allophones folded to base phones, the two halves of one phone merged) spell the x-cmu string, which is rendered
through the Rust engine and compared with the target.
  python research/vtpaul/vt_identify.py TARGET.wav [WORD] [MIN_NCC=0.6]
Unit audio: data/vtpaul/pools/<pool>_combined.wav + <pool>_boundaries.tsv (pre-decoded with the engine's decoder);
labels: <data root>/data-paul/M16/mc_idx_tbl/unit-*.idx (cached to data/vtpaul/units.npz)."""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_cmp as RC  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
VT = REPO / "data" / "vtpaul"
M16 = Path(RC.DATA) / "data-paul" / "M16"
NAMES = ("? AA0 AA1 AA2 AE0 AE1 AE2 AH0 AH1 AH2 AO0 AO1 AO2 AW0 AW1 AW2 AY0 AY1 AY2 B CH D DH EH0 EH1 EH2 ER0 ER1 ER2 "
         "EY0 EY1 EY2 F G HH IH0 IH1 IH2 IY0 IY1 IY2 JH K L M N NG OW0 OW1 OW2 OY0 OY1 OY2 P R S SH T TH UH0 UH1 UH2 "
         "UW0 UW1 UW2 V W Y Z ZH").split()
# allophone codes (PROSODY.md, allophone pass FUN_10017100) -> base phone
ALLO = {0x46: "K", 0x47: "P", 0x48: "T", 0x49: "D", 0x4A: "T", 0x4B: "T", 0x4C: "T", 0x4D: "T", 0x4E: "D", 0x4F: "D",
        0x50: "T", 0x51: "AO0", 0x52: "AO1", 0x53: "AO2"}
PRIMARY = np.dtype([("pcm_pos", "<u4"), ("h1", "<u2"), ("h2", "<u2"), ("coded", "<u2"), ("upm", "<u4"), ("pm1", "u1"),
                    ("pm2", "u1"), ("per0", "u1"), ("per_mid", "u1"), ("per_last", "u1")])
BATCH = 2048


def phone(code):
    if 1 <= code < len(NAMES):
        return NAMES[code]
    return ALLO.get(code, f"x{code:02X}")


def load_units():
    """Global unit table in dblist order: label[7], h1, h2, per_mid (samples), pool, local index."""
    cache = VT / "units.npz"
    if cache.exists():
        return dict(np.load(cache))
    pools = M16.joinpath("dblist.idx").read_text().split()[1::2]
    lab, h1, h2, pm, pool, loc = [], [], [], [], [], []
    for pi, f in enumerate(pools):
        raw = (M16 / "mc_idx_tbl" / f).read_bytes()
        p = 1 + raw[0]
        p += 2
        ln = int.from_bytes(raw[p:p + 2], "little")
        p += 2 + ln + 1
        n = int.from_bytes(raw[p:p + 4], "little")
        p += 4 + 2
        prim = np.frombuffer(raw, PRIMARY, n, p)
        p += 19 * n + n
        lab.append(np.frombuffer(raw, np.uint8, 7 * n, p).reshape(n, 7))
        h1.append(prim["h1"].astype(np.int32))
        h2.append(prim["h2"].astype(np.int32))
        pm.append(prim["per_mid"].astype(np.int32) * 2)
        pool.append(np.full(n, pi, np.int8))
        loc.append(np.arange(n, dtype=np.int32))
    out = {"label": np.concatenate(lab), "h1": np.concatenate(h1), "h2": np.concatenate(h2),
           "per_mid": np.concatenate(pm), "pool": np.concatenate(pool), "local": np.concatenate(loc),
           "pools": np.array([f.removeprefix("unit-").removesuffix(".idx") for f in pools])}
    VT.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def pool_audio(name):
    """(int16 memmap of <pool>_combined.wav samples, start[], n[]) indexed by local unit."""
    wav = VT / "pools" / f"{name}_combined.wav"
    raw = open(wav, "rb").read(4096)
    k = raw.index(b"data")
    a = np.memmap(wav, np.int16, "r", offset=k + 8)
    b = np.loadtxt(VT / "pools" / f"{name}_boundaries.tsv", np.int64, skiprows=1, usecols=(0, 1, 2))
    st = np.zeros(b[:, 0].max() + 1, np.int64)
    nn = np.zeros_like(st)
    st[b[:, 0]], nn[b[:, 0]] = b[:, 1], b[:, 2]
    return a, st, nn


def templates(U, audio, maxlen, minlen=160):
    """Yield (gid, part, samples) for every unit's whole, first half and second half (0 / 1 / 2)."""
    for gid in range(len(U["label"])):
        a, st, nn = audio[U["pool"][gid]]
        loc = U["local"][gid]
        n = int(nn[loc])
        if n < minlen:
            continue
        x = a[st[loc]:st[loc] + n]
        h1 = int(U["h1"][gid])
        cut2 = max(0, h1 - int(U["per_mid"][gid]))
        for part, seg in ((0, x), (1, x[:h1]), (2, x[cut2:])):
            if minlen <= len(seg) <= maxlen and (part == 0 or len(seg) < n):
                yield gid, part, seg


def scan(target, U, audio, min_ncc):
    """GPU NCC of every template at every valid lag; returns rows (gid, part, lag, L, ncc) with ncc >= min_ncc."""
    dev = torch.device("cuda")
    T = len(target)
    N = 1 << int(np.ceil(np.log2(T)))
    x = torch.tensor(target, dtype=torch.float64, device=dev)
    c1 = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev), torch.cumsum(x, 0)])
    c2 = torch.cat([torch.zeros(1, dtype=torch.float64, device=dev), torch.cumsum(x * x, 0)])
    X = torch.fft.rfft(torch.nn.functional.pad(x.float(), (0, N - T)))
    lags = torch.arange(N, device=dev)
    hits = []
    buf, meta = [], []

    def flush():
        if not buf:
            return
        B = len(buf)
        tn = np.zeros((B, N), np.float32)
        for i, s in enumerate(buf):
            t = s - s.mean()
            tn[i, :len(s)] = t / (np.linalg.norm(t) + 1e-9)
        tm = torch.from_numpy(tn).to(dev)
        Ls = torch.tensor([len(s) for s in buf], device=dev)
        corr = torch.fft.irfft(X.unsqueeze(0) * torch.conj(torch.fft.rfft(tm)), n=N)
        end = (lags.unsqueeze(0) + Ls.unsqueeze(1)).clamp(max=T)
        valid = lags.unsqueeze(0) + Ls.unsqueeze(1) <= T
        s1 = c1[end] - c1[lags.clamp(max=T)].unsqueeze(0)
        s2 = c2[end] - c2[lags.clamp(max=T)].unsqueeze(0)
        var = (s2 - s1 * s1 / Ls.unsqueeze(1)).clamp(min=1e-6)
        ncc = (corr.double() / var.sqrt()).masked_fill(~valid, -2.0)
        v, k = ncc.max(1)
        keep = (v >= min_ncc).nonzero().flatten().tolist()
        for i in keep:
            g, part = meta[i]
            hits.append((g, part, int(k[i]), len(buf[i]), float(v[i])))
        buf.clear()
        meta.clear()

    for g, part, s in templates(U, audio, T):
        buf.append(np.asarray(s, np.float32))
        meta.append((g, part))
        if len(buf) == BATCH:
            flush()
    flush()
    return hits


def tile(hits, T):
    """Greedy non-overlapping cover by evidence atanh(ncc) * sqrt(L / 160)."""
    ev = lambda h: np.arctanh(min(h[4], 0.999)) * np.sqrt(h[3] / 160)
    used = np.zeros(T, bool)
    chosen = []
    for h in sorted(hits, key=lambda h: -ev(h)):
        a, b = h[2], h[2] + h[3]
        ov = used[a:b].mean()
        if ov <= 0.1:
            chosen.append(h)
            used[a:b] = True
    return sorted(chosen, key=lambda h: h[2])


def anchor_phones(U, chain, min_ncc=0.99, min_len=640):
    """Near-exact long matches as anchors: [(phone, part, label)] in time order."""
    out = []
    for g, part, lag, L, v in chain:
        if v >= min_ncc and L >= min_len:
            out.append((phone(U["label"][g][2]), part, U["label"][g]))
    return out


def gap_fills(left, right):
    """Phone sequences between two anchors, from the left anchor's right context (R1, R2) and the right anchor's
    left context (L2, L1): the recording contexts unit selection matched them on."""
    ctx = lambda codes: [phone(c) for c in codes if c not in (0, 0x5A)]
    r = ctx(left[2][3:5]) if left else []
    l = ctx(right[2][0:2]) if right else []
    seqs = {()}
    for a in range(len(r) + 1):
        for b in range(len(l) + 1):
            s, t = r[:a], l[len(l) - b:]
            seqs.add(tuple(s + t))
            if s and t and s[-1] == t[0]:
                seqs.add(tuple(s + t[1:]))
    return sorted(seqs, key=len)


def candidates(anchors):
    """Every way to fill the gaps between consecutive anchors (halves of one phone merged)."""
    merged = []
    for p, part, lab in anchors:
        if merged and merged[-1][0] == p and merged[-1][1] == 1 and part == 2:
            merged[-1] = (p, 0, merged[-1][2], lab)
        else:
            merged.append((p, part, lab, lab))
    seqs = [[]]
    for i, (p, part, lab_l, lab_r) in enumerate(merged):
        if i == 0:
            seqs = [[p]]
            continue
        prev = merged[i - 1]
        fills = gap_fills((prev[0], 0, prev[3]), (p, 0, lab_l))
        seqs = [s + list(f) + [p] for s in seqs for f in fills]
    return [" ".join(s) for s in seqs]


def main():
    tgt, sr = sf.read(sys.argv[1], dtype="int16")
    word = sys.argv[2] if len(sys.argv) > 2 else "word"
    min_ncc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
    t0 = time.time()
    U = load_units()
    audio = [pool_audio(p) for p in U["pools"]]
    print(f"{len(U['label']):,} units in {len(U['pools'])} pools ({time.time() - t0:.1f} s)")
    t0 = time.time()
    hits = scan(tgt.astype(np.float64), U, audio, min_ncc)
    print(f"GPU scan: {len(hits):,} unit/half matches with NCC >= {min_ncc} in {time.time() - t0:.1f} s")
    chain = tile(hits, len(tgt))
    print("tiling (target ms, unit, part, NCC, label L2 L1 [C] R1 R2, continues-recording flag):")
    phones = []
    for g, part, lag, L, v in chain:
        lab = U["label"][g]
        ctx = " ".join(phone(c) if c != 0x5A else "-" for c in lab[:2]) + f" [{phone(lab[2])}] " + \
            " ".join(phone(c) if c != 0x5A else "-" for c in lab[3:5])
        print(f"  {lag / 16:6.1f}-{(lag + L) / 16:6.1f}  {g:6d} {('whole', 'half1', 'half2')[part]:5s}  NCC {v:.4f}  "
              f"{ctx}  {'contig' if lab[6] & 0x80 else ''}")
        p = phone(lab[2])
        if not phones or phones[-1][0] != p or part != 2 or phones[-1][1] != 1:
            phones.append((p, part))
        else:
            phones[-1] = (p, 0)
    greedy = " ".join(p for p, _ in phones)
    anchors = anchor_phones(U, chain)
    print(f"anchors (NCC >= 0.99, >= 40 ms): {' | '.join(p + ('', '(1st half)', '(2nd half)')[part] for p, part, _ in anchors)}")
    cands = list(dict.fromkeys(candidates(anchors) + [greedy]))
    print(f"analysis by synthesis: {len(cands)} candidate strings rendered and compared with the target")
    scored = []
    for i, ph in enumerate(cands):
        y = RC.render(f'<vtml_phoneme alphabet="x-cmu" ph="{ph}">{word}</vtml_phoneme>', VT / f"cand_{i}.wav")
        shift, ncc, _, _ = RC.compare(tgt, y)
        scored.append((ncc if len(y) == len(tgt) and shift == 0 else ncc - 1.0, ncc, shift, len(y), ph))
    scored.sort(reverse=True)
    for _, ncc, shift, n, ph in scored[:8]:
        print(f"  NCC {ncc:.4f}  shift {shift:+5d}  {n:6d} samples  {ph}")
    best = scored[0]
    exact = best[1] > 0.9999 and best[2] == 0 and best[3] == len(tgt)
    print(f'\nresult: <vtml_phoneme alphabet="x-cmu" ph="{best[4]}">{word}</vtml_phoneme>'
          f"  {'(reproduces the target: same length, zero shift, NCC 1.0000)' if exact else '(best candidate, NOT exact)'}")


if __name__ == "__main__":
    main()
