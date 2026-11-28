"""Speechify 2.1.5 Tom voice database readers (vendored from Speechify spfy/tools/gen_pitchmarks_real.py and
spfy2/provenance.py) and the tom8 unit table.

tom8.vdb / tom.vin are RIFF containers XOR-0xCE; tom8.vdb holds 8 kHz G.711 u-law audio with an indx chunk of
recordings; tom.vin's unit chunk gives each unit's recording (feat 'filename' id), start (8-sample ticks) and length."""
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from . import paths

SR = 8000
LAYOUTS = {100004: (23, 0x10), 100005: (24, 0x10), 100006: (29, 0x10),
           100007: (25, 0x11), 100008: (30, 0x11)}


def _riff_walk(buf, start, end):
    pos = start
    while pos + 8 <= end:
        fcc = buf[pos:pos + 4]
        size = struct.unpack_from("<I", buf, pos + 4)[0]
        if pos + 8 + size > end:
            return
        yield fcc, pos + 8, size
        pos += 8 + size + (size & 1)


def load_vin_plain(path):
    raw = Path(path).read_bytes()
    if raw[:4] == b"RIFF":
        return raw
    plain = (np.frombuffer(raw, np.uint8) ^ np.uint8(0xCE)).tobytes()
    if plain[:4] == b"RIFF":
        return plain
    raise ValueError(f"{path}: not RIFF and not XOR-0xCE RIFF")


def vin_chunks(buf):
    return {fcc.decode("latin-1"): (off, size) for fcc, off, size in _riff_walk(buf, 12, len(buf))}


def parse_unit_table(buf, off, size):
    """-> (n_units, version, rec_size, data_off, f0_off)"""
    for base in (off, off + 4):
        ver = data_off = data_n = None
        for f2, o2, s2 in _riff_walk(buf, base, off + size):
            if f2 == b"vers":
                ver = struct.unpack_from("<I", buf, o2)[0]
            elif f2 == b"data":
                data_off, data_n = o2, s2
        if ver is not None and data_off is not None:
            rec = LAYOUTS[ver][0]
            return data_n // rec, ver, rec, data_off, LAYOUTS[ver][1]
    raise ValueError("unit chunk malformed")


def parse_feat_filenames(buf, off, size):
    """feat is a dict of key -> [(name, stored_id)]; 'filename' ordered by stored_id."""
    p, end = off, off + size
    while p < end:
        klen = struct.unpack_from("<H", buf, p)[0]
        p += 2
        key = buf[p:p + klen]
        p += klen
        count = struct.unpack_from("<I", buf, p)[0]
        p += 4
        if key == b"filename":
            ents = []
            for _ in range(count):
                nlen = struct.unpack_from("<H", buf, p)[0]
                p += 2
                name = buf[p:p + nlen].decode("latin-1")
                p += nlen
                sid = struct.unpack_from("<I", buf, p)[0]
                p += 4
                ents.append((sid, name))
            ents.sort()
            return [n for _, n in ents]
        for _ in range(count):
            nlen = struct.unpack_from("<H", buf, p)[0]
            p += 2 + nlen + 4
    raise ValueError("feat: 'filename' key not found")


def load_vdb(path):
    """-> (plain_bytes, data_off, data_n, {name: (offset, size)})"""
    buf = (np.frombuffer(Path(path).read_bytes(), np.uint8) ^ np.uint8(0xCE)).tobytes()
    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE VDB after XOR")
    riff_size = struct.unpack_from("<I", buf, 4)[0]
    indx = data = None
    for fcc, off, size in _riff_walk(buf, 12, riff_size + 8):
        if fcc == b"indx":
            indx = (off, size)
        elif fcc == b"data":
            data = (off, size)
        elif fcc == b"fmt ":
            sr = struct.unpack_from("<I", buf, off + 4)[0]
            if sr != SR:
                raise ValueError(f"{path}: sample_rate={sr}, expected {SR} (use the *8.vdb)")
    if indx is None or data is None:
        raise ValueError(f"{path}: missing indx/data chunk")
    p = indx[0]
    count = struct.unpack_from("<I", buf, p)[0]
    p += 4
    ents = []
    for _ in range(count):
        off_ = struct.unpack_from("<I", buf, p)[0]
        p += 4
        nlen = struct.unpack_from("<H", buf, p)[0]
        p += 2
        ents.append((off_, buf[p:p + nlen].decode("latin-1")))
        p += nlen
    recs = {}
    for i in range(len(ents) - 1):
        off_, name = ents[i]
        if name:
            recs[name] = (off_, ents[i + 1][0] - off_)
    return buf, data[0], data[1], recs


def ulaw_table():
    """G.711 u-law byte -> float32 in [-1, 1)."""
    out = np.empty(256, dtype=np.float32)
    for i in range(256):
        u = ~i & 0xFF
        sign, exp, mant = u & 0x80, (u >> 4) & 0x07, u & 0x0F
        mag = (((mant << 3) + 0x84) << exp) - 0x84
        out[i] = -mag if sign else mag
    return out / 32768.0


def tom8_pcm(vdb=None):
    buf, off, n, _ = load_vdb(vdb or paths.VOICE_TOM / "tom8.vdb")
    return ulaw_table()[np.frombuffer(buf, dtype=np.uint8)[off:off + n]]


def build_unit_table(vin=None, vdb=None, dump=None):
    """Unit table straight from tom.vin + tom8.vdb; labels from spfy_dump_voice.exe --index."""
    vin = Path(vin or paths.VOICE_TOM / "tom.vin")
    vbuf = load_vin_plain(vin)
    ch = vin_chunks(vbuf)
    n, _, rs, uoff, _ = parse_unit_table(vbuf, *ch["unit"])
    names = parse_feat_filenames(vbuf, *ch["feat"])
    _, _, _, recs = load_vdb(vdb or paths.VOICE_TOM / "tom8.vdb")
    start = np.full(n, -1, dtype=np.int64)
    dur = np.zeros(n, dtype=np.int64)
    for u in range(n):
        p = uoff + u * rs
        fi, lp = struct.unpack_from("<HH", vbuf, p + 4)
        dl = struct.unpack_from("<H", vbuf, p + 0x0A)[0]
        if fi < len(names) and names[fi] in recs:
            start[u] = recs[names[fi]][0] + lp * 8
            dur[u] = dl * 8
    phone = {}
    out = subprocess.run([str(dump or paths.SPFY_DUMP), "--index", str(vin)], capture_output=True, text=True,
                         check=True).stdout
    for line in out.splitlines()[1:]:
        c = line.split("\t")
        phone[int(c[0])] = c[4]
    return start, dur, phone


def write_units_bin(start, dur, phone, out=None):
    """'MTU1', int32 n, nlab, lablen, labels (NUL-separated), int32 start[n], int32 dur[n], int16 lab[n] (-1 unknown)"""
    n = len(start)
    labs = sorted({phone.get(u, "?") for u in range(n)})
    li = {l: i for i, l in enumerate(labs)}
    lab = np.array([li[phone.get(u, "?")] for u in range(n)], np.int16)
    blob = b"".join(l.encode() + b"\0" for l in labs)
    with open(out or paths.UNITS, "wb") as f:
        f.write(b"MTU1" + struct.pack("<iii", n, len(labs), len(blob)) + blob)
        f.write(np.clip(start, -1, 2 ** 31 - 1).astype("<i4").tobytes())
        f.write(np.clip(dur, 0, 2 ** 31 - 1).astype("<i4").tobytes())
        f.write(lab.astype("<i2").tobytes())
    return n, len(labs)


_UT = {}


def units():
    """-> (start int32[n], dur int32[n], lab int16[n], labels list) from units.bin (cached)."""
    if "u" not in _UT:
        raw = paths.UNITS.read_bytes()
        n, nlab, lablen = struct.unpack_from("<iii", raw, 4)
        labs = [l.decode() for l in raw[16:16 + lablen].split(b"\0")[:nlab]]
        o = 16 + lablen
        st = np.frombuffer(raw, "<i4", n, o)
        du = np.frombuffer(raw, "<i4", n, o + 4 * n)
        lab = np.frombuffer(raw, "<i2", n, o + 8 * n)
        _UT["u"] = (st, du, lab, labs)
    return _UT["u"]


def unit_table():
    """Same dict shape as spfy2's unitmap.unit_table(): start, dur, phone {uid: label}, sorted_start, order."""
    st, du, lab, labs = units()
    st = st.astype(np.int64)
    order = np.argsort(st)
    return {"start": st, "dur": du.astype(np.int64), "phone": {u: labs[l] for u, l in enumerate(lab) if l >= 0},
            "sorted_start": st[order], "order": order}


def uid_at(ut, sample):
    k = np.searchsorted(ut["sorted_start"], sample, side="right") - 1
    if k < 0:
        return -1
    u = int(ut["order"][k])
    return u if sample < ut["start"][u] + ut["dur"][u] else -1


def contiguous():
    """contig[u] = unit u starts where u-1 ends in the same recording stream."""
    st, du, _, _ = units()
    return np.r_[False, (st[1:] >= 0) & (np.abs(st[1:].astype(np.int64) - st[:-1] - du[:-1]) < 8)]


def tom8():
    """Memory-mapped float32 tom8 PCM (data/tom8.f32, from python -m mtcuf.prepare)."""
    if not paths.TOM8.exists():
        raise FileNotFoundError(f"{paths.TOM8} missing: run  python -m mtcuf.prepare")
    return np.memmap(paths.TOM8, dtype=np.float32, mode="r")


def describe(uids):
    st, du, lab, labs = units()
    con = contiguous()
    return [{"uid": int(u), "label": labs[lab[u]] if lab[u] >= 0 else "?", "ms": int(du[u]) // 8,
             "joins_prev": bool(con[u])} for u in uids]


if __name__ == "__main__":
    import sys
    print(json.dumps(describe([int(a) for a in sys.argv[1:]]), indent=1))
