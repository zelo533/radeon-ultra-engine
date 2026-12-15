#!/usr/bin/env python3
# Independent check of docs/FORMATS.md: decodes the golden vectors (src/quant/testdata/*.bin, produced by ggml itself)
# with a decoder written ONLY from the layouts and formulas in section 4 of FORMATS.md (pure Python, every operation
# rounded to float32, in the evaluation order of the document) and compares bit for bit. Tables come from the generated src/quant/tables.cpp.
#   python3 -I src/quant/tools/check_formats.py
import math, os, re, struct, sys

_p = struct.Struct("<f")
def _r(x):
    try:
        return _p.unpack(_p.pack(x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)

class F(float):
    """float32: every result of + - * is rounded to float32 (double arithmetic first is exact enough: 53 >= 2*24+2)."""
    def __new__(cls, x): return float.__new__(cls, _r(float(x)))
    def __add__(a, b): return F(float(a) + float(b))
    def __radd__(a, b): return F(float(b) + float(a))
    def __sub__(a, b): return F(float(a) - float(b))
    def __mul__(a, b): return F(float(a) * float(b))
    def __rmul__(a, b): return F(float(b) * float(a))

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.dirname(here)

def table(name):
    t = open(os.path.join(root, "tables.cpp")).read()
    m = re.search(r"const (\w+) %s\[(\d+)\] = \{(.*?)\};" % name, t, re.S)
    vals = [int(v, 0) for v in re.findall(r"-?0x[0-9a-fA-F]+|-?\d+", m.group(3))]
    return vals

KMASK = table("kmask_iq2xs")
KSIGNS = table("ksigns_iq2xs")
KV4 = table("kvalues_iq4nl")
G2XXS, G2XS, G2S = table("iq2xxs_grid"), table("iq2xs_grid"), table("iq2s_grid")
G3XXS, G3S, G1S = table("iq3xxs_grid"), table("iq3s_grid"), table("iq1s_grid")

f32 = F
def half(b, o): return F(struct.unpack_from("<e", b, o)[0])
def u16(b, o): return struct.unpack_from("<H", b, o)[0]
def u32(b, o): return struct.unpack_from("<I", b, o)[0]
def gbyte(g, j): return (g >> (8 * j)) & 0xff
def gsbyte(g, j):
    v = gbyte(g, j)
    return v - 256 if v > 127 else v
def sgn(sg, j): return f32(-1.0) if sg & (1 << j) else f32(1.0)

def q8_0(b):
    d = half(b, 0); return [f32(struct.unpack_from("b", b, 2 + j)[0]) * d for j in range(32)]
def q4_0(b):
    d = half(b, 0); y = [0] * 32
    for j in range(16):
        y[j] = f32((b[2 + j] & 15) - 8) * d; y[j + 16] = f32((b[2 + j] >> 4) - 8) * d
    return y
def iq4_nl(b):
    d = half(b, 0); y = [0] * 32
    for j in range(16):
        y[j] = d * f32(KV4[b[2 + j] & 15]); y[j + 16] = d * f32(KV4[b[2 + j] >> 4])
    return y
def sc_m(scales, s):
    if s < 4: return scales[s] & 63, scales[s + 4] & 63
    return (scales[s + 4] & 15) | ((scales[s - 4] >> 6) << 4), (scales[s + 4] >> 4) | ((scales[s] >> 6) << 4)
def q4_k(b):
    d, dmin, scales, qs = half(b, 0), half(b, 2), b[4:16], b[16:144]; y = [0] * 256
    for p in range(4):
        s1, m1 = sc_m(scales, 2 * p); s2, m2 = sc_m(scales, 2 * p + 1)
        d1, mm1, d2, mm2 = d * f32(s1), dmin * f32(m1), d * f32(s2), dmin * f32(m2)
        q = qs[32 * p:32 * p + 32]
        for l in range(32):
            y[64 * p + l] = d1 * f32(q[l] & 15) - mm1
            y[64 * p + 32 + l] = d2 * f32(q[l] >> 4) - mm2
    return y
def q5_k(b):
    d, dmin, scales, qh, qs = half(b, 0), half(b, 2), b[4:16], b[16:48], b[48:176]; y = [0] * 256
    for p in range(4):
        s1, m1 = sc_m(scales, 2 * p); s2, m2 = sc_m(scales, 2 * p + 1)
        d1, mm1, d2, mm2 = d * f32(s1), dmin * f32(m1), d * f32(s2), dmin * f32(m2)
        q = qs[32 * p:32 * p + 32]
        for l in range(32):
            y[64 * p + l] = d1 * f32((q[l] & 15) + (16 if (qh[l] >> (2 * p)) & 1 else 0)) - mm1
            y[64 * p + 32 + l] = d2 * f32((q[l] >> 4) + (16 if (qh[l] >> (2 * p + 1)) & 1 else 0)) - mm2
    return y
def q6_k(b):
    ql, qh = b[0:128], b[128:192]
    scales = [v - 256 if v > 127 else v for v in b[192:208]]; d = half(b, 208); y = [0] * 256
    for n in range(2):
        for l in range(32):
            i = l // 16
            q1 = ((ql[64 * n + l] & 15) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[64 * n + l + 32] & 15) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32
            sc = scales[8 * n:]
            y[128 * n + l] = d * f32(sc[i + 0]) * f32(q1)
            y[128 * n + l + 32] = d * f32(sc[i + 2]) * f32(q2)
            y[128 * n + l + 64] = d * f32(sc[i + 4]) * f32(q3)
            y[128 * n + l + 96] = d * f32(sc[i + 6]) * f32(q4)
    return y
def iq4_xs(b):
    d, sh, sl, qs = half(b, 0), u16(b, 2), b[4:8], b[8:136]; y = [0] * 256
    for ib in range(8):
        ls = ((sl[ib // 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
        dl = d * f32(ls - 32)
        for j in range(16):
            y[32 * ib + j] = dl * f32(KV4[qs[16 * ib + j] & 15]); y[32 * ib + 16 + j] = dl * f32(KV4[qs[16 * ib + j] >> 4])
    return y
def iq3_s(b):
    d, qs, qh, signs, scales = half(b, 0), b[2:66], b[66:74], b[74:106], b[106:110]; y = [0] * 256
    for s in range(8):
        n = (scales[s // 2] >> (4 * (s % 2))) & 15
        db = d * f32(1 + 2 * n)
        for l in range(4):
            i0 = qs[8 * s + 2 * l] | (((qh[s] >> (2 * l)) & 1) << 8)
            i1 = qs[8 * s + 2 * l + 1] | (((qh[s] >> (2 * l + 1)) & 1) << 8)
            g0, g1, sg = G3S[i0], G3S[i1], signs[4 * s + l]
            for j in range(4):
                y[32 * s + 8 * l + j] = db * f32(gbyte(g0, j)) * sgn(sg, j)
                y[32 * s + 8 * l + 4 + j] = db * f32(gbyte(g1, j)) * sgn(sg, j + 4)
    return y
def iq3_xxs(b):
    d, qi = half(b, 0), b[2:66]; y = [0] * 256
    for s in range(8):
        a = u32(b, 66 + 4 * s)
        db = d * (f32(0.5) + f32(a >> 28)) * f32(0.5)
        for l in range(4):
            sg = KSIGNS[(a >> (7 * l)) & 127]
            g0, g1 = G3XXS[qi[8 * s + 2 * l]], G3XXS[qi[8 * s + 2 * l + 1]]
            for j in range(4):
                y[32 * s + 8 * l + j] = db * f32(gbyte(g0, j)) * sgn(sg, j)
                y[32 * s + 8 * l + 4 + j] = db * f32(gbyte(g1, j)) * sgn(sg, j + 4)
    return y
def iq2_s(b):
    d, qs, sg, qh, scales = half(b, 0), b[2:34], b[34:66], b[66:74], b[74:82]; y = [0] * 256
    for s in range(8):
        db = [d * (f32(0.5) + f32(scales[s] & 15)) * f32(0.25), d * (f32(0.5) + f32(scales[s] >> 4)) * f32(0.25)]
        for l in range(4):
            idx = qs[4 * s + l] | (((qh[s] >> (2 * l)) & 3) << 8)
            for j in range(8):
                y[32 * s + 8 * l + j] = db[l // 2] * f32(gbyte(G2S[idx], j)) * sgn(sg[4 * s + l], j)
    return y
def iq2_xs(b):
    d, scales = half(b, 0), b[66:74]; y = [0] * 256
    for s in range(8):
        db = [d * (f32(0.5) + f32(scales[s] & 15)) * f32(0.25), d * (f32(0.5) + f32(scales[s] >> 4)) * f32(0.25)]
        for l in range(4):
            w = u16(b, 2 + 2 * (4 * s + l)); g = G2XS[w & 511]; sg = KSIGNS[w >> 9]
            for j in range(8):
                y[32 * s + 8 * l + j] = db[l // 2] * f32(gbyte(g, j)) * sgn(sg, j)
    return y
def iq2_xxs(b):
    d = half(b, 0); y = [0] * 256
    for s in range(8):
        o = 2 + 8 * s; a = u32(b, o + 4); db = d * (f32(0.5) + f32(a >> 28)) * f32(0.25)
        for l in range(4):
            sg = KSIGNS[(a >> (7 * l)) & 127]; g = G2XXS[b[o + l]]
            for j in range(8):
                y[32 * s + 8 * l + j] = db * f32(gbyte(g, j)) * sgn(sg, j)
    return y
def iq1_s(b):
    d, qs = half(b, 0), b[2:34]; y = [0] * 256
    for s in range(8):
        h = u16(b, 34 + 2 * s)
        dl = d * f32(2 * ((h >> 12) & 7) + 1)
        delta = f32(-0.125) if h & 0x8000 else f32(0.125)
        for l in range(4):
            idx = qs[4 * s + l] | (((h >> (3 * l)) & 7) << 8)
            for j in range(8):
                y[32 * s + 8 * l + j] = dl * (f32(gsbyte(G1S[idx], j)) + delta)
    return y
def iq1_m(b):
    qs, qh = b[0:32], b[32:48]; sc = [u16(b, 48 + 2 * k) for k in range(4)]
    h = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000)
    d = F(struct.unpack("<e", struct.pack("<H", h))[0]); y = [0] * 256
    for s in range(8):
        dl1 = d * f32(2 * ((sc[s // 2] >> (6 * (s % 2))) & 7) + 1)
        dl2 = d * f32(2 * ((sc[s // 2] >> (6 * (s % 2) + 3)) & 7) + 1)
        q, hh = qs[4 * s:4 * s + 4], qh[2 * s:2 * s + 2]
        idx = [q[0] | ((hh[0] << 8) & 0x700), q[1] | ((hh[0] << 4) & 0x700), q[2] | ((hh[1] << 8) & 0x700), q[3] | ((hh[1] << 4) & 0x700)]
        delta = [f32(-0.125) if hh[0] & 0x08 else f32(0.125), f32(-0.125) if hh[0] & 0x80 else f32(0.125),
                 f32(-0.125) if hh[1] & 0x08 else f32(0.125), f32(-0.125) if hh[1] & 0x80 else f32(0.125)]
        for l in range(4):
            dl = dl1 if l < 2 else dl2
            for j in range(8):
                y[32 * s + 8 * l + j] = dl * (f32(gsbyte(G1S[idx[l]], j)) + delta[l])
    return y

DEC = {"Q8_0": (34, q8_0), "Q4_0": (18, q4_0), "IQ4_NL": (18, iq4_nl), "Q4_K": (144, q4_k), "Q5_K": (176, q5_k), "Q6_K": (210, q6_k),
       "IQ4_XS": (136, iq4_xs), "IQ3_S": (110, iq3_s), "IQ3_XXS": (98, iq3_xxs), "IQ2_S": (82, iq2_s), "IQ2_XS": (74, iq2_xs),
       "IQ2_XXS": (66, iq2_xxs), "IQ1_S": (50, iq1_s), "IQ1_M": (56, iq1_m)}

bad = 0
for name, (bb, fn) in DEC.items():
    raw = open(os.path.join(root, "testdata", name + ".bin"), "rb").read()
    magic, t, nblocks, nel, nbytes = struct.unpack_from("<4sIIII", raw, 0)
    assert magic == b"RUEG" and nbytes == nblocks * bb, name
    src = raw[20:20 + nbytes]
    ref = raw[20 + nbytes:20 + nbytes + 4 * nel]
    vals = [v for k in range(nblocks) for v in fn(src[k * bb:(k + 1) * bb])]
    got = struct.pack("<%df" % len(vals), *vals)
    ok = len(vals) == nel and got == ref
    print("%-8s %5d elements  independent decoder from FORMATS.md: %s" % (name, nel, "bit-identical" if ok else "MISMATCH"))
    bad += 0 if ok else 1
sys.exit(1 if bad else 0)
