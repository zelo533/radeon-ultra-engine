#!/usr/bin/env python3
"""q6k.py: read rows of the output matrix (Q6_K) and the vocabulary from the weights GGUF, with NumPy only.

  from q6k import Gguf; g = Gguf(path); W = g.q6k_rows("output.weight", ids)  ->  float32 [len(ids), 2048]
"""
import mmap, struct
import numpy as np

_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Gguf:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        assert self.mm[:4] == b"GGUF"
        self.pos = 4
        self.version = self.u32()
        n_tensors, n_kv = self.u64(), self.u64()
        self.kv = {}
        for _ in range(n_kv):
            k = self.string()
            t = self.u32()
            self.kv[k] = self.value(t, skip_big=(k == "tokenizer.ggml.tokens" or k == "tokenizer.ggml.merges" or k == "tokenizer.ggml.token_type"), key=k)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string()
            nd = self.u32()
            dims = [self.u64() for _ in range(nd)]
            typ = self.u32()
            off = self.u64()
            self.tensors[name] = (dims, typ, off)
        align = int(self.kv.get("general.alignment", 32))
        self.data0 = (self.pos + align - 1) // align * align

    def u32(self):
        v = struct.unpack_from("<I", self.mm, self.pos)[0]
        self.pos += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.mm, self.pos)[0]
        self.pos += 8
        return v

    def string(self):
        n = self.u64()
        s = bytes(self.mm[self.pos:self.pos + n]).decode("utf-8", "replace")
        self.pos += n
        return s

    def value(self, t, skip_big=False, key=""):
        if t in _SCALAR:
            fmt = "<" + _SCALAR[t]
            v = struct.unpack_from(fmt, self.mm, self.pos)[0]
            self.pos += struct.calcsize(fmt)
            return v
        if t == 8:
            return self.string()
        if t == 9:
            et = self.u32()
            n = self.u64()
            if et in _SCALAR and not skip_big:
                fmt = "<%d%s" % (n, _SCALAR[et])
                v = list(struct.unpack_from(fmt, self.mm, self.pos))
                self.pos += struct.calcsize(fmt)
                return v
            out = []
            for _ in range(n):
                v = self.value(et)
                if key == "tokenizer.ggml.tokens":
                    out.append(v)
            return out
        raise ValueError("gguf value type %d" % t)

    def q6k_rows(self, name, ids):
        dims, typ, off = self.tensors[name]
        assert typ == 14, "not Q6_K"
        cols = dims[0]
        nb = cols // 256
        rowb = nb * 210
        base = self.data0 + off
        ids = np.asarray(ids, dtype=np.int64)
        buf = np.empty((len(ids), nb, 210), dtype=np.uint8)
        for i, r in enumerate(ids):
            buf[i] = np.frombuffer(self.mm, dtype=np.uint8, count=rowb, offset=base + int(r) * rowb).reshape(nb, 210)
        return dequant_q6k(buf).reshape(len(ids), cols)


def dequant_q6k(blocks):
    """blocks: uint8 [..., 210] -> float32 [..., 256] (ggml dequantize_row_q6_K)."""
    ql = blocks[..., 0:128].astype(np.int32)
    qh = blocks[..., 128:192].astype(np.int32)
    sc = blocks[..., 192:208].view(np.int8).astype(np.float32)
    d = blocks[..., 208:210].copy().view(np.float16).astype(np.float32)[..., 0]
    out = np.empty(blocks.shape[:-1] + (256,), dtype=np.float32)
    for n in range(2):
        qlh = ql[..., 64 * n:64 * n + 64]
        qhh = qh[..., 32 * n:32 * n + 32]
        s = sc[..., 8 * n:8 * n + 8]
        l = np.arange(32)
        isx = l // 16
        q1 = ((qlh[..., 0:32] & 0xF) | (((qhh >> 0) & 3) << 4)) - 32
        q2 = ((qlh[..., 32:64] & 0xF) | (((qhh >> 2) & 3) << 4)) - 32
        q3 = ((qlh[..., 0:32] >> 4) | (((qhh >> 4) & 3) << 4)) - 32
        q4 = ((qlh[..., 32:64] >> 4) | (((qhh >> 6) & 3) << 4)) - 32
        o = 128 * n
        out[..., o + 0:o + 32] = d[..., None] * s[..., isx + 0] * q1
        out[..., o + 32:o + 64] = d[..., None] * s[..., isx + 2] * q2
        out[..., o + 64:o + 96] = d[..., None] * s[..., isx + 4] * q3
        out[..., o + 96:o + 128] = d[..., None] * s[..., isx + 6] * q4
    return out
