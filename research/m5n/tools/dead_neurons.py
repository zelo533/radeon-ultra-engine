#!/usr/bin/env python3
"""Dead routed-expert neurons in an m5n GGUF (MXFP4 experts), and never-routed experts from an m5n_route dump.

dead_neurons.py MODEL.gguf [--route ROUTE.idx] [--thr 2^-15] [--layers 0,16,..]
A neuron j of expert e = row j of ffn_up_exps (768 inputs) and column j of ffn_down_exps (768 outputs).
It counts as dead when max |w| over BOTH its up row and its down column is below --thr (the X claim used < 2^-15).
Also reports up-only / down-only dead counts, so either reading of the claim can be checked.
MXFP4 block (ggml): 1 byte e8m0 scale e, 16 bytes nibbles; value = kv[code] * 2^(e-128), kv = 0,1,2,3,4,6,8,12 (sign in bit 3).
"""
import argparse, struct, sys
import numpy as np

KV = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12], dtype=np.float32)   # |value| per code
T_MXFP4 = 39

def gguf_tensors(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
    def s():
        n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode(errors="replace")
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def skip(t):
        if t == 8: s()
        elif t == 9:
            at, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n): skip(at)
        else: f.read(SZ[t])
    align = 32
    for _ in range(nkv):
        k = s(); t, = struct.unpack("<I", f.read(4))
        if k == "general.alignment": align, = struct.unpack("<I", f.read(4))
        else: skip(t)
    infos = []
    for _ in range(nt):
        name = s(); nd, = struct.unpack("<I", f.read(4))
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd)); typ, off = struct.unpack("<IQ", f.read(12))
        infos.append((name, dims, typ, off))
    base = (f.tell() + align - 1) // align * align
    return {n: (d, t, base + o) for n, d, t, o in infos}

def block_max(raw):
    """raw: uint8 [..., nblk, 17] -> max |w| per block [..., nblk] and per element [..., nblk, 32]."""
    e = raw[..., 0].astype(np.int32)
    q = raw[..., 1:]
    codes = np.concatenate([q & 15, q >> 4], axis=-1)          # element i = low nibble of byte i, i+16 = high nibble
    scale = np.ldexp(np.float32(1), e - 128).astype(np.float32)
    return KV[codes] * scale[..., None]                          # |w| per element

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--route"); ap.add_argument("--thr", type=float, default=2.0 ** -15)
    ap.add_argument("--layers")
    a = ap.parse_args()
    T = gguf_tensors(a.model)
    mm = np.memmap(a.model, dtype=np.uint8, mode="r")
    blks = sorted(int(n.split(".")[1]) for n in T if n.endswith("ffn_up_exps.weight"))
    if a.layers: blks = [b for b in blks if b in {int(x) for x in a.layers.split(",")}]
    print(f"model {a.model}\nMoE blocks {blks}\nthreshold {a.thr:.3g}")
    print("blk moe# | dead(up&down) per expert: min/median/max | experts with >=1 | up-only median | down-only median | tot dead %")
    for mi, b in enumerate(blks):
        (du, tu, ou), (dd, td, od) = T[f"blk.{b}.ffn_up_exps.weight"], T[f"blk.{b}.ffn_down_exps.weight"]
        du, dd = du[:3], dd[:3]
        assert tu == T_MXFP4 and td == T_MXFP4, (tu, td)
        K, N, E = du            # up: 768 inputs, 4096 neurons, 512 experts
        Nd, Kd, Ed = dd         # down: 4096 inputs (neurons), 768 outputs
        assert (Nd, Kd, Ed) == (N, K, E), (du, dd)
        dead_both = np.empty(E, np.int64); dead_up = np.empty(E, np.int64); dead_dn = np.empty(E, np.int64)
        bu = K // 32 * 17; bd = N // 32 * 17
        for e in range(E):
            up = np.asarray(mm[ou + e * N * bu: ou + (e + 1) * N * bu]).reshape(N, K // 32, 17)
            mu = block_max(up).max(axis=(1, 2))                                  # per neuron (row)
            dn = np.asarray(mm[od + e * K * bd: od + (e + 1) * K * bd]).reshape(K, N // 32, 17)
            md = block_max(dn).reshape(K, N).max(axis=0)                          # per neuron (column)
            dead_up[e] = (mu < a.thr).sum(); dead_dn[e] = (md < a.thr).sum(); dead_both[e] = ((mu < a.thr) & (md < a.thr)).sum()
        print(f"{b:3d} {mi:4d} | {dead_both.min():5d} {int(np.median(dead_both)):5d} {dead_both.max():5d} of {N} | "
              f"{(dead_both > 0).sum():3d}/{E} | {int(np.median(dead_up)):5d} | {int(np.median(dead_dn)):5d} | "
              f"{100 * dead_both.sum() / (N * E):5.2f} %", flush=True)
    if a.route:
        sys.path.insert(0, __file__.rsplit("/", 1)[0])
        from route_sim import load
        layers, seqs, n = load(a.route)
        print(f"\nrouting: {n} tokens, {len(layers)} MoE layers")
        print("blk | experts never picked | picked <0.01 % of slots | top-1 expert share | share of slots by least-used half")
        for il in layers:
            c = np.bincount(seqs[il].ravel(), minlength=512); tot = c.sum(); srt = np.sort(c)
            print(f"{il:3d} | {(c == 0).sum():3d} | {(c < 1e-4 * tot).sum():3d} | {100 * srt[-1] / tot:5.2f} % | {100 * srt[:256].sum() / tot:5.2f} %")

if __name__ == "__main__":
    main()
