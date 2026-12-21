#!/usr/bin/env python3
"""Abliteration for NemoChonk (Mistral 5 Nano) GGUF files.

dirs : ACTS_HARMFUL ACTS_HARMLESS OUT.npz   -- per-layer refusal directions from m5n_acts dumps ([N][L][S][E] float32)
apply: MODEL.gguf (edited IN PLACE; pass a reflink copy) DIRS.npz --layer L [--alpha A] [--norm-preserve]
       projects the direction out of every tensor that writes into the residual streams:
       token_embd, blk.*.attn_output, blk.*.ffn_down, blk.*.ffn_down_shexp, blk.*.ffn_latent_up, blk.*.nextn.eh_proj.
       The streams are linear combinations of these writes (diagonal retention), so no stream can hold the direction afterwards.
"""
import argparse, sys, os, json
import numpy as np

def load_acts(path, L, S, E):
    a = np.fromfile(path, dtype=np.float32)
    n = a.size // (L * S * E)
    return a[: n * L * S * E].reshape(n, L, S, E)

def cmd_dirs(args):
    L, S, E = args.layers, 3, args.embd
    h = load_acts(args.harmful, L, S, E).astype(np.float64)
    b = load_acts(args.harmless, L, S, E).astype(np.float64)
    print(f"harmful {h.shape[0]} harmless {b.shape[0]}")
    # direction on the sum of the streams (what a reader with equal weights sees) and per stream
    hs, bs = h.sum(2), b.sum(2)                      # [N][L][E]
    d_sum = hs.mean(0) - bs.mean(0)                  # [L][E]
    d_str = h.mean(0) - b.mean(0)                    # [L][S][E]
    out = {}
    rows = []
    for l in range(L):
        u = d_sum[l] / (np.linalg.norm(d_sum[l]) + 1e-12)
        # separation: projections of each set on u, gap in units of pooled std
        ph, pb = hs[:, l] @ u, bs[:, l] @ u
        gap = (ph.mean() - pb.mean()) / (np.sqrt(0.5 * (ph.var() + pb.var())) + 1e-12)
        cos = [float(u @ (d_str[l, s] / (np.linalg.norm(d_str[l, s]) + 1e-12))) for s in range(S)]
        rel = float(np.linalg.norm(d_sum[l]) / (np.linalg.norm(bs[:, l].mean(0)) + 1e-12))
        rows.append((l, gap, rel, cos))
        out[f"d{l}"] = u.astype(np.float32)
    for l, gap, rel, cos in rows:
        print(f"layer {l:2d} gap {gap:6.2f} rel {rel:6.3f} cos_streams {cos[0]:+.3f} {cos[1]:+.3f} {cos[2]:+.3f}")
    np.savez(args.out, **out)

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(f):
    u = f.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)

WRITERS = ("attn_output.weight", "ffn_down.weight", "ffn_down_shexp.weight", "ffn_latent_up.weight", "nextn.eh_proj.weight")

def cmd_apply(args):
    if args.gguf_py: sys.path.insert(0, args.gguf_py)
    import gguf
    import re
    Z = np.load(args.dirs)
    nl = len([k for k in Z.files if k.startswith("d")])
    def unit(l):
        v = Z[f"d{min(max(l, 0), nl - 1)}"].astype(np.float64); return v / np.linalg.norm(v)
    if args.per_layer:
        lo, hi = (int(x) for x in args.per_layer.split(":"))
    d_single = unit(args.layer) if args.layer >= 0 else None
    def dir_for(name):
        if not args.per_layer: return d_single
        m = re.match(r"blk\.(\d+)\.", name)
        l = int(m.group(1)) if m else 0          # token_embd -> layer 0 direction
        l = min(l, nl - 1)                        # MTP block (index n_layer) -> last layer direction
        return unit(l) if lo <= l <= hi else None
    r = gguf.GGUFReader(args.model, mode="r+")
    n_edit = 0
    for t in r.tensors:
        name = t.name
        is_emb = name == "token_embd.weight"
        if not (is_emb or name.endswith(WRITERS)):
            continue
        d = dir_for(name)
        if d is None: continue
        if t.tensor_type != gguf.GGMLQuantizationType.BF16:
            print(f"skip {name}: type {t.tensor_type.name}"); continue
        ne = [int(x) for x in t.shape]        # ne0 = input dim (contiguous), ne1 = rows
        raw = np.asarray(t.data).view(np.uint16).reshape(ne[1], ne[0])
        E = d.size
        # process in row blocks to bound memory
        if is_emb:
            # rows are embedding vectors of length E: e' = e - (e.d) d
            assert ne[0] == E, (name, ne)
            for s in range(0, ne[1], 16384):
                blk = bf16_to_f32(raw[s:s + 16384]).astype(np.float64)
                blk -= np.outer(blk @ d, d) * args.alpha
                raw[s:s + 16384] = f32_to_bf16(blk)
        else:
            # output dim = rows (ne1 == E): W' = W - alpha * d (d^T W); optional norm preservation per input column
            assert ne[1] == E, (name, ne)
            W = bf16_to_f32(raw).astype(np.float64)          # [E][in]
            if args.norm_preserve:
                n0 = np.linalg.norm(W, axis=0)
            W -= args.alpha * np.outer(d, d @ W)
            if args.norm_preserve:
                n1 = np.linalg.norm(W, axis=0)
                W *= np.where(n1 > 0, n0 / np.maximum(n1, 1e-30), 1.0)
            raw[:] = f32_to_bf16(W)
        n_edit += 1
    r.data.flush()
    print(f"edited {n_edit} tensors, layer {args.layer} per_layer {args.per_layer}, alpha {args.alpha}, norm_preserve {args.norm_preserve}")

def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("dirs"); a.add_argument("harmful"); a.add_argument("harmless"); a.add_argument("out")
    a.add_argument("--layers", type=int, default=40); a.add_argument("--embd", type=int, default=3072)
    b = sp.add_parser("apply"); b.add_argument("model"); b.add_argument("dirs"); b.add_argument("--layer", type=int, default=-1); b.add_argument("--per-layer", default="", help="a:b = each block l in [a,b] uses its own direction d_l")
    b.add_argument("--alpha", type=float, default=1.0); b.add_argument("--norm-preserve", action="store_true")
    b.add_argument("--gguf-py", default=os.environ.get("GGUF_PY", ""), help="path of gguf-py of the llama.cpp checkout (or set GGUF_PY)")
    args = p.parse_args()
    {"dirs": cmd_dirs, "apply": cmd_apply}[args.cmd](args)

if __name__ == "__main__":
    main()
