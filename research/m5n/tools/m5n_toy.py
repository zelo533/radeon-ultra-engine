#!/usr/bin/env python3
# m5n_toy.py: cut a small Mistral 5 Nano (nemochonk) GGUF out of the real one, with the real dimensions, for fast tests
# (W2-toy of research/m5n/DESIGN.md). Reads the source read-only (gguf-py memmap; only the kept tensors are touched).
#
#   PYTHONPATH=<src-m5n>/gguf-py <venv>/python m5n_toy.py SRC.gguf DST.gguf [--blocks 0,2,3] [--experts 16] [--vocab 8192] [--no-mtp]
#
# What changes against the source:
#   * trunk blocks: only --blocks (in that order, renumbered 0..n-1); the MTP block (the last block of the source) follows as
#     block n unless --no-mtp. The per-layer arrays (feed_forward_length, head_count_kv, expert_feed_forward_length) are cut
#     the same way; block_count and nextn_predict_layers follow.
#   * experts: the first --experts of every MoE layer (ffn_{up,down}_exps, the matching rows of ffn_gate_inp and entries of
#     exp_probs_b); expert_count follows; expert_used_count is unchanged (10).
#   * vocabulary: the first --vocab tokens (token_embd and output rows, tokenizer tokens / scores / token_type, the merges whose
#     two parts and result are all kept); vocab_size follows. Special token ids must stay below --vocab.
# Every kept tensor keeps its type and bytes (BF16 dense, MXFP4 experts, F32 small tensors).
import argparse
import re
import sys

import numpy as np
from gguf import GGUFReader, GGUFValueType, GGUFWriter

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--blocks", default="0,2,3")
ap.add_argument("--experts", type=int, default=16)
ap.add_argument("--vocab", type=int, default=8192)
ap.add_argument("--no-mtp", action="store_true")
a = ap.parse_args()

r = GGUFReader(a.src, "r")
arch = r.fields["general.architecture"].contents()
assert arch == "nemochonk", arch
P = arch + "."
n_src = int(r.fields[P + "block_count"].contents())
n_nextn = int(r.fields[P + "nextn_predict_layers"].contents())
keep = [int(x) for x in a.blocks.split(",")]
assert all(0 <= b < n_src - n_nextn for b in keep), keep
src_of = list(keep)                       # new block index -> source block index
if not a.no_mtp:
    assert n_nextn == 1
    src_of.append(n_src - 1)
new_of = {s: i for i, s in enumerate(src_of)}
V, E = a.vocab, a.experts

w = GGUFWriter(a.dst, arch)
per_layer = {P + "feed_forward_length", P + "attention.head_count_kv", P + "expert_feed_forward_length"}
for key, f in r.fields.items():
    if key.startswith("GGUF.") or key == "general.architecture":
        continue
    vt = f.types[0]
    sub = f.types[1] if vt == GGUFValueType.ARRAY and len(f.types) > 1 else None
    val = f.contents()
    if key == P + "block_count":
        val = len(src_of)
    elif key == P + "nextn_predict_layers":
        val = 0 if a.no_mtp else 1
    elif key == P + "expert_count":
        val = E
    elif key == P + "vocab_size":
        val = V
    elif key in per_layer:
        if isinstance(val, list):
            val = [val[s] for s in src_of]
    elif key in ("tokenizer.ggml.tokens", "tokenizer.ggml.scores", "tokenizer.ggml.token_type"):
        val = val[:V]
    elif key == "tokenizer.ggml.merges":
        kept = set(r.fields["tokenizer.ggml.tokens"].contents()[:V])
        out = []
        for m in val:
            p = m.split(" ")
            if len(p) == 2 and p[0] in kept and p[1] in kept and (p[0] + p[1]) in kept:
                out.append(m)
        print(f"merges: {len(out)} of {len(val)} kept", file=sys.stderr)
        val = out
    elif key.startswith("tokenizer.ggml.") and key.endswith("_token_id"):
        assert int(val) < V, (key, val)
    if vt == GGUFValueType.ARRAY:
        w.add_key_value(key, val, vt, sub_type=sub)
    else:
        w.add_key_value(key, val, vt)

blk_re = re.compile(r"^blk\.(\d+)\.(.*)$")
total = 0
for t in r.tensors:
    name = t.name
    data = t.data
    m = blk_re.match(name)
    if m:
        s = int(m.group(1))
        if s not in new_of:
            continue
        rest = m.group(2)
        name = f"blk.{new_of[s]}.{rest}"
        if rest in ("ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias"):
            data = data[:E]
    elif name in ("token_embd.weight", "output.weight"):
        data = data[:V]
    elif name.startswith("v.") or name.startswith("mm."):
        continue
    data = np.ascontiguousarray(data)
    total += data.nbytes
    if data.dtype == np.uint8:
        w.add_tensor(name, data, raw_shape=data.shape, raw_dtype=t.tensor_type)
    else:
        w.add_tensor(name, data, raw_dtype=t.tensor_type)
    print(f"{name:40s} {t.tensor_type.name:6s} {list(data.shape)}", file=sys.stderr)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {a.dst}: {len(src_of)} blocks (source {src_of}), {E} experts, vocab {V}, tensor data {total / 1e6:.1f} MB", file=sys.stderr)
