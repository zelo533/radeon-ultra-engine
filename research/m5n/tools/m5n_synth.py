#!/usr/bin/env python3
# m5n_synth.py: a SYNTHETIC Mistral 5 Nano (nemochonk) GGUF with the real per-block dimensions and random weights, for laptop tests
# of the card engine (src/nc) against the CPU reference (src/ref/nc_ref) without the 60 GB model. Python standard library only.
#
#   python3 m5n_synth.py OUT.gguf [--blocks gdp+dense,mqa+moe,gdp+moe,gdp] [--vocab 4096] [--seed 1]
#
# Every block is "<mixer>+<ffn>" with mixer gdp | mqa and ffn dense | moe | none (a block without "+" has no FFN). The router
# kernel needs the real 512 experts, so a MoE block costs 1.7 GB (MXFP4). Weights: BF16 dense matrices (|w| ~ 0.008 .. 0.03),
# F32 small tensors (norms ~ 1, hyper-connection weights as the converter writes them, router gate, indexer proj), MXFP4
# experts with block scale byte 121 (|w| <= 12 * 2^-7). No tokenizer: the engines are driven with token ids.
import argparse
import math
import os
import random
import struct

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--blocks", default="gdp+dense,mqa+moe,gdp+moe,gdp")
ap.add_argument("--vocab", type=int, default=4096)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
rnd = random.Random(a.seed)

E, NH, HD, NS = 3072, 16, 256, 3
NX, NU, LAT, FFE, FF = 512, 10, 768, 4096, 12288
IH, ID = 4, 128
GH, GD, GV, GR = 24, 128, 64, 3
CH = GH * GD + GR * GH * GD + GR * GH * GV          # 16896 GDP channels
blocks = [b.split("+") for b in a.blocks.split(",")]
for b in blocks:
    assert b[0] in ("gdp", "mqa") and (len(b) == 1 or b[1] in ("dense", "moe", "none")), b

F32, BF16, MXFP4 = 0, 30, 39
tensors = []   # (name, dims (ggml order: fastest first), type, generator -> bytes iterator, nbytes)


def nbytes(dims, t):
    n = 1
    for d in dims:
        n *= d
    return n * 4 if t == F32 else n * 2 if t == BF16 else n // 32 * 17


def f32_gen(vals):
    def g():
        yield struct.pack("<%df" % len(vals), *vals)
    return g


HI = bytes(((b & 0x80) | 60) for b in range(256))   # BF16 high byte: sign kept, exponent 120..121


def bf16_gen(n):
    def g():
        left = n
        while left:
            k = min(left, 1 << 22)
            d = bytearray(os.urandom(2 * k))
            d[1::2] = bytes(d[1::2]).translate(HI)
            yield bytes(d)
            left -= k
    return g


def mx_gen(nblk):
    def g():
        left = nblk
        while left:
            k = min(left, 1 << 20)
            d = bytearray(os.urandom(17 * k))
            d[0::17] = bytes([121]) * k
            yield bytes(d)
            left -= k
    return g


def add(name, dims, t, gen=None, vals=None):
    if t == F32:
        gen = f32_gen(vals)
        assert len(vals) == math.prod(dims), name
    elif gen is None:
        gen = bf16_gen(math.prod(dims)) if t == BF16 else mx_gen(math.prod(dims) // 32)
    tensors.append((name, dims, t, gen, nbytes(dims, t)))


def norm(n, lo=0.8, hi=1.2):
    return [rnd.uniform(lo, hi) for _ in range(n)]


def sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def hc_read():
    return [sig(rnd.uniform(-2, 2)) for _ in range(NS)]


def hc_write():
    return [2 * sig(rnd.uniform(-2, 2)) for _ in range(NS)]


def hc_mix():
    m = [0.0] * 9
    for s in range(NS):
        m[s * 3 + s] = 1 - 0.1 * sig(-rnd.uniform(-3, 3))
    return m


add("token_embd.weight", [E, a.vocab], BF16)
add("output.weight", [E, a.vocab], BF16)
add("output_norm.weight", [E], F32, vals=norm(E))
add("hc_head_read.weight", [NS], F32, vals=hc_read())
n_ff, n_ffe, n_kv = [], [], []
for i, b in enumerate(blocks):
    n = lambda s: "blk.%d.%s" % (i, s)
    mixer, ffn = b[0], (b[1] if len(b) > 1 else "none")
    n_kv.append(1 if mixer == "mqa" else 0)
    n_ff.append(FF if ffn == "dense" else 0)
    n_ffe.append(FFE if ffn == "moe" else 0)
    add(n("attn_norm.weight"), [E], F32, vals=norm(E))
    add(n("hc_attn_read.weight"), [NS], F32, vals=hc_read())
    add(n("hc_attn_write.weight"), [NS], F32, vals=hc_write())
    add(n("hc_attn_mix.weight"), [NS, NS], F32, vals=hc_mix())
    if mixer == "gdp":
        add(n("attn_q.weight"), [E, GH * GD], BF16)
        add(n("attn_k.weight"), [E, GR * GH * GD], BF16)
        add(n("attn_v.weight"), [E, GR * GH * GV], BF16)
        add(n("attn_output.weight"), [GH * GV, E], BF16)
        add(n("attn_gate.weight"), [E, GH * GV], BF16)
        add(n("ssm_alpha.weight"), [E, GH], BF16)
        add(n("ssm_beta.weight"), [E, GH * GR], BF16)
        add(n("ssm_conv1d.weight"), [4, CH], F32, vals=[rnd.uniform(-0.6, 0.6) for _ in range(4 * CH)])
        add(n("ssm_a.weight"), [GH], F32, vals=[-math.exp(rnd.uniform(-1.5, 1.5)) for _ in range(GH)])
        add(n("ssm_dt.bias"), [GH], F32, vals=[rnd.uniform(-1, 1) for _ in range(GH)])
        add(n("ssm_norm.weight"), [GH * GV], F32, vals=norm(GH * GV))
    else:
        add(n("attn_q.weight"), [E, HD * NH], BF16)
        add(n("attn_k.weight"), [E, HD], BF16)
        add(n("attn_v.weight"), [E, HD], BF16)
        add(n("attn_output.weight"), [HD * NH, E], BF16)
        add(n("indexer.q_norm.weight"), [E], F32, vals=norm(E))
        add(n("indexer.q_norm.bias"), [E], F32, vals=[rnd.uniform(-0.1, 0.1) for _ in range(E)])
        add(n("indexer.k_norm.weight"), [ID], F32, vals=norm(ID))
        add(n("indexer.k_norm.bias"), [ID], F32, vals=[rnd.uniform(-0.1, 0.1) for _ in range(ID)])
        add(n("indexer.attn_q_b.weight"), [E, ID * IH], BF16)
        add(n("indexer.attn_k.weight"), [E, ID], BF16)
        add(n("indexer.proj.weight"), [E, IH], F32, vals=[rnd.gauss(0, 0.02) for _ in range(E * IH)])
    if ffn == "none":
        continue
    add(n("ffn_norm.weight"), [E], F32, vals=norm(E))
    add(n("hc_ffn_read.weight"), [NS], F32, vals=hc_read())
    add(n("hc_ffn_write.weight"), [NS], F32, vals=hc_write())
    add(n("hc_ffn_mix.weight"), [NS, NS], F32, vals=hc_mix())
    if ffn == "dense":
        add(n("ffn_up.weight"), [E, FF], BF16)
        add(n("ffn_down.weight"), [FF, E], BF16)
        continue
    add(n("hc_moe_read.weight"), [NS], F32, vals=hc_read())
    add(n("ffn_pre_exp_norm.weight"), [E], F32, vals=norm(E))
    add(n("ffn_gate_inp.weight"), [E, NX], F32, vals=[rnd.gauss(0, 0.02) for _ in range(E * NX)])
    add(n("exp_probs_b.bias"), [NX], F32, vals=[rnd.gauss(0, 0.05) for _ in range(NX)])
    add(n("ffn_latent_down.weight"), [E, LAT], BF16)
    add(n("ffn_latent_up.weight"), [LAT, E], BF16)
    add(n("ffn_routed_norm.weight"), [LAT], F32, vals=norm(LAT))
    add(n("ffn_up_exps.weight"), [LAT, FFE, NX], MXFP4)
    add(n("ffn_down_exps.weight"), [FFE, LAT, NX], MXFP4)
    add(n("ffn_up_shexp.weight"), [E, FFE], BF16)
    add(n("ffn_down_shexp.weight"), [FFE, E], BF16)

P = "nemochonk."
U32, I32, F32V, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
kv = [
    ("general.architecture", STR, "nemochonk"),
    ("general.name", STR, "m5n-synth"),
    (P + "block_count", U32, len(blocks)),
    (P + "nextn_predict_layers", U32, 0),
    (P + "embedding_length", U32, E),
    (P + "attention.head_count", U32, NH),
    (P + "attention.key_length", U32, HD),
    (P + "attention.value_length", U32, HD),
    (P + "hyper_connection.count", U32, NS),
    (P + "expert_count", U32, NX),
    (P + "expert_used_count", U32, NU),
    (P + "expert_shared_count", U32, 1),
    (P + "expert_gating_func", U32, 2),
    (P + "expert_weights_norm", BOOL, True),
    (P + "expert_weights_scale", F32V, 3.16),
    (P + "moe_latent_size", U32, LAT),
    (P + "attention.indexer.head_count", U32, IH),
    (P + "attention.indexer.key_length", U32, ID),
    (P + "attention.indexer.top_k", U32, 2048),
    (P + "attention.layer_norm_rms_epsilon", F32V, 1e-5),
    (P + "attention.layer_norm_epsilon", F32V, 1e-6),
    (P + "ssm.conv_kernel", U32, 4),
    (P + "ssm.group_count", U32, GH),
    (P + "ssm.state_size", U32, GD),
    (P + "ssm.time_step_rank", U32, GH),
    (P + "ssm.inner_size", U32, GH * GV),
    (P + "router_bias_space", STR, "score"),
    (P + "vocab_size", U32, a.vocab),
    (P + "feed_forward_length", ARR, (I32, n_ff)),
    (P + "expert_feed_forward_length", ARR, (I32, n_ffe)),
    (P + "attention.head_count_kv", ARR, (I32, n_kv)),
]


def s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def val(t, v):
    if t == U32:
        return struct.pack("<I", v)
    if t == I32:
        return struct.pack("<i", v)
    if t == F32V:
        return struct.pack("<f", v)
    if t == BOOL:
        return struct.pack("<B", 1 if v else 0)
    if t == STR:
        return s(v)
    et, items = v
    return struct.pack("<IQ", et, len(items)) + b"".join(val(et, i) for i in items)


ALIGN = 32
with open(a.out, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, t, v in kv:
        f.write(s(k) + struct.pack("<I", t) + val(t, v))
    off = 0
    for name, dims, t, _, nb in tensors:
        f.write(s(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off))
        off += (nb + ALIGN - 1) // ALIGN * ALIGN
    f.write(b"\0" * ((-f.tell()) % ALIGN))
    for name, dims, t, gen, nb in tensors:
        w = 0
        for chunk in gen():
            f.write(chunk)
            w += len(chunk)
        assert w == nb, (name, w, nb)
        f.write(b"\0" * ((-nb) % ALIGN))
print("%s: %d blocks, %d tensors, %.2f GB" % (a.out, len(blocks), len(tensors), os.path.getsize(a.out) / 1e9))
