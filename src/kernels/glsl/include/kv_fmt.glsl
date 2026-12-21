// The compressed attention caches (KVF): layouts, quantisers and decoders of the formats 1 = q8, 2 = q4, 3 = nvfp4 (0 = f16: no function here). The CPU twin and the description of the layouts are
// src/kernels/support/kv_fmt.hpp (read its header). Includes kv_q8.glsl (the q8 pieces).
//
// Including shaders need what kv_q8.glsl needs (the writers are in kv_fmt_w.glsl).
// A shader that reads or writes the cache has  layout(constant_id = 16) const uint KVK = 0; (format of K)  17: KVV (format of V)  18: KROT (1: rotated K / V, see kv_fmt.hpp)  and branches on them:
// with 0 the f16 code is what it was before these files existed.
#ifndef RUE_KV_FMT_GLSL
#define RUE_KV_FMT_GLSL
#include "kv_q8.glsl"

uint kvf_blk(uint F) { return F == 1u ? 2176u : 1152u; }          // bytes of a block of 4 cells
uint kvf_vb(uint F) { return F == 1u ? 256u : 128u; }             // value bytes of a (cell, head)
uint kvf_so(uint F) { return F == 1u ? 2048u : 1024u; }           // offset of the scales in a block
uint kvf_val(uint F, uint cell, uint head) { return (cell >> 2) * kvf_blk(F) + (((cell & 3u) * 2u + head) * kvf_vb(F)); }
uint kvf_scl(uint F, uint cell, uint head) { return (cell >> 2) * kvf_blk(F) + kvf_so(F) + (((cell & 3u) * 2u + head) << 4); }

// ---- decoders ----
// UE4M3 scale byte -> f32 (llama.cpp ggml_ue4m3_to_fp32: HALF of the real value, the E2M1 integers below are doubled)
float kvf_ue4m3(uint x) {
    if (x == 0u || x == 0x7Fu) return 0.0;
    const uint e = (x >> 3) & 15u, m = x & 7u;
    const float raw = e == 0u ? float(m) * 0.001953125 : uintBitsToFloat(((e + 120u) << 23) | (m << 20));
    return raw * 0.5;
}
// the doubled E2M1 value of a nibble (llama.cpp kvalues_fp4: 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, ... -12)
int kvf_e2m1x2(uint n) {
    const int mag[8] = int[8](0, 1, 2, 3, 4, 6, 8, 12);
    const int m = mag[n & 7u];
    return (n & 8u) != 0u ? -m : m;
}
// nibble i (0..7) of a word as a signed integer value of the format F (q4: n - 8; nvfp4: the doubled E2M1 value)
float kvf_nib(uint F, uint w, uint i) {
    const uint n = (w >> (4u * i)) & 15u;
    return F == 2u ? float(int(n) - 8) : float(kvf_e2m1x2(n));
}
// the scale of a (cell, head) group as an f32 for the format F from its stored bits (q8 / q4: f16 bits; nvfp4: the UE4M3 byte)
float kvf_scale(uint F, uint sbits) { return F == 3u ? kvf_ue4m3(sbits & 255u) : kv8_scale(sbits); }
// 8 nibbles (one word) -> the integers as 4 f16 pairs (exact), for the decode kernel's score products (the scale is applied to the lane's partial sum)
uvec4 kvf_q8x(uint F, uint w) {
    return uvec4(packHalf2x16(vec2(kvf_nib(F, w, 0u), kvf_nib(F, w, 1u))), packHalf2x16(vec2(kvf_nib(F, w, 2u), kvf_nib(F, w, 3u))),
                 packHalf2x16(vec2(kvf_nib(F, w, 4u), kvf_nib(F, w, 5u))), packHalf2x16(vec2(kvf_nib(F, w, 6u), kvf_nib(F, w, 7u))));
}
// prefill (pf_attn2): value = f16(integer * d), round to nearest even in integer arithmetic (kv8_f16_rne)
uint kvf_pair(uint F, uint w, uint i, float d) { return kv8_f16_rne(kvf_nib(F, w, i) * d) | (kv8_f16_rne(kvf_nib(F, w, i + 1u) * d) << 16); }
// 8 nibbles and their scale -> 8 f16 values as the four words of an f16 cache row segment
uvec4 kvf_k8(uint F, uint w, uint sbits) {
    const float d = kvf_scale(F, sbits);
    return uvec4(kvf_pair(F, w, 0u, d), kvf_pair(F, w, 2u, d), kvf_pair(F, w, 4u, d), kvf_pair(F, w, 6u, d));
}
// 4 nibbles (the low 16 bits of a word) -> two f16 pairs
uvec2 kvf_v4(uint F, uint w, uint sbits) {
    const float d = kvf_scale(F, sbits);
    return uvec2(kvf_pair(F, w, 0u, d), kvf_pair(F, w, 2u, d));
}

#endif
