// The 8-bit attention cache (KV8): layout, quantiser and dequantiser. The CPU twin and the layout description are src/kernels/support/kv_q8.hpp (read its header).
//
// Including shaders need: rue_bda.glsl, GL_EXT_shader_explicit_arithmetic_types_float16, GL_KHR_shader_subgroup_arithmetic (writers).
// A shader that reads or writes the cache has `layout(constant_id = 16) const uint KVQ8 = 0;` and branches on it: with 0 the f16 code is what it was before this file existed.
#ifndef RUE_KV_Q8_GLSL
#define RUE_KV_Q8_GLSL

// byte offset (from the start of the layer's K or V array) of the 256 int8 values / the 8 f16 scales of (cell, kv head)
uint kv8_val(uint cell, uint head) { return (cell >> 2) * 2176u + (((cell & 3u) * 2u + head) << 8); }
uint kv8_scl(uint cell, uint head) { return (cell >> 2) * 2176u + 2048u + (((cell & 3u) * 2u + head) << 4); }

// ---- readers ----
// the scale as an f32 (exact: unpackHalf2x16 of an f16 is exact)
float kv8_scale(uint sbits) { return unpackHalf2x16(sbits & 0xFFFFu).x; }
// signed byte `i` (0..3) of a word
float kv8_q(uint w, int i) { return float(bitfieldExtract(int(w), 8 * i, 8)); }
//   decode (attn_part): value = q * d in f32 (exact: 7 x 11 bits), never rounded to f16; the kernel keeps q (an integer, exact in f16 and f32) apart from the scale.
//   prefill (pf_attn2): value = f16(q * d), round to nearest even, the f16 operand of the matrix cores. kv8_f16_rne below does the rounding in integer arithmetic so that the result never
//   depends on the rounding mode of the hardware conversions.
uint kv8_f16_rne(float f);
uint kv8_pair(uint w, int sh, float d) { return kv8_f16_rne(kv8_q(w, sh >> 3) * d) | (kv8_f16_rne(kv8_q(w, (sh >> 3) + 1) * d) << 16); }
// 8 int8 values (two words) and their scale -> 8 f16 values as the four words of an f16 cache row segment
uvec4 kv8_k8(uvec2 q, uint sbits) {
    const float d = kv8_scale(sbits);
    return uvec4(kv8_pair(q.x, 0, d), kv8_pair(q.x, 16, d), kv8_pair(q.y, 0, d), kv8_pair(q.y, 16, d));
}
// 4 int8 values (one word) -> two f16 pairs
uvec2 kv8_v4(uint q, uint sbits) {
    const float d = kv8_scale(sbits);
    return uvec2(kv8_pair(q, 0, d), kv8_pair(q, 16, d));
}
// the integers of 2 / 8 int8 values as f16 pairs (exact), for the decode kernel's score products (the scale is applied to the lane's partial sum)
uint kv8_qpair(uint w, int i) { return packHalf2x16(vec2(kv8_q(w, i), kv8_q(w, i + 1))); }
uvec4 kv8_q8(uvec2 q) { return uvec4(kv8_qpair(q.x, 0), kv8_qpair(q.x, 2), kv8_qpair(q.y, 0), kv8_qpair(q.y, 2)); }

// f32 -> f16 bits, round to nearest even, written out in integer arithmetic so that the result never depends on the rounding mode the hardware conversion uses
// (the same function as kernels/kernel.cpp f32_to_f16 for finite values)
uint kv8_f16_rne(float f) {
    const uint u = floatBitsToUint(f);
    const uint s = (u >> 16) & 0x8000u, a = u & 0x7FFFFFFFu;
    if (a >= 0x38800000u) {                                  // |f| >= 2^-14: a normal f16 (or overflow)
        const uint r = (a + 0xFFFu + ((a >> 13) & 1u) - 0x38000000u) >> 13;
        return s | min(r, 0x7C00u);
    }
    return s | uint(roundEven(uintBitsToFloat(a) * 16777216.0));   // subnormal range: a multiple of 2^-24, rounded to an integer
}

// ---- writer: the 32 lanes of the subgroup hold the 32 values of one group (one value per lane); every lane of the subgroup must call it.
// Returns this lane's int8 value; `sbits` = the scale word (the same in all lanes). Scale and rounding exactly as kv_q8.hpp quant_group.
int kv8_quant(float x, out uint sbits) {
    const float amax = subgroupMax(abs(x));
    precise float d32 = amax * uintBitsToFloat(0x3C010204u);
    sbits = kv8_f16_rne(d32);
    const float d = float(uint16BitsToFloat16(uint16_t(sbits)));
    if (d == 0.0) return 0;
    const float r = roundEven(x / d);          // the division need not be exact: the candidates below make the choice exact
    int best = 0;
    float best_err = 0.0;
    for (int c = -1; c <= 1; c++) {
        const int cand = clamp(int(r) + c, -127, 127);
        const float err = abs(fma(-float(cand), d, x));
        if (c == -1 || err < best_err) { best = cand; best_err = err; }
    }
    return best;
}

#endif
