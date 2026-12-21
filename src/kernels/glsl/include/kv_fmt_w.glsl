// The writers of the compressed attention caches (kv_fmt.glsl): quantisers of the formats q4 and nvfp4. Including shaders need GL_KHR_shader_subgroup_arithmetic, _clustered and _shuffle.
#ifndef RUE_KV_FMT_W_GLSL
#define RUE_KV_FMT_W_GLSL
#include "kv_fmt.glsl"

// ---- writers: lane = the value's place in its group, every lane of the subgroup must call. Return the code (q4: 0..15, nvfp4: the E2M1 index 0..15); `sbits` = the scale word of the lane's group ----
// q4: the 32 lanes of the subgroup are one group of 32 dims (llama.cpp q4_0, see kv_fmt.hpp)
int kvf_quant_q4(float x, out uint sbits) {
    const float ax = abs(x);
    const float amax = subgroupMax(ax);
    const uint first = subgroupMin(ax == amax ? gl_SubgroupInvocationID : 0xFFFFFFFFu);
    const float mx = subgroupShuffle(x, first);
    precise float d32 = mx * -0.125;
    sbits = amax == 0.0 ? 0u : kv8_f16_rne(d32);
    const float d = float(uint16BitsToFloat16(uint16_t(sbits)));
    if (d == 0.0) return 8;
    const float r = roundEven(x / d);
    int best = 0;
    float best_err = 0.0;
    for (int c = -1; c <= 1; c++) {
        const int cand = clamp(int(r) + c, -8, 7);
        const float err = abs(fma(-float(cand), d, x));
        if (c == -1 || err < best_err) { best = cand; best_err = err; }
    }
    return best + 8;
}
// ggml_fp32_to_ue4m3 (kv_fmt.hpp f32_to_ue4m3)
uint kvf_to_ue4m3(float x) {
    if (!(x > 0.0)) return 0u;
    if (x > 448.0) x = 448.0;
    const uint bits = floatBitsToUint(x);
    const int fexp = int((bits >> 23) & 255u) - 127, fman = int((bits >> 20) & 7u);
    int ue = fexp + 7;
    if (ue <= 0) {
        int man = int(x * 512.0 + 0.5);
        if (man > 7) man = 7;
        if (man < 1) return 0u;
        return uint(man);
    }
    if (ue >= 15) return 0x7Eu;
    int um = fman + int((bits >> 19) & 1u);
    if (um > 7) {
        um = 0;
        ue++;
        if (ue >= 15) return 0x7Eu;
    }
    return uint((ue << 3) | um);
}
// nvfp4: the 16 lanes of a half-subgroup are one group of 16 dims
int kvf_quant_fp4(float x, out uint sbits) {
    const float amax = subgroupClusteredMax(abs(x), 16);
    precise float t = amax * 0.16666667163372040;
    sbits = kvf_to_ue4m3(t);
    const float d = kvf_ue4m3(sbits);
    int best = 0;
    float best_err = abs(float(kvf_e2m1x2(0u)) * d - x);
    for (uint j = 1u; j < 16u; j++) {
        const float err = abs(float(kvf_e2m1x2(j)) * d - x);
        if (err < best_err) { best = int(j); best_err = err; }
    }
    return best;
}

#endif
