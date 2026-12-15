// Shared pieces of the hyper-connection (hc_*), n-gram (ple_*) and step-start (step_*) kernels.
// Formulas: docs/MODEL.md 4.3-4.5. Everything here assumes wave32 (the pipelines are created with
// required subgroup size 32 and full subgroups).
//
// Row-exactness (docs/DESIGN-windows.md section 3): every function below is pure and takes only the data of ONE column; the
// kernels loop over columns with constant bounds and use one instruction sequence per column, explicit fma(), and fixed
// reduction trees (per-lane sequential sums, then subgroupAdd / xor butterflies), so the words of column c do not depend on
// COLS or on what the other columns hold.
#ifndef RUE_HC_COMMON_GLSL
#define RUE_HC_COMMON_GLSL

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
#include "rue_bda.glsl"
#include "act32.glsl"

const float HC_EPS = 9.999999974752427e-07;   // f_norm_rms_eps (float32 value of 1e-6), every norm of the model

float hc_sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float hc_silu(float x) { return x / (1.0 + exp(-x)); }
float hc_bf16(uint h) { return uintBitsToFloat(h << 16u); }          // bf16 bits (in the low 16 of h) -> float, exact
// round to nearest even to a bf16 value (what llama.cpp does to the activation of a BF16 mat-vec); inf/nan untouched
float hc_round_bf16(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uintBitsToFloat(u & 0xFFFF0000u);
}

// ---- act32 quantisation (the format and its one-value-per-lane producer helper live in act32.glsl) -----------------
// These two helpers quantise blocks whose 32 values are NOT one per lane (hc_down / hc_norm: 4 values per lane over 8 lanes;
// hc_up's lo: 8 values per lane over 4 lanes). They use act32.glsl's correctly rounded inv = 127/m and d = m/127, so q and d are
// the CPU values of act32_quantize bit for bit (given the same input floats). m = max |v| over the block, NaN counted as 0.
void hc_block_scales(float m, out float inv, out float d) {
    const bool ok = (m >= ACT32_MIN_MAXABS) && (m <= ACT32_FLT_MAX);
    const float ms = ok ? m : 1.0;
    inv = ok ? act32_inv127(ms) : 0.0;
    d = ok ? act32_div127(ms) : 0.0;
}
float hc_absnan(float v) { return isnan(v) ? 0.0 : abs(v); }
ivec4 hc_q4(vec4 v, float inv) {
    precise vec4 t = v * inv;
    return ivec4(clamp(roundEven(t), vec4(-127.0), vec4(127.0)));
}
uint hc_pack4(ivec4 q) {
    return (uint(q.x) & 255u) | ((uint(q.y) & 255u) << 8u) | ((uint(q.z) & 255u) << 16u) | ((uint(q.w) & 255u) << 24u);
}

// ---- the per-stream RMS normalisation used by hc_down's prologue and by hc_norm (identical code => identical words) ----
// A stream (2048 floats = 64 blocks of 32) is handled by TWO waves, one per half (h = 0: blocks 0..31, h = 1: blocks 32..63);
// lane l of the wave of half h OWNS block 32 h + l (8 float4 = 32 registers) and quantises it with no cross-lane traffic. For the
// sum of squares every wave also reads the OTHER half (8 more float4, transient) so that the two waves need no exchange and no
// barrier: ss = subgroupAdd(sum of half 0) + subgroupAdd(sum of half 1), the same two numbers in the same order in both waves.
// Per-half sum: four partial sums (x, y, z, w components) over the 8 float4 in order, ((s0 + s1) + (s2 + s3)).
// xn = (x * scale) * gamma with scale = 1 / sqrt(mean(x^2) + eps)   (MODEL.md section 0: y = x*scale*gamma)
// rp_own / rp_other / gp point at float4 0 of the lane's own block (and of the block at the same lane in the other half). All 24
// float4 loads are issued first so that the consumer can wait for them without waiting for loads queued behind them (the weights).
void hc_half_load(RoF4 rp_own, RoF4 rp_other, RoF4 gp_own, out vec4 xo[8], out vec4 xt[8], out vec4 go[8]) {
    [[unroll]] for (uint j = 0; j < 8u; ++j) { xo[j] = rp_own.v[j]; xt[j] = rp_other.v[j]; go[j] = gp_own.v[j]; }
}
float hc_sumsq8(in vec4 x[8]) {
    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    [[unroll]] for (uint j = 0; j < 8u; ++j) {
        s0 = fma(x[j].x, x[j].x, s0);
        s1 = fma(x[j].y, x[j].y, s1);
        s2 = fma(x[j].z, x[j].z, s2);
        s3 = fma(x[j].w, x[j].w, s3);
    }
    return (s0 + s1) + (s2 + s3);
}
void hc_half_norm(in vec4 xo[8], in vec4 xt[8], in vec4 go[8], uint h, out vec4 xn[8], out float scale) {
    const float po = hc_sumsq8(xo), pt = hc_sumsq8(xt);
    const float p0 = h == 0u ? po : pt, p1 = h == 0u ? pt : po;
    const float ss = subgroupAdd(p0) + subgroupAdd(p1);
    scale = 1.0 / sqrt(ss * (1.0 / 2048.0) + HC_EPS);
    [[unroll]] for (uint j = 0; j < 8u; ++j) xn[j] = (xo[j] * scale) * go[j];
}
// act32 of the lane's block: qw = its 8 words, d the scale, sums = the two half sums (NaN is not handled: R is finite)
void hc_block_quantise(in vec4 xn[8], out uvec4 qw[2], out float d, out ivec2 sums) {
    float m = 0.0;
    [[unroll]] for (uint j = 0; j < 8u; ++j) {
        vec4 a = abs(xn[j]);
        m = max(m, max(max(a.x, a.y), max(a.z, a.w)));
    }
    float inv;
    hc_block_scales(m, inv, d);
    int sa = 0, sb = 0;
    [[unroll]] for (uint j = 0; j < 8u; ++j) {
        ivec4 q = hc_q4(xn[j], inv);
        qw[j >> 2u][j & 3u] = hc_pack4(q);
        const int qs = q.x + q.y + q.z + q.w;
        if (j < 4u) sa += qs; else sb += qs;
    }
    sums = ivec2(sa, sb);
}

// The same xn value for ONE element (hc_up recomputes the 4 streams of its 32 columns instead of reading them back).
float hc_xn_elem(float r, float scale, float gamma) { return (r * scale) * gamma; }

#endif
