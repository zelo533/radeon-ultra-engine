// act32.glsl: the GLSL side of the act32 activation format (CPU side and the format's definition: src/kernels/support/act32.hpp,
// docs/DESIGN.md section 4). Include AFTER rue_bda.glsl:
//     #extension GL_GOOGLE_include_directive : require
//     #include "rue_bda.glsl"
//     #include "act32.glsl"
// The include turns on GL_KHR_shader_subgroup_{basic,arithmetic,clustered} and the 8-bit dot product extension.
//
// ======================================================================================================================
// 0. THE FORMAT AND ITS LAYOUT IN MEMORY (consumers and producers: read this first)
// ======================================================================================================================
// A vector of N floats (N a multiple of 32; the pair loads below need N % 64 == 0, true for every K of this model) is three
// arrays, in three separate buffers or three sub-allocations (each is 256-byte aligned):
//     int8  q[N]       byte i = quantised value of element i
//     float d[N/32]    one scale per block of 32 elements (block b = elements 32b .. 32b+31)
//     int32 s[N/16]    s[2b] = sum of q over elements 32b .. 32b+15, s[2b+1] = sum over 32b+16 .. 32b+31
// element value ~ q[i] * d[i/32]. Zero block (all inputs zero, or non-finite / tiny, see 2): d = 0, q = 0, s = 0.
//
// MULTI-COLUMN (verification windows: COLS vectors of the same N, COLS <= 8): COLUMN-MAJOR, the columns are simply
// concatenated per array, with stride N in elements of that array:
//     q of column c at BYTE offset c*N        (a multiple of 32: 16-byte aligned for RoV4 loads)
//     d of column c at FLOAT offset c*(N/32)  (byte offset c*N/8,  a multiple of 8  when N % 64 == 0)
//     s of column c at INT offset   c*(N/16)  (byte offset c*N/4,  a multiple of 16 when N % 64 == 0)
// Consequently the flat block index fb = c*(N/32) + b addresses everything: q bytes 32*fb.., d[fb], s[2*fb], s[2*fb+1]. A
// producer that writes "block fb" therefore needs no notion of columns: it writes the concatenation of its columns. COLS = 1
// is the same layout. The words of a column never depend on COLS or on what the other columns hold (see 2: one helper).
// In LDS a consumer stages the same three arrays with the same offsets (uvec4 shq[COLS*N/16], float shd[COLS*N/32],
// ivec2 shs[COLS*N/32]): copy 16-byte q words, d floats and s pairs lane by lane, nothing is converted.
//
// ======================================================================================================================
// 1. CONSUMERS: how one lane loads one block (or a block pair) in the cheapest way
// ======================================================================================================================
// One lane normally owns whole blocks of 32 activations (the weights of a 32-wide sub-block are dotted with exactly one
// act32 block). The cheapest load is:
//     q  : two 128-bit loads (global_load_b128 x 2) = 32 bytes = 8 words of 4 packed int8, ready for dot8 / dotPacked4x8
//     d  : one 32-bit load            s : one 64-bit load (s0, s1 of the block)
// For a block PAIR (even block index; pairs are the unit of the 34-byte Q8_0 and of most K-quant tiles): q 4 x b128 (64 B),
// d one b64, s one b128, i.e. 6 loads for 2 blocks. Use these helpers (they form the three addresses ONCE and read at
// constant indices, the rule of rue_bda.glsl; pass the 64-bit base addresses of the three arrays, e.g. uint64_t(pc.aq)):
//
//     uvec4 q0, q1; float dv; ivec2 sv;
//     act32_load_block(uint64_t(pc.aq), uint64_t(pc.ad), uint64_t(pc.as_), N, col, blk, q0, q1, dv, sv);
//     // q0.x = bytes 0..3 of the block (element 32*blk + 0 in the LOW byte), ... q1.w = bytes 28..31
//     int a = 0;                                           // int dot over the first half (elements 0..15) with weight words w0..w3:
//     a = dotPacked4x8AccSatEXT(int(w0), int(q0.x), a);    //   = one v_dot4_i32_iu8; four of them cover 16 elements
//     ... w1,q0.y; w2,q0.z; w3,q0.w;                       // q1 covers elements 16..31 (second half: s1, per-16 scales of Q6_K)
//     // exact in any order: |sum| <= 32*127*128 never saturates; the float part: acc += wscale * dv * float(a)
//     // K-quant min terms: wmin * dv * float(sv.x + sv.y) per 32, or sv.x / sv.y per 16 (Q6_K).
//
// 4-bit and other unsigned weight nibbles: the decoder produces them as packed bytes; the K-quant "min" correction uses sv
// (that is why the sums are stored), so the dot with the act32 words is always the signed int8 one shown above.
//
// Block-pair form:   uvec4 q0, q1, q2, q3; vec2 dv; ivec4 sv;     // blocks blk, blk+1 (blk even)
//     act32_load_pair(uint64_t(pc.aq), uint64_t(pc.ad), uint64_t(pc.as_), N, col, blk, q0, q1, q2, q3, dv, sv);
//     // block blk: q0,q1 / dv.x / sv.xy;  block blk+1: q2,q3 / dv.y / sv.zw
//
// ======================================================================================================================
// 2. PRODUCERS: act32_block() = THE quantiser. Every kernel that produces act32 uses this one helper (row-exactness).
// ======================================================================================================================
// Contract: the 32 values of a block are held ONE PER LANE in 32 consecutive lanes of a subgroup (lane = gl_SubgroupInvocation
// ID & 31, element order = lane order; all 32 lanes execute the call, no divergence). In wave64 the second half of the
// subgroup (lanes 32..63) is a SECOND, independent block: the same call quantises both (all reductions are clustered by 32).
// Exact sequence of operations (nothing is declared `precise`, see the note at the fma helpers; every division is expanded):
//     a      = isnan(v) ? 0 : |v|                       NaN counts as 0 in the maximum and gets q = 0
//     m      = max over the 32 lanes of a               (a max is order independent)
//     ok     = (m >= 2^-118) && (m <= FLT_MAX)          else the block is the ZERO BLOCK (d = 0, q = 0, s = 0): all-zero input,
//                                                       any +-Inf in the block, or maxabs so small that denormal inputs (which the GPU flushes) could change q, 2^-118 = 3.0e-36
//                                                       (the CPU reference act32_quantize differs only in these cases; for every other block the result is BIT-IDENTICAL to it, measured)
//     inv    = 127 / m      correctly rounded (expanded Newton-Markstein, 2 fma refinements of v_rcp_f32; m > 2^100 is scaled by
//                           2^-64 first because rcp of huge values is denormal); equals the IEEE quotient the CPU computes
//     d      = m / 127      correctly rounded (q = m*fl(1/127); r = fma(-127,q,m); d = fma(r, fl(1/127), q))
//     t      = v * inv                                  one IEEE multiply (NaN -> 0 first)
//     q      = clamp(roundEven(t), -127, 127)           v_rndne_f32 then v_med3_f32; the clamp never fires for finite inputs
//     word   = four q bytes of lanes 4k..4k+3 (lane 4k in the LOW byte), by clustered OR over 4 lanes
//     s      = clustered integer add of q over 16 lanes (two sums per block)
// Results per lane (struct Act32Out): word (the same in the four lanes of a cluster of 4), d (same in the 32 lanes of the
// block), s (same in the 16 lanes of a half). Store with act32_store() (global memory) or, for LDS, see act32_store_shared().
// Cost (ISA of act32_epi, RADV 26.3.1): about 60 VALU instructions per lane (10 of them DPP) plus the exec-mask handling of the three stores, no memory traffic, one subgroup-wide max (clustered 32), one clustered add (16), one clustered
// or (4): all DPP / permlane, no LDS, no barrier. Inputs that are DENORMAL floats are flushed
// to zero by the GPU's multiply (the 2^-118 floor makes that harmless). A NaN INPUT lane quantises to q = 0.
//
// Store variants:
//   act32_store(o, uint64_t(pc.oq), uint64_t(pc.od), uint64_t(pc.os), fb)     fb = flat block index of THIS LANE's block
//       one store instruction per array: 8 lanes write the 8 words of the block (32 B contiguous, coalesced), lane 0 writes d,
//       lanes 0 and 16 write s0, s1.
//   (a 128-bit-per-lane store is not provided: gathering 16 bytes into one lane costs 3 shuffles and a 32 B line is written whole anyway)
//   LDS destination (prologues quantise into LDS): arrays  shared uint shq[8*NB]; shared float shd[NB]; shared int shs[2*NB];
//       Act32Out o = act32_block(v);   ACT32_STORE_SHARED(o, shq, shd, shs, lb);   // lb = local block index of this lane
//       (same element layout as the global arrays: shq holds the q bytes as words, shs the pairs s0, s1)
//   Values collected in shared memory first (32*B floats by the workgroup, then ONE WAVE finalises each block after barrier()):
//       shared float shv[32 * B];  ... shv[...] = value; barrier();
//       Act32Out o = ACT32_BLOCK_FROM_SHARED(shv, local_block_index);   // wave w takes block (w*WAVE/32 + lane/32)
//   (a function cannot take a shared array as a parameter in GLSL; hence the macro).

#ifndef RUE_ACT32_GLSL
#define RUE_ACT32_GLSL

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_integer_dot_product : require

// ---- consumer side -----------------------------------------------------------------------------------------------------

void act32_load_block(uint64_t aq, uint64_t ad, uint64_t as_, uint n, uint col, uint blk,
                      out uvec4 q0, out uvec4 q1, out float dv, out ivec2 sv) {
    RoV4 qp = RUE_PTR(RoV4, aq, col * n + blk * 32u);                  // bytes: column c at c*N, block b at 32*b
    q0 = qp.v[0];
    q1 = qp.v[1];
    RoF32 dp = RUE_PTR(RoF32, ad, (col * (n >> 5) + blk) * 4u);
    dv = dp.v[0];
    RoU32x2 sp = RUE_PTR(RoU32x2, as_, (col * (n >> 4) + blk * 2u) * 4u);   // 8-byte aligned: (s0, s1) of the block
    sv = ivec2(sp.v[0]);
}

// blk must be even; n % 64 == 0.
void act32_load_pair(uint64_t aq, uint64_t ad, uint64_t as_, uint n, uint col, uint blk,
                     out uvec4 q0, out uvec4 q1, out uvec4 q2, out uvec4 q3, out vec2 dv, out ivec4 sv) {
    RoV4 qp = RUE_PTR(RoV4, aq, col * n + blk * 32u);
    q0 = qp.v[0];
    q1 = qp.v[1];
    q2 = qp.v[2];
    q3 = qp.v[3];
    RoU32x2 dp = RUE_PTR(RoU32x2, ad, (col * (n >> 5) + blk) * 4u);   // 8-byte aligned when blk is even
    uvec2 dd = dp.v[0];
    dv = vec2(uintBitsToFloat(dd.x), uintBitsToFloat(dd.y));
    RoV4 sp = RUE_PTR(RoV4, as_, (col * (n >> 4) + blk * 2u) * 4u);   // 16-byte aligned when blk is even
    sv = ivec4(sp.v[0]);
}

// ---- producer side -----------------------------------------------------------------------------------------------------

const float ACT32_FLT_MAX = 3.4028234663852886e38;
const float ACT32_MIN_MAXABS = uintBitsToFloat(0x04800000u);      // 2^-118: below it d = maxabs/127 gets close to denormal and denormal inputs could matter
const float ACT32_BIG = uintBitsToFloat(0x71800000u);            // 2^100: above it 1/m is scaled to stay normal
const float ACT32_SCALE_DOWN = uintBitsToFloat(0x1F800000u);     // 2^-64
const float ACT32_SMALL = uintBitsToFloat(0x17800000u);         // 2^-80: below it act32_div127 scales up by 2^64
const float ACT32_SCALE_UP = uintBitsToFloat(0x5F800000u);       // 2^64
const float ACT32_R127 = uintBitsToFloat(0x3C010204u);          // float(1/127), correctly rounded (0x3C010204)

// IMPORTANT (measured on RADV 26.3.1, NIR and ISA read): RADV lowers fma() to a multiply and an add in NIR and ACO fuses them back
// into v_fma_f32 ONLY when the instructions are not "exact". GLSL `precise` propagates backwards to every operation that contributes
// to a precise value, so ONE precise variable that depends on the helpers below turns every fma in them into an UNFUSED multiply +
// add (two roundings: d and inv are then off by an ulp now and then). Therefore nothing in this file is declared `precise`: all the
// steps that must not be reassociated are single fma / multiply operations whose operands are not constants that could be folded
// together, and the test is bit comparison with the CPU quantiser (rue-kbench parity act32_pack: every q byte and d word identical on
// 2*10^7 random / adversarial values). Do NOT add `precise` to anything that feeds act32_block(), and do not "simplify" the
// correction steps (the NIR optimiser reassociates q + rem*r into r*(254 - mm*q), which rounds differently: hence rem * r0).

// m / 127, correctly rounded for normal results (single rounding via fma; the sequence was checked on the CPU against m / 127.0f for
// every float in [2^-118, FLT_MAX]). Small m is scaled up by 2^64 first: the correction term r would otherwise be denormal, and the
// GPU flushes denormal results to zero (measured: one ulp error in d for m < 2^-100 without the scaling).
float act32_div127(float m) {
    precise float up = (m < ACT32_SMALL) ? ACT32_SCALE_UP : 1.0;
    precise float down = (m < ACT32_SMALL) ? ACT32_SCALE_DOWN : 1.0;
    precise float mm = m * up;                                  // exact (power of two)
    precise float q = mm * ACT32_R127;
    precise float r = fma(-127.0, q, mm);
    precise float d = fma(r, ACT32_R127, q);
    return d * down;                                            // exact: the result is a normal number
}

// 127 / m, correctly rounded for m in [2^-118, FLT_MAX].
float act32_inv127(float m) {
    float sc = (m > ACT32_BIG) ? ACT32_SCALE_DOWN : 1.0;
    float mm = m * sc;                                  // exact (power of two)
    float r0 = 1.0 / mm;                                        // v_rcp_f32, about 1 ulp
    float e = fma(-mm, r0, 1.0);
    float r = fma(e, r0, r0);                                   // reciprocal to within an ulp, usually exact
    float q = 127.0 * r;
    float rem = fma(-mm, q, 127.0);
    float inv = fma(rem, r0, q);                                // r0, not r: with r the compiler rewrites q + rem*r as r*(254 - mm*q)
    return inv * sc;                                            // exact: the result is a normal number
}

struct Act32Out {
    uint word;    // four q bytes of lanes (L & ~3) .. (L | 3); only the lanes with (L & 3) == 0 store it
    float d;
    int s;        // sum of q over this lane's half block (16 lanes)
};

// One block (or two in wave64) per call; see the contract above.
Act32Out act32_block(float v) {
    const uint L = gl_SubgroupInvocationID & 31u;
    const bool nan = isnan(v);
    float a = nan ? 0.0 : abs(v);
    float m = subgroupClusteredMax(a, 32);
    const bool ok = (m >= ACT32_MIN_MAXABS) && (m <= ACT32_FLT_MAX);
    const float ms = ok ? m : 1.0;                              // keep the expanded divisions on harmless numbers
    float inv = act32_inv127(ms);
    float d = act32_div127(ms);
    float vv = nan ? 0.0 : v;
    float t = vv * inv;
    float r = clamp(roundEven(t), -127.0, 127.0);
    const int q = ok ? int(r) : 0;
    Act32Out o;
    o.word = subgroupClusteredOr((uint(q) & 255u) << (8u * (L & 3u)), 4);
    o.s = subgroupClusteredAdd(q, 16);
    o.d = ok ? d : 0.0;
    return o;
}

// Global-memory store. fb = flat block index of this lane's block (wave64: differs between the two halves).
void act32_store(Act32Out o, uint64_t oq, uint64_t od, uint64_t os, uint fb) {
    const uint L = gl_SubgroupInvocationID & 31u;
    if ((L & 3u) == 0u) RUE_PTR(RwU32, oq, fb * 32u + (L & 28u)).v[0] = o.word;
    if (L == 0u) RUE_PTR(RwF32, od, fb * 4u).v[0] = o.d;
    if ((L & 15u) == 0u) RUE_PTR(RwI32, os, fb * 8u + (L >> 4) * 4u).v[0] = o.s;
}

#define ACT32_STORE_SHARED(o, shq, shd, shs, lb)                                                             \
    {                                                                                                         \
        const uint L_ = gl_SubgroupInvocationID & 31u;                                                        \
        if ((L_ & 3u) == 0u) (shq)[(lb) * 8u + (L_ >> 2)] = (o).word;                                         \
        if (L_ == 0u) (shd)[lb] = (o).d;                                                                      \
        if ((L_ & 15u) == 0u) (shs)[(lb) * 2u + (L_ >> 4)] = (o).s;                                           \
    }

// Values collected in shared memory (float sh[32 * B]), finalised by one wave per block after a barrier().
#define ACT32_BLOCK_FROM_SHARED(sh, local_block) act32_block((sh)[(local_block) * 32u + (gl_SubgroupInvocationID & 31u)])

#endif
