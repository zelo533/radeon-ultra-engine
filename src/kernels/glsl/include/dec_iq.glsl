// dec_iq.glsl: GPU decoders of the i-quant weight formats, integer path (docs/DESIGN.md 3.2-3.5).
//
//
// Include after #define IQ_T <type id>. Needs rue_bda.glsl and GL_EXT_control_flow_attributes. Experiment switches (M1):
//   IQ_TBL_LDS    codebooks copied to shared memory by iq_tbl_init() instead of read from shader constant data
//   IQ_SIGN_TBL   sign application by a 16-entry mask table (shared memory when IQ_TBL_LDS, else constant data) instead of arithmetic (3 ops per 4 weights)
//   IQ_SIGN8      (with IQ_TBL_LDS, not IQ1_M / IQ4_XS) iq_decode() only: the signs of 8 weights at a time from a shared-memory table of two masks, indexed by the sign byte (IQ3_S, IQ2_S) or
//                 by the 7-bit sign code (the parity bit is in the table). IQ3_S magnitudes are odd, so -m = m ^ 0xFE: one xor per 4 weights and no add. The same integers.
// PITFALL (measured, 200-300x slower): a constant array indexed by a lane-varying value INSIDE A LOOP THAT IS NOT UNROLLED is copied to scratch
// memory per invocation by the compiler. Kernels with such loops (moe_gu pipe=1) must use the shared-memory codebook (IQ_TBL_LDS).
//   IQ_TBL_NONE   CONTROL: no table look-ups at all (arithmetic stand-ins, WRONG numbers) = the arithmetic-only upper bound
//   IQ_NODEC      CONTROL: no decoding at all, every loaded word is xor-ed into the "sum" (WRONG numbers) = loads + kernel skeleton only
//
//   type ids   IQ_IQ3S 0, IQ_IQ4XS 1, IQ_IQ3XXS 2, IQ_IQ2S 3, IQ_IQ2XS 4, IQ_IQ2XXS 5, IQ_IQ1M 6
//
// One lane of a wave32 owns one 32-weight sub-block of a 32-sub-block TILE (docs/DESIGN.md 3.1; the byte layout of every
// tile is in src/quant/ltl_iq.cpp, IQ1_M keeps the GGUF layout, a tile is then 4 consecutive 56-byte blocks).
//
//   IqRaw r = iq_load(tile_address, lane);                  // loads only; issue many of these before decoding any
//   int   s = iq_isum(r, lane, a0, a1);                     // scaled integer dot of the 32 weights with an act32 block
//   float f = iq_dscale(r);                                 // float scale of the sub-block: term = float(s) * (f * act_d)
//   acc = fma(float(s), f * act_d, acc);                    // THE canonical accumulation of every kernel of this family
//
// a0 = words 0..3, a1 = words 4..7 of the act32 block's 32 int8 values (4 per uint, element 0 in the low byte).
// s is the sum over the sub-block of (integer weight) * (act q) times the integer sub-block scale(s), so it is exact in
// any order. Integer weights: IQ4_XS = kvalues_iq4nl; IQ3_S/IQ3_XXS/IQ2_*: signed grid magnitudes; IQ1_M: 8 * grid +- 1
// (the +-1/8 delta is folded into the integer, 1/8 sits in the float scale).
//
// Float scale (exactly the ggml arithmetic, only factored): IQ4_XS d; IQ3_S d; IQ3_XXS d/4; IQ2_XXS/XS/S d/8; IQ1_M d/8.
#ifndef DEC_IQ_GLSL
#define DEC_IQ_GLSL

#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require
#include "rue_bda.glsl"

#define IQ_IQ3S 0
#define IQ_IQ4XS 1
#define IQ_IQ3XXS 2
#define IQ_IQ2S 3
#define IQ_IQ2XS 4
#define IQ_IQ2XXS 5
#define IQ_IQ1M 6
#define IQ_IQ3SX 7   // CONTROL (M1 iv): IQ3_S expanded losslessly to 4-bit nibbles (2q - 15 = the signed odd magnitude), 134 B per 256 weights

#ifndef IQ_T
#error "dec_iq.glsl: define IQ_T (0..6) before including"
#endif

#if IQ_T == IQ_IQ3S
#define NEED_IQ3S_GRID
const uint IQ_TILE_BYTES = 440u;
#elif IQ_T == IQ_IQ4XS
#define NEED_IQ4_PAIR
const uint IQ_TILE_BYTES = 544u;
#elif IQ_T == IQ_IQ3XXS
#define NEED_IQ3XXS_GRID
const uint IQ_TILE_BYTES = 392u;
#elif IQ_T == IQ_IQ2S
#define NEED_IQ2S_GRID
const uint IQ_TILE_BYTES = 328u;
#elif IQ_T == IQ_IQ2XS
#define NEED_IQ2XS_GRID
const uint IQ_TILE_BYTES = 296u;
#elif IQ_T == IQ_IQ2XXS
#define NEED_IQ2XXS_GRID
const uint IQ_TILE_BYTES = 264u;
#elif IQ_T == IQ_IQ3SX
const uint IQ_TILE_BYTES = 536u;
#else
#define NEED_IQ1S_GRID
const uint IQ_TILE_BYTES = 224u;
#endif
#include "dec_iq_tables.glsl"

// ---- codebook access: shader constant data (default) or a shared-memory copy (IQ_TBL_LDS) ------------------------------
#if IQ_T == IQ_IQ3S || IQ_T == IQ_IQ3XXS || IQ_T == IQ_IQ4XS
#define IQ_TBL32
#if IQ_T == IQ_IQ3S
#define IQ_TBL32_N 512u
#define IQ_TBL32_SRC IQ3S_GRID
#elif IQ_T == IQ_IQ3XXS
#define IQ_TBL32_N 256u
#define IQ_TBL32_SRC IQ3XXS_GRID
#else
#define IQ_TBL32_N 256u
#define IQ_TBL32_SRC IQ4_PAIR
#endif
#elif IQ_T != IQ_IQ3SX
#define IQ_TBL64
#if IQ_T == IQ_IQ2XXS
#define IQ_TBL64_N 256u
#define IQ_TBL64_SRC IQ2XXS_GRID
#elif IQ_T == IQ_IQ2XS
#define IQ_TBL64_N 512u
#define IQ_TBL64_SRC IQ2XS_GRID
#elif IQ_T == IQ_IQ1M
#define IQ_TBL64_N 2048u            // window mode (win): the IQ1_M grid in shared memory too (16 KB); a constant table indexed by a lane-varying value in the multi-column loops is copied to scratch
#define IQ_TBL64_SRC IQ1S_GRID
#else
#define IQ_TBL64_N 1024u
#define IQ_TBL64_SRC IQ2S_GRID
#endif
#endif

#if defined(IQ_SIGN8) && !(defined(IQ_TBL_LDS) && IQ_T != IQ_IQ1M && IQ_T != IQ_IQ4XS && IQ_T != IQ_IQ3SX)
#error "IQ_SIGN8 needs IQ_TBL_LDS and a type with separate signs"
#endif
#ifdef IQ_SIGN8
#if IQ_T == IQ_IQ3S || IQ_T == IQ_IQ2S
#define IQ_SIGN8_N 256u    // the index is the sign byte itself
#else
#define IQ_SIGN8_7
#define IQ_SIGN8_N 128u    // the index is the 7-bit code; bit 7 = its parity
#endif
shared uvec2 iq_lds_sign8[IQ_SIGN8_N];
uint iq_sign8_mask(uint bits4) {   // four sign bits -> the byte mask that iq_neg() applies
    const uint b = (bits4 * 0x00204081u) & 0x01010101u;
#if IQ_T == IQ_IQ3S
    return b * 0xFEu;
#else
    return b * 0xFFu;
#endif
}
uint iq_neg(uint m, uint k) {
#if IQ_T == IQ_IQ3S
    return m ^ k;                          // m odd: -m = ~m + 1 = m ^ 0xFE (no carry leaves the lowest bit)
#else
    return (m ^ k) + (k & 0x01010101u);
#endif
}
#endif

#ifdef IQ_TBL_LDS
#ifdef IQ_SIGN_TBL
shared uint iq_lds_sign[16];
#endif
#ifdef IQ_TBL32
shared uint iq_lds32[IQ_TBL32_N];
#endif
#ifdef IQ_TBL64
shared uvec2 iq_lds64[IQ_TBL64_N];
#endif
#endif

// Copies the codebook into shared memory (no-op in constant mode). The caller puts a barrier() after it.
#ifdef IQ_SIGN_TBL
const uint IQ_SIGNMASK[16] = uint[16](0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu, 0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
                                      0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu, 0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu);
#endif
void iq_tbl_init(uint tid, uint nthreads) {
#if defined(IQ_TBL_LDS) && defined(IQ_SIGN_TBL)
    if (tid < 16u) iq_lds_sign[tid] = IQ_SIGNMASK[tid];
#endif
#ifdef IQ_SIGN8
    for (uint i = tid; i < IQ_SIGN8_N; i += nthreads) {
#ifndef IQ_SIGN8_7
        const uint sb = i;
#else
        const uint sb = i | ((bitCount(i) & 1u) << 7);
#endif
        iq_lds_sign8[i] = uvec2(iq_sign8_mask(sb & 15u), iq_sign8_mask(sb >> 4));
    }
#endif
#ifdef IQ_TBL_LDS
#ifdef IQ_TBL32
    for (uint i = tid; i < IQ_TBL32_N; i += nthreads) iq_lds32[i] = IQ_TBL32_SRC[i];
#endif
#ifdef IQ_TBL64
    for (uint i = tid; i < IQ_TBL64_N; i += nthreads) iq_lds64[i] = IQ_TBL64_SRC[i];
#endif
#endif
}

// Two-phase copy for a workgroup of exactly 128 threads (the table sizes divide by 128; callers check the size): iq_tbl_fetch() requests the table words into registers, iq_tbl_put()
// stores them to shared memory (the caller puts a barrier() behind it). Between the two the kernel issues its own loads: the table words arrive in the same round trip as those loads, and
// the wait of the store covers the older loads only (the memory counter returns loads in order). iq_tbl_init() is the one-phase form.
#ifdef IQ_TBL_LDS
#ifdef IQ_TBL32
uint iq_tv32[IQ_TBL32_N / 128u];
#endif
#ifdef IQ_TBL64
uvec2 iq_tv64[IQ_TBL64_N / 128u];
#endif
#ifdef IQ_SIGN_TBL
uint iq_tvs = 0u;
#endif
#endif
void iq_tbl_fetch(uint tid) {
#if defined(IQ_TBL_LDS) && defined(IQ_SIGN_TBL)
    if (tid < 16u) iq_tvs = IQ_SIGNMASK[tid];
#endif
#ifdef IQ_TBL_LDS
#ifdef IQ_TBL32
    [[unroll]] for (uint k = 0u; k < IQ_TBL32_N / 128u; k++) iq_tv32[k] = IQ_TBL32_SRC[tid + k * 128u];
#endif
#ifdef IQ_TBL64
    [[unroll]] for (uint k = 0u; k < IQ_TBL64_N / 128u; k++) iq_tv64[k] = IQ_TBL64_SRC[tid + k * 128u];
#endif
#endif
}
void iq_tbl_put(uint tid) {
#if defined(IQ_TBL_LDS) && defined(IQ_SIGN_TBL)
    if (tid < 16u) iq_lds_sign[tid] = iq_tvs;
#endif
#ifdef IQ_TBL_LDS
#ifdef IQ_TBL32
    [[unroll]] for (uint k = 0u; k < IQ_TBL32_N / 128u; k++) iq_lds32[tid + k * 128u] = iq_tv32[k];
#endif
#ifdef IQ_TBL64
    [[unroll]] for (uint k = 0u; k < IQ_TBL64_N / 128u; k++) iq_lds64[tid + k * 128u] = iq_tv64[k];
#endif
#endif
}

#ifdef IQ_TBL32
uint iq_t32(uint i) {
#if defined(IQ_TBL_NONE)
    return 0x01010101u | ((i * 0x01010101u) & 0x0E0E0E0Eu);
#elif defined(IQ_TBL_LDS)
    return iq_lds32[i];
#else
    return IQ_TBL32_SRC[i];
#endif
}
#endif
#ifdef IQ_TBL64
uvec2 iq_t64(uint i) {
#if defined(IQ_TBL_NONE)
    return uvec2(0x08080808u | ((i * 0x01010101u) & 0x30303030u), 0x08080808u | ((i * 0x02010201u) & 0x30303030u));
#elif defined(IQ_TBL_LDS)
    return iq_lds64[i];
#else
    return IQ_TBL64_SRC[i];
#endif
}
#endif

// ---- raw sub-block record ----------------------------------------------------------------------------------------------
struct IqRaw {
    uvec4 q;   // main plane words of the lane
    uvec4 m;   // meta words (type specific, see iq_load)
};

uint iq_dot8(uint a, uint b, int acc) { return uint(dotPacked4x8AccSatEXT(int(a), int(b), acc)); }
int iq_dot(uint a, uint b, int acc) { return dotPacked4x8AccSatEXT(int(a), int(b), acc); }

// Four sign bits (bit j negates byte j) applied to four packed magnitudes (every magnitude >= 1 and <= 127).
uint iq_sgn(uint m, uint bits4) {
#ifdef IQ_SIGN_TBL
#ifdef IQ_TBL_LDS
    uint k = iq_lds_sign[bits4];
#else
    uint k = IQ_SIGNMASK[bits4];
#endif
    return (m ^ k) + (k & 0x01010101u);
#else
    uint s = (bits4 * 0x00204081u) & 0x01010101u;   // bit j of bits4 -> bit 0 of byte j
    return (m ^ (s * 255u)) + s;                    // byte j: ~m + 1 = -m when s = 1
#endif
}
// 7-bit sign code -> sign byte (bit 7 = parity of the other seven: ksigns_iq2xs)
uint iq_sgn7(uint c7) { return c7 | ((bitCount(c7) & 1u) << 7); }

uint iq_aw(uvec4 a0, uvec4 a1, uint i) { return i < 4u ? a0[i & 3u] : a1[i & 3u]; }

#if IQ_T == IQ_IQ3S
// tile: qs 0:256 (8 B/lane), signs 256:128, d 384:8, qh 392:32, scales 424:16
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, tile, lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, tile, 256u + lane * 4u);
    RoU16 pd = RUE_PTR(RoU16, tile, 384u + (lane >> 3) * 2u);
    RoU8 ph = RUE_PTR(RoU8, tile, 392u + lane);
    RoU8 pc = RUE_PTR(RoU8, tile, 424u + (lane >> 3) * 4u + ((lane & 7u) >> 1));
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, ps.v[0], 0u);
    r.m = uvec4(uint(ph.v[0]), uint(pc.v[0]), uint(pd.v[0]), 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.z).x; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int acc = 0;
    const uint qh = r.m.x;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint wd = l < 2u ? r.q.x : r.q.y;
        uint sh = 16u * (l & 1u);
        uint i0 = ((wd >> sh) & 255u) | ((qh << (8u - 2u * l)) & 256u);
        uint i1 = ((wd >> (sh + 8u)) & 255u) | ((qh << (7u - 2u * l)) & 256u);
        uint sb = (r.q.z >> (8u * l)) & 255u;
        uint w0 = iq_sgn(iq_t32(i0), sb & 15u);
        uint w1 = iq_sgn(iq_t32(i1), sb >> 4);
        acc = iq_dot(w0, iq_aw(a0, a1, 2u * l), acc);
        acc = iq_dot(w1, iq_aw(a0, a1, 2u * l + 1u), acc);
    }
    uint n = (r.m.y >> (4u * (lane & 1u))) & 15u;
    return acc * int(1u + 2u * n);
}

#elif IQ_T == IQ_IQ4XS
// tile: qs 0:512 (16 B/lane), d 512:8, scales_h 520:8, scales_l 528:16
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoV4 pq = RUE_PTR(RoV4, tile, lane * 16u);
    RoU16 pd = RUE_PTR(RoU16, tile, 512u + (lane >> 3) * 2u);
    RoU16 ph = RUE_PTR(RoU16, tile, 520u + (lane >> 3) * 2u);
    RoU8 pl = RUE_PTR(RoU8, tile, 528u + (lane >> 3) * 4u + ((lane & 7u) >> 1));
    r.q = pq.v[0];
    r.m = uvec4(uint(pd.v[0]), uint(ph.v[0]), uint(pl.v[0]), 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.x).x; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int acc = 0;
    const uint s = lane & 7u;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint w = r.q[k];
        uint X = iq_t32(w & 255u) | (iq_t32((w >> 8) & 255u) << 8);          // [lo(b0) lo(b1) hi(b0) hi(b1)]
        uint Y = iq_t32((w >> 16) & 255u) | (iq_t32(w >> 24) << 8);          // [lo(b2) lo(b3) hi(b2) hi(b3)]
        uint lo = (X & 0xFFFFu) | (Y << 16);                                   // weights 4k..4k+3
        uint hi = (X >> 16) | (Y & 0xFFFF0000u);                               // weights 16+4k..16+4k+3
        acc = iq_dot(lo, a0[k], acc);
        acc = iq_dot(hi, a1[k], acc);
    }
    uint ls = ((r.m.z >> (4u * (s & 1u))) & 15u) | (((r.m.y >> (2u * s)) & 3u) << 4);
    return acc * (int(ls) - 32);
}

#elif IQ_T == IQ_IQ3XXS
// tile: qi 0:256 (8 B/lane), ss 256:128 (u32/lane), d 384:8
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, tile, lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, tile, 256u + lane * 4u);
    RoU16 pd = RUE_PTR(RoU16, tile, 384u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, ps.v[0], 0u);
    r.m = uvec4(uint(pd.v[0]), 0u, 0u, 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.x).x * 0.25; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int acc = 0;
    const uint a = r.q.z;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint wd = l < 2u ? r.q.x : r.q.y;
        uint sh = 16u * (l & 1u);
        uint g0 = iq_t32((wd >> sh) & 255u);
        uint g1 = iq_t32((wd >> (sh + 8u)) & 255u);
        uint sb = iq_sgn7((a >> (7u * l)) & 127u);
        acc = iq_dot(iq_sgn(g0, sb & 15u), iq_aw(a0, a1, 2u * l), acc);
        acc = iq_dot(iq_sgn(g1, sb >> 4), iq_aw(a0, a1, 2u * l + 1u), acc);
    }
    return acc * int(2u * (a >> 28) + 1u);
}

#elif IQ_T == IQ_IQ2XXS
// tile: 8 B/lane (4 grid-index bytes, u32 signs+scale) 0:256, d 256:8
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, tile, lane * 8u);
    RoU16 pd = RUE_PTR(RoU16, tile, 256u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, 0u, 0u);
    r.m = uvec4(uint(pd.v[0]), 0u, 0u, 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.x).x * 0.125; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int acc = 0;
    const uint a = r.q.y;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uvec2 g = iq_t64((r.q.x >> (8u * l)) & 255u);
        uint sb = iq_sgn7((a >> (7u * l)) & 127u);
        acc = iq_dot(iq_sgn(g.x, sb & 15u), iq_aw(a0, a1, 2u * l), acc);
        acc = iq_dot(iq_sgn(g.y, sb >> 4), iq_aw(a0, a1, 2u * l + 1u), acc);
    }
    return acc * int(2u * (a >> 28) + 1u);
}

#elif IQ_T == IQ_IQ2XS
// tile: qs 4 x u16 0:256 (8 B/lane), scales 256:32 (byte/lane), d 288:8
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, tile, lane * 8u);
    RoU8 pc = RUE_PTR(RoU8, tile, 256u + lane);
    RoU16 pd = RUE_PTR(RoU16, tile, 288u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, 0u, 0u);
    r.m = uvec4(uint(pc.v[0]), uint(pd.v[0]), 0u, 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.y).x * 0.125; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int h0 = 0, h1 = 0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint e = ((l < 2u ? r.q.x : r.q.y) >> (16u * (l & 1u))) & 0xFFFFu;
        uvec2 g = iq_t64(e & 511u);
        uint sb = iq_sgn7(e >> 9);
        int t = iq_dot(iq_sgn(g.x, sb & 15u), iq_aw(a0, a1, 2u * l), 0);
        t = iq_dot(iq_sgn(g.y, sb >> 4), iq_aw(a0, a1, 2u * l + 1u), t);
        if (l < 2u) h0 += t; else h1 += t;
    }
    return h0 * int(2u * (r.m.x & 15u) + 1u) + h1 * int(2u * (r.m.x >> 4) + 1u);
}

#elif IQ_T == IQ_IQ2S
// tile: qs 0:128 (4 B/lane), sg 128:128 (4 B/lane), qh 256:32, scales 288:32, d 320:8
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoU32 pq = RUE_PTR(RoU32, tile, lane * 4u);
    RoU32 ps = RUE_PTR(RoU32, tile, 128u + lane * 4u);
    RoU8 ph = RUE_PTR(RoU8, tile, 256u + lane);
    RoU8 pc = RUE_PTR(RoU8, tile, 288u + lane);
    RoU16 pd = RUE_PTR(RoU16, tile, 320u + (lane >> 3) * 2u);
    r.q = uvec4(pq.v[0], ps.v[0], 0u, 0u);
    r.m = uvec4(uint(ph.v[0]), uint(pc.v[0]), uint(pd.v[0]), 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.z).x * 0.125; }
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int h0 = 0, h1 = 0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint idx = ((r.q.x >> (8u * l)) & 255u) | (((r.m.x >> (2u * l)) & 3u) << 8);
        uvec2 g = iq_t64(idx);
        uint sb = (r.q.y >> (8u * l)) & 255u;
        int t = iq_dot(iq_sgn(g.x, sb & 15u), iq_aw(a0, a1, 2u * l), 0);
        t = iq_dot(iq_sgn(g.y, sb >> 4), iq_aw(a0, a1, 2u * l + 1u), t);
        if (l < 2u) h0 += t; else h1 += t;
    }
    return h0 * int(2u * (r.m.y & 15u) + 1u) + h1 * int(2u * (r.m.y >> 4) + 1u);
}

#elif IQ_T == IQ_IQ3SX
// tile: qs 0:512 (16 B/lane: word k, byte j: low nibble = weight 4k+j, high nibble = weight 16+4k+j; weight = 2 * nibble - 15), d 512:8, scales 520:16
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    RoV4 pq = RUE_PTR(RoV4, tile, lane * 16u);
    RoU16 pd = RUE_PTR(RoU16, tile, 512u + (lane >> 3) * 2u);
    RoU8 pc = RUE_PTR(RoU8, tile, 520u + (lane >> 3) * 4u + ((lane & 7u) >> 1));
    r.q = pq.v[0];
    r.m = uvec4(uint(pd.v[0]), uint(pc.v[0]), 0u, 0u);
    return r;
}
float iq_dscale(IqRaw r) { return unpackHalf2x16(r.m.x).x; }
uint iq_nib(uint x) { return (((x << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u; }   // four nibbles q (one per byte) -> 2q - 15
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    int acc = 0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint w = r.q[k];
        acc = iq_dot(iq_nib(w & 0x0F0F0F0Fu), a0[k], acc);
        acc = iq_dot(iq_nib((w >> 4) & 0x0F0F0F0Fu), a1[k], acc);
    }
    uint n = (r.m.y >> (4u * (lane & 1u))) & 15u;
    return acc * int(1u + 2u * n);
}

#else  // IQ_IQ1M, GGUF layout: tile = 4 blocks of 56 B (qs 0:32, qh 32:16, sc 48:8), lane = 8 * block + sub-block
IqRaw iq_load(uint64_t tile, uint lane) {
    IqRaw r;
    uint64_t blk = tile + uint64_t((lane >> 3) * 56u);
    uint s = lane & 7u;
    RoU32 pq = RUE_PTR(RoU32, blk, 4u * s);
    RoU16 ph = RUE_PTR(RoU16, blk, 32u + 2u * s);
    RoU32x2 pc = RUE_PTR(RoU32x2, blk, 48u);
    uvec2 sc = pc.v[0];
    r.q = uvec4(pq.v[0], 0u, 0u, 0u);
    r.m = uvec4(uint(ph.v[0]), 0u, sc);
    return r;
}
float iq_dscale(IqRaw r) {
    uint s0 = r.m.z & 0xFFFFu, s1 = r.m.z >> 16, s2 = r.m.w & 0xFFFFu, s3 = r.m.w >> 16;
    uint h = (s0 >> 12) | ((s1 >> 8) & 0xF0u) | ((s2 >> 4) & 0xF00u) | (s3 & 0xF000u);
    return unpackHalf2x16(h).x * 0.125;
}
int iq_isum(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    const uint s = lane & 7u;
    uint i2 = s >> 1;
    uint scw = ((i2 >> 1) == 0u ? r.m.z : r.m.w) >> (16u * (i2 & 1u));
    uint n1 = 2u * ((scw >> (6u * (s & 1u))) & 7u) + 1u;
    uint n2 = 2u * ((scw >> (6u * (s & 1u) + 3u)) & 7u) + 1u;
    int sum1 = 0, sum2 = 0;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint h = (r.m.x >> (8u * (l >> 1))) & 255u;           // qh byte of the group pair
        uint idx = ((r.q.x >> (8u * l)) & 255u) | (((l & 1u) == 0u ? (h << 8) : (h << 4)) & 0x700u);
        bool neg = (h & ((l & 1u) == 0u ? 0x08u : 0x80u)) != 0u;
        uvec2 g = iq_t64(idx);
        uint wa = iq_aw(a0, a1, 2u * l), wb = iq_aw(a0, a1, 2u * l + 1u);
        int gs = iq_dot(g.x, wa, 0);
        gs = iq_dot(g.y, wb, gs);
        int ss = iq_dot(0x01010101u, wa, 0);
        ss = iq_dot(0x01010101u, wb, ss);
        int t = 8 * gs + (neg ? -ss : ss);
        if (l < 2u) sum1 += t; else sum2 += t;
    }
    return sum1 * int(n1) + sum2 * int(n2);
}
#endif

// ---- decode ONCE, dot with many columns (windows) -------------------------------------------------------------------------------
// iq_decode() expands a sub-block to its 32 signed integer weights (8 packed words) and the integer scale(s); iq_dotdec() is the dot with an act32 block. The
// integer result is EXACT (no saturation can occur: |sum| <= 32 * 127 * 127 times a scale < 64), so it equals iq_isum() whatever the order of the partial sums:
//     iq_dotdec(iq_decode(r, lane), a0, a1) == iq_isum(r, lane, a0, a1)
// A window kernel decodes a distinct expert's tile once and dots it with every column that selected the expert. Not available for IQ1_M / the control type.
#if IQ_T != IQ_IQ1M && IQ_T != IQ_IQ3SX
#define IQ_HAS_DEC
struct IqDec {
    uvec4 wa;   // weights 0..15  (words 0..3)
    uvec4 wb;   // weights 16..31 (words 4..7)
    int sa, sb; // integer scales of the two halves (equal for all types but IQ2_XS / IQ2_S)
};
IqDec iq_decode(IqRaw r, uint lane) {
    IqDec d;
#if IQ_T == IQ_IQ3S
    const uint qh = r.m.x;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint wd = l < 2u ? r.q.x : r.q.y;
        uint sh = 16u * (l & 1u);
        uint i0 = ((wd >> sh) & 255u) | ((qh << (8u - 2u * l)) & 256u);
        uint i1 = ((wd >> (sh + 8u)) & 255u) | ((qh << (7u - 2u * l)) & 256u);
        uint sb = (r.q.z >> (8u * l)) & 255u;
#ifdef IQ_SIGN8
        const uvec2 k = iq_lds_sign8[sb];
        uint w0 = iq_neg(iq_t32(i0), k.x);
        uint w1 = iq_neg(iq_t32(i1), k.y);
#else
        uint w0 = iq_sgn(iq_t32(i0), sb & 15u);
        uint w1 = iq_sgn(iq_t32(i1), sb >> 4);
#endif
        if (l < 2u) { d.wa[2u * l] = w0; d.wa[2u * l + 1u] = w1; } else { d.wb[2u * (l - 2u)] = w0; d.wb[2u * (l - 2u) + 1u] = w1; }
    }
    uint n = (r.m.y >> (4u * (lane & 1u))) & 15u;
    d.sa = d.sb = int(1u + 2u * n);
#elif IQ_T == IQ_IQ4XS
    const uint s = lane & 7u;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uint w = r.q[k];
        uint X = iq_t32(w & 255u) | (iq_t32((w >> 8) & 255u) << 8);
        uint Y = iq_t32((w >> 16) & 255u) | (iq_t32(w >> 24) << 8);
        d.wa[k] = (X & 0xFFFFu) | (Y << 16);
        d.wb[k] = (X >> 16) | (Y & 0xFFFF0000u);
    }
    uint ls = ((r.m.z >> (4u * (s & 1u))) & 15u) | (((r.m.y >> (2u * s)) & 3u) << 4);
    d.sa = d.sb = int(ls) - 32;
#elif IQ_T == IQ_IQ3XXS
    const uint a = r.q.z;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint wd = l < 2u ? r.q.x : r.q.y;
        uint sh = 16u * (l & 1u);
        uint g0 = iq_t32((wd >> sh) & 255u);
        uint g1 = iq_t32((wd >> (sh + 8u)) & 255u);
#ifdef IQ_SIGN8
        const uvec2 k = iq_lds_sign8[(a >> (7u * l)) & 127u];
        uint w0 = iq_neg(g0, k.x);
        uint w1 = iq_neg(g1, k.y);
#else
        uint sb = iq_sgn7((a >> (7u * l)) & 127u);
        uint w0 = iq_sgn(g0, sb & 15u);
        uint w1 = iq_sgn(g1, sb >> 4);
#endif
        if (l < 2u) { d.wa[2u * l] = w0; d.wa[2u * l + 1u] = w1; } else { d.wb[2u * (l - 2u)] = w0; d.wb[2u * (l - 2u) + 1u] = w1; }
    }
    d.sa = d.sb = int(2u * (a >> 28) + 1u);
#elif IQ_T == IQ_IQ2XXS
    const uint a = r.q.y;
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uvec2 g = iq_t64((r.q.x >> (8u * l)) & 255u);
#ifdef IQ_SIGN8
        const uvec2 k = iq_lds_sign8[(a >> (7u * l)) & 127u];
        uint w0 = iq_neg(g.x, k.x);
        uint w1 = iq_neg(g.y, k.y);
#else
        uint sb = iq_sgn7((a >> (7u * l)) & 127u);
        uint w0 = iq_sgn(g.x, sb & 15u);
        uint w1 = iq_sgn(g.y, sb >> 4);
#endif
        if (l < 2u) { d.wa[2u * l] = w0; d.wa[2u * l + 1u] = w1; } else { d.wb[2u * (l - 2u)] = w0; d.wb[2u * (l - 2u) + 1u] = w1; }
    }
    d.sa = d.sb = int(2u * (a >> 28) + 1u);
#elif IQ_T == IQ_IQ2XS
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint e = ((l < 2u ? r.q.x : r.q.y) >> (16u * (l & 1u))) & 0xFFFFu;
        uvec2 g = iq_t64(e & 511u);
#ifdef IQ_SIGN8
        const uvec2 k = iq_lds_sign8[e >> 9];
        uint w0 = iq_neg(g.x, k.x);
        uint w1 = iq_neg(g.y, k.y);
#else
        uint sb = iq_sgn7(e >> 9);
        uint w0 = iq_sgn(g.x, sb & 15u);
        uint w1 = iq_sgn(g.y, sb >> 4);
#endif
        if (l < 2u) { d.wa[2u * l] = w0; d.wa[2u * l + 1u] = w1; } else { d.wb[2u * (l - 2u)] = w0; d.wb[2u * (l - 2u) + 1u] = w1; }
    }
    d.sa = int(2u * (r.m.x & 15u) + 1u);
    d.sb = int(2u * (r.m.x >> 4) + 1u);
#else   // IQ_IQ2S
    [[unroll]] for (uint l = 0u; l < 4u; l++) {
        uint idx = ((r.q.x >> (8u * l)) & 255u) | (((r.m.x >> (2u * l)) & 3u) << 8);
        uvec2 g = iq_t64(idx);
#ifdef IQ_SIGN8
        const uvec2 k = iq_lds_sign8[(r.q.y >> (8u * l)) & 255u];
        uint w0 = iq_neg(g.x, k.x);
        uint w1 = iq_neg(g.y, k.y);
#else
        uint sb = (r.q.y >> (8u * l)) & 255u;
        uint w0 = iq_sgn(g.x, sb & 15u);
        uint w1 = iq_sgn(g.y, sb >> 4);
#endif
        if (l < 2u) { d.wa[2u * l] = w0; d.wa[2u * l + 1u] = w1; } else { d.wb[2u * (l - 2u)] = w0; d.wb[2u * (l - 2u) + 1u] = w1; }
    }
    d.sa = int(2u * (r.m.y & 15u) + 1u);
    d.sb = int(2u * (r.m.y >> 4) + 1u);
#endif
    return d;
}
int iq_dotdec(IqDec d, uvec4 a0, uvec4 a1) {
    int h0 = iq_dot(d.wa.x, a0.x, 0);
    h0 = iq_dot(d.wa.y, a0.y, h0);
    h0 = iq_dot(d.wa.z, a0.z, h0);
    h0 = iq_dot(d.wa.w, a0.w, h0);
    int h1 = iq_dot(d.wb.x, a1.x, 0);
    h1 = iq_dot(d.wb.y, a1.y, h1);
    h1 = iq_dot(d.wb.z, a1.z, h1);
    h1 = iq_dot(d.wb.w, a1.w, h1);
#if IQ_T == IQ_IQ2XS || IQ_T == IQ_IQ2S
    return h0 * d.sa + h1 * d.sb;
#else
    return (h0 + h1) * d.sa;
#endif
}
// float(iq_dotdec(d, a0, a1)) for scales given as floats (fs = vec2(d.sa, d.sb), converted once per tile): every product and the sum are integers of at most 2^24 (32 * 127 * 127 * 32 = 16.5e6 for IQ4_XS is
// the largest over the types), so the float operations are EXACT and the result is the same float. It replaces a 32-bit integer multiply per column (a quarter-rate instruction) by a float one.
float iq_dotdecf(IqDec d, vec2 fs, uvec4 a0, uvec4 a1) {
    int h0 = iq_dot(d.wa.x, a0.x, 0);
    h0 = iq_dot(d.wa.y, a0.y, h0);
    h0 = iq_dot(d.wa.z, a0.z, h0);
    h0 = iq_dot(d.wa.w, a0.w, h0);
    int h1 = iq_dot(d.wb.x, a1.x, 0);
    h1 = iq_dot(d.wb.y, a1.y, h1);
    h1 = iq_dot(d.wb.z, a1.z, h1);
    h1 = iq_dot(d.wb.w, a1.w, h1);
#if IQ_T == IQ_IQ2XS || IQ_T == IQ_IQ2S
    precise float p0 = float(h0) * fs.x, p1 = float(h1) * fs.y;
    precise float r = p0 + p1;
#else
    precise float r = float(h0 + h1) * fs.x;
#endif
    return r;
}
vec2 iq_decscale(IqDec d) { return vec2(float(d.sa), float(d.sb)); }
#endif

#ifdef IQ_NODEC
int iq_isum_nodec(IqRaw r, uint lane, uvec4 a0, uvec4 a1) {
    return int(r.q.x ^ r.q.y ^ r.q.z ^ r.q.w ^ r.m.x ^ r.m.y ^ r.m.z ^ r.m.w ^ a0.x ^ a1.w);
}
#define iq_isum iq_isum_nodec   // defined after the real functions: every later call in the including shader uses the control
#ifdef IQ_HAS_DEC
IqDec iq_decode_nodec(IqRaw r, uint lane) { IqDec d; d.wa = r.q; d.wb = r.m; d.sa = 1; d.sb = 1; return d; }   // loads + the real dots, no decoding
#define iq_decode iq_decode_nodec
#endif
#endif

#endif
