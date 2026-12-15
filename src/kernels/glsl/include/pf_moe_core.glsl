// pf_moe_core.glsl: grouped expert GEMM of prompt reading (docs/DESIGN-prefill.md section 4, experiment P2).
// Included by pf_moe_gu.comp (PF_MODE 0: gate + up + SwiGLU + act32) and pf_moe_down.comp (PF_MODE 1: down projection to pair rows).
//
// WORK ITEM. One workgroup computes, for ONE work item (expert e, sorted pairs p0 .. p0+n-1, n <= TN; written by pf_moe_book stage 1) and
// one tile of weight rows (GU: 32 hidden rows = 32 gate + 32 up rows; DOWN: 64 rows), the products of those rows with the activation columns
// of the item's n pairs. The weights are decoded ONCE per item and tile from the LTL layouts of src/quant/ltl_iq.cpp (the same device
// buffers decode uses, no second copy) into shared memory in chunks of NSB sub-blocks of 32 along K, double buffered (loads of chunk c+1 are
// issued before the products of chunk c; one barrier per chunk). The activations are the act32 columns of the pairs (GU: gathered by token
// through pair_flat; DOWN: the hidden act32 written by pf_moe_gu in sorted pair order).
//
// NUMBER FORMAT. Exactly the decode arithmetic: integer sums of int8 weight x int8 activation per 32-weight sub-block are exact (any order, any
// unit: dp4a or the matrix cores), the float part per (row, token, sub-block) is  acc += float(isum) * (dscale * act_d)  with isum including
// the integer sub-block scale(s). DIFFERENCE from decode: the float products are formed as float(S) * ((dscale * isc) * act_d) for the types
// with ONE scale per 32 weights (one rounding fewer), and the order of the sub-block sum is sequential in K (decode: lane tree). Both
// are float-order differences of about 1e-7 relative; the parity tests compare with 1e-4 and measure much less.
//
// FORMS (compile-time macro PF_FORM, experiment P2):
//   0 = packed 8-bit dot products (v_dot4_i32_iu8) from decoded int8 words in LDS, register tile 4 weight rows x 8 tokens per thread;
//   1 = int8 matrix cores (16x16x16 int8 -> int32 cooperative matrices from the same LDS tiles), float epilogue per 32-weight sub-block
//       (per 16 for the types with two scales): acc += float(D) * (dscale * isc) * act_d, row/column scales as float multiplies;
//   2 = f16 matrix cores, the exact "B-form" of DESIGN-prefill 2.4: the weight is stored in LDS as the f16 number q * isc (exact), the
//       activation as f16 (exact, |q| <= 127), the f32 sum of one sub-block is an exact integer, the epilogue is ONE fma by the
//       activation scale per sub-block and one by dscale per 256 weights. Valid only where |q * isc| <= 2048 (not IQ4_XS);
//   3 = CONTROL: loads + decode + LDS stores + barriers, no products (the output is wrong: bench only);
//   4 = CONTROL A (review F1): the int8 matrix cores and their operand loads with NO epilogue (int32 sums carried through the whole K);
//   5 / 6 = CONTROLS: form 3 without the activation staging / without the weight decode.
// Variants (compile time): IQ_T (dec_iq.glsl type ids), PF_MODE, PF_FORM, PF_NSB (sub-blocks per chunk, default 2). Spec constants: 0 workgroup size (= max(64, 2 * TN)), 1 TN.
#ifndef PF_MOE_CORE_GLSL
#define PF_MOE_CORE_GLSL

#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_clustered : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
#ifndef PF_FORM
#define PF_FORM 0
#endif
#ifndef PF_V2
#define PF_V2 0
#endif
#ifndef PF_RBF
#define PF_RBF 1          // v2: weight rows per workgroup = 64 * PF_RBF (GU: 32 * PF_RBF hidden rows gate + up; DOWN: 64 * PF_RBF output rows)
#endif
#define PF_WR (64u * PF_RBF)
#ifndef PF_LAY
#define PF_LAY 0          // v2: 1 = plane-major shared layout without row padding (see pf_moe_v2.glsl): about 4 KB less shared memory
#endif
#if PF_V2
#extension GL_KHR_shader_subgroup_ballot : require
#endif
#if PF_FORM == 1 || PF_FORM == 2 || PF_FORM == 4
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#endif

#define IQ_TBL_LDS 1
#define IQ_SIGN_TBL 1
#include "rue_bda.glsl"
#include "dec_iq.glsl"
#include "act32.glsl"

layout(buffer_reference, scalar, buffer_reference_align = 16) buffer PfRwF4 { vec4 v[]; };

layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint TN = 64;     // tokens (pairs) per work item = GRP of pf_moe_book

#if PF_MODE == 0
layout(push_constant, std430) uniform PC {
    uint64_t w0, w1;         // LTL tensors: gate, up (expert e at e * 1024 tiles)
    uint64_t items, ctrl, pair;
    uint64_t xq, xd, xs;     // act32 of the layer input, column = token ([T][2048] int8, [T][64] float, [T][128] int)
    uint64_t hq, hd, hs;     // out: act32 of the hidden activations, column = sorted pair ([P][512], [P][16], [P][32])
} pc;
const uint KDIM = 2048u;
#else
layout(push_constant, std430) uniform PC {
    uint64_t w0;             // LTL tensor: down (expert e at e * 1024 tiles)
    uint64_t items, ctrl, pair;
    uint64_t hq, hd, hs;     // act32 of the hidden activations, column = sorted pair
    uint64_t out_pair;       // out: f32 [T*8][2048]: the UNWEIGHTED routed dot product of pair (token, slot) at row token*8+slot
} pc;
const uint KDIM = 512u;
#endif

#ifndef PF_NSB
#define PF_NSB 2
#endif
const uint SBR = KDIM / 32u;            // 32-weight sub-blocks per row (64 or 16)
const uint NSB = PF_NSB;                // sub-blocks per chunk
#if PF_FORM == 2
const uint RS = 4u * NSB + 1u;          // LDS row stride in 16-byte units (f16: 4 per sub-block + 1 pad)
#else
const uint RS = 2u * NSB + 1u;          // LDS row stride in 16-byte units (int8: 2 per sub-block + 1 pad: conflict-free b128 reads of consecutive rows)
#endif
const uint NCH = SBR / NSB;             // chunks
const uint NT = gl_WorkGroupSize.x;     // threads
const uint NDEC = (PF_WR * NSB + NT - 1u) / NT;          // (row, sub-block) decodes per thread per chunk (64 rows x NSB sub-blocks)
const uint NAV = (TN * 2u * NSB + NT - 1u) / NT;       // 16-byte activation loads per thread per chunk
const uint NAD = (TN * NSB + NT - 1u) / NT;            // activation scales per thread per chunk
const uint TILE_BYTES_PER_EXPERT = 1024u * IQ_TILE_BYTES;

#if IQ_T == IQ_IQ2S || IQ_T == IQ_IQ2XS || IQ_T == IQ_IQ1M
#define PF_PER16 1                      // two integer scales per 32-weight sub-block (one per 16 weights)
#else
#define PF_PER16 0
#endif

#if IQ_T == IQ_IQ1M
shared uvec2 pf_lds_iq1[2048];
#endif

#if PF_LAY
// plane-major layout: plane k16 (0 .. 2 NSB - 1) holds the 16-byte K slice k16 of every row / token contiguously ([k16][row], plane pitch = rows + 2 so that the 128-bit
// stores of two sub-blocks of the same row do not meet in the same banks): a matrix tile is 16 consecutive 16-byte units (stride 1), no padding
const uint PPW = PF_WR + 2u, PPA = TN + 2u;
shared uvec4 sw[2][2u * NSB * PPW];
shared uvec4 sa[2][2u * NSB * PPA];
#if PF_PER16
shared uvec2 swm[2][PF_WR * NSB];
#else
shared float swm[2][PF_WR * NSB];
#endif
#else
shared uvec4 sw[2][PF_WR * RS];            // decoded int8 weights: row r, sub-block j at [r * RS + 2 j], [r * RS + 2 j + 1] (low / high 16 weights)
shared uvec2 swm[2][PF_WR * NSB];            // per (row, sub-block): x = float bits of (dscale * isc) [one scale] or dscale [two scales], y = packed isc0 | isc1 << 16
shared uvec4 sa[2][TN * RS];            // int8 activations: token t, sub-block j at [t * RS + 2 j], [t * RS + 2 j + 1]
#endif
#if !PF_V2
shared float sad[2][TN * NSB];            // act32 scale per (token, sub-block)
#endif
shared uint stok[TN];                   // GU: token of the pair; DOWN: pair index p0 + t

// ---- weight decode: IqRaw -> 8 int8 words + scale(s) ---------------------------------------------------------------------------------
struct PfDec {
    uvec4 lo, hi;       // weights 0..15, 16..31 (4 per word, element 0 in the low byte): the words of the act32 block
    float ds;           // dscale (two scales) or dscale * isc (one scale)
    uint isp;           // isc0 | isc1 << 16 (two scales; isc of one scale in both)
};

PfDec pf_decode(IqRaw r, uint lane) {
    PfDec d;
    uint w[8];
    int i0, i1;
#if IQ_T == IQ_IQ3S
    {
        const uint qh = r.m.x;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint wd = l < 2u ? r.q.x : r.q.y;
            uint sh = 16u * (l & 1u);
            uint k0 = ((wd >> sh) & 255u) | ((qh << (8u - 2u * l)) & 256u);
            uint k1 = ((wd >> (sh + 8u)) & 255u) | ((qh << (7u - 2u * l)) & 256u);
            uint sb = (r.q.z >> (8u * l)) & 255u;
            w[2u * l] = iq_sgn(iq_t32(k0), sb & 15u);
            w[2u * l + 1u] = iq_sgn(iq_t32(k1), sb >> 4);
        }
        i0 = int(1u + 2u * ((r.m.y >> (4u * (lane & 1u))) & 15u));
        i1 = i0;
    }
#elif IQ_T == IQ_IQ4XS
    {
        const uint s = lane & 7u;
        [[unroll]] for (uint k = 0u; k < 4u; k++) {
            uint ww = r.q[k];
            uint X = iq_t32(ww & 255u) | (iq_t32((ww >> 8) & 255u) << 8);
            uint Y = iq_t32((ww >> 16) & 255u) | (iq_t32(ww >> 24) << 8);
            w[k] = (X & 0xFFFFu) | (Y << 16);
            w[4u + k] = (X >> 16) | (Y & 0xFFFF0000u);
        }
        uint ls = ((r.m.z >> (4u * (s & 1u))) & 15u) | (((r.m.y >> (2u * s)) & 3u) << 4);
        i0 = int(ls) - 32;
        i1 = i0;
    }
#elif IQ_T == IQ_IQ3XXS
    {
        const uint a = r.q.z;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint wd = l < 2u ? r.q.x : r.q.y;
            uint sh = 16u * (l & 1u);
            uint g0 = iq_t32((wd >> sh) & 255u);
            uint g1 = iq_t32((wd >> (sh + 8u)) & 255u);
            uint sb = iq_sgn7((a >> (7u * l)) & 127u);
            w[2u * l] = iq_sgn(g0, sb & 15u);
            w[2u * l + 1u] = iq_sgn(g1, sb >> 4);
        }
        i0 = int(2u * (a >> 28) + 1u);
        i1 = i0;
    }
#elif IQ_T == IQ_IQ2XXS
    {
        const uint a = r.q.y;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uvec2 g = iq_t64((r.q.x >> (8u * l)) & 255u);
            uint sb = iq_sgn7((a >> (7u * l)) & 127u);
            w[2u * l] = iq_sgn(g.x, sb & 15u);
            w[2u * l + 1u] = iq_sgn(g.y, sb >> 4);
        }
        i0 = int(2u * (a >> 28) + 1u);
        i1 = i0;
    }
#elif IQ_T == IQ_IQ2XS
    {
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint e = ((l < 2u ? r.q.x : r.q.y) >> (16u * (l & 1u))) & 0xFFFFu;
            uvec2 g = iq_t64(e & 511u);
            uint sb = iq_sgn7(e >> 9);
            w[2u * l] = iq_sgn(g.x, sb & 15u);
            w[2u * l + 1u] = iq_sgn(g.y, sb >> 4);
        }
        i0 = int(2u * (r.m.x & 15u) + 1u);
        i1 = int(2u * (r.m.x >> 4) + 1u);
    }
#elif IQ_T == IQ_IQ2S
    {
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint idx = ((r.q.x >> (8u * l)) & 255u) | (((r.m.x >> (2u * l)) & 3u) << 8);
            uvec2 g = iq_t64(idx);
            uint sb = (r.q.y >> (8u * l)) & 255u;
            w[2u * l] = iq_sgn(g.x, sb & 15u);
            w[2u * l + 1u] = iq_sgn(g.y, sb >> 4);
        }
        i0 = int(2u * (r.m.y & 15u) + 1u);
        i1 = int(2u * (r.m.y >> 4) + 1u);
    }
#else  // IQ1_M: the weight is 8 * grid +- 1 (delta folded), 1/8 sits in the scale (iq_dscale)
    {
        const uint s = lane & 7u;
        uint i2 = s >> 1;
        uint scw = ((i2 >> 1) == 0u ? r.m.z : r.m.w) >> (16u * (i2 & 1u));
        i0 = int(2u * ((scw >> (6u * (s & 1u))) & 7u) + 1u);
        i1 = int(2u * ((scw >> (6u * (s & 1u) + 3u)) & 7u) + 1u);
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint h = (r.m.x >> (8u * (l >> 1))) & 255u;
            uint idx = ((r.q.x >> (8u * l)) & 255u) | (((l & 1u) == 0u ? (h << 8) : (h << 4)) & 0x700u);
            bool neg = (h & ((l & 1u) == 0u ? 0x08u : 0x80u)) != 0u;
            uvec2 g = pf_lds_iq1[idx];
            uint a8 = (g.x << 3) & 0xF8F8F8F8u, b8 = (g.y << 3) & 0xF8F8F8F8u;      // 8 * grid per byte (grid in {-1, 0, 1})
            if (neg) {   // minus one per byte without borrow between the bytes
                a8 = ((a8 & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) ^ ((~a8) & 0x80808080u);
                b8 = ((b8 & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) ^ ((~b8) & 0x80808080u);
            } else {
                a8 += 0x01010101u;
                b8 += 0x01010101u;
            }
            w[2u * l] = a8;
            w[2u * l + 1u] = b8;
        }
    }
#endif
    d.lo = uvec4(w[0], w[1], w[2], w[3]);
    d.hi = uvec4(w[4], w[5], w[6], w[7]);
    const float dsc = iq_dscale(r);
#if PF_PER16 || PF_FORM == 2
    d.ds = dsc;
#else
    d.ds = dsc * float(i0);     // exact: dscale has an 11-bit mantissa, |isc| <= 32
#endif
    d.isp = (uint(i0) & 0xFFFFu) | (uint(i1) << 16);
    return d;
}


// ---- staging helpers (shared memory layouts) -------------------------------------------------------------------------------------------
#if PF_FORM == 2
// four int8 of a word times a float scale -> four f16 (exact for integers up to 2048): 2 words
uvec2 pf_cvt4(uint w, float sc) {
    const float a = float(bitfieldExtract(int(w), 0, 8)) * sc, b = float(bitfieldExtract(int(w), 8, 8)) * sc;
    const float c = float(bitfieldExtract(int(w), 16, 8)) * sc, d = float(bitfieldExtract(int(w), 24, 8)) * sc;
    return uvec2(packHalf2x16(vec2(a, b)), packHalf2x16(vec2(c, d)));
}
uvec4 pf_cvt8(uint w0, uint w1, float sc, bool hi_half) {   // two words -> one uvec4 of 8 f16
    const uvec2 x = pf_cvt4(w0, sc), y = pf_cvt4(w1, sc);
    return uvec4(x, y);
}
#endif

#if !PF_LAY
void pf_stage_w(uint nb, uint row, uint sbl, PfDec d) {
#if PF_FORM == 2
    const float s0 = float(bitfieldExtract(int(d.isp), 0, 16)), s1 = float(bitfieldExtract(int(d.isp), 16, 16));
    sw[nb][row * RS + sbl * 4u + 0u] = pf_cvt8(d.lo.x, d.lo.y, s0, false);
    sw[nb][row * RS + sbl * 4u + 1u] = pf_cvt8(d.lo.z, d.lo.w, s0, false);
    sw[nb][row * RS + sbl * 4u + 2u] = pf_cvt8(d.hi.x, d.hi.y, s1, false);
    sw[nb][row * RS + sbl * 4u + 3u] = pf_cvt8(d.hi.z, d.hi.w, s1, false);
    swm[nb][row * NSB + sbl] = uvec2(floatBitsToUint(d.ds), d.isp);
#else
    sw[nb][row * RS + sbl * 2u] = d.lo;
    sw[nb][row * RS + sbl * 2u + 1u] = d.hi;
    swm[nb][row * NSB + sbl] = uvec2(floatBitsToUint(d.ds), d.isp);
#endif
}

void pf_stage_a(uint nb, uint t, uint part, uvec4 v) {   // part = 0 .. 2 * NSB - 1: sixteen int8 of the token's chunk
#if PF_FORM == 2
    sa[nb][t * RS + part * 2u] = uvec4(pf_cvt4(v.x, 1.0), pf_cvt4(v.y, 1.0));
    sa[nb][t * RS + part * 2u + 1u] = uvec4(pf_cvt4(v.z, 1.0), pf_cvt4(v.w, 1.0));
#else
    sa[nb][t * RS + part] = v;
#endif
}
#endif

#define PF_LOAD_ACT(av, adv, c)                                                                                                                       \
    {                                                                                                                                         \
        [[unroll]] for (uint u = 0u; u < NAV; u++) {                                                                                          \
            const uint idx = tid + NT * u;                                                                                                    \
            const uint t = idx / (2u * NSB), part = idx % (2u * NSB);                                                                         \
            if (PF_FORM != 5) av[u] = (idx < TN * 2u * NSB && t < n) ? RUE_PTR(RoV4, PF_XQ, (stok[t] * (KDIM / 16u) + (c) * (2u * NSB) + part) * 16u).v[0] : uvec4(0u); \
        }                                                                                                                                     \
        [[unroll]] for (uint u = 0u; u < NAD; u++) {                                                                                          \
            const uint idx = tid + NT * u;                                                                                                    \
            const uint t = idx / NSB, j = idx % NSB;                                                                                          \
            if (PF_FORM != 5) adv[u] = (idx < TN * NSB && t < n) ? RUE_PTR(RoF32, PF_XD, (stok[t] * SBR + (c) * NSB + j) * 4u).v[0] : 0.0;                      \
        }                                                                                                                                     \
    }
#if PF_MODE == 0
#define PF_XQ pc.xq
#define PF_XD pc.xd
#else
#define PF_XQ pc.hq
#define PF_XD pc.hd
#endif

#define PF_LOAD_W(raw, c)                                                                                                                         \
    [[unroll]] for (uint u = 0u; u < NDEC; u++) {                                                                                             \
        const uint gsb = wlane[u] + (c) * NSB;                                                                                                \
        if (PF_FORM != 6 && tid + NT * u < 64u * NSB) raw[u] = iq_load(wtile[u] + uint64_t((gsb >> 5) * IQ_TILE_BYTES), gsb & 31u);                          \
    }

#define PF_STAGE(nb, raw, av, adv, chunk)                                                                                                                         \
    {                                                                                                                                         \
        [[unroll]] for (uint u = 0u; u < NDEC; u++)                                                                                           \
            if (PF_FORM != 6 && tid + NT * u < 64u * NSB) pf_stage_w(nb, wrow[u], wsb[u], pf_decode(raw[u], (wlane[u] + (chunk) * NSB) & 31u));                                       \
        [[unroll]] for (uint u = 0u; u < NAV; u++) {                                                                                          \
            const uint idx = tid + NT * u;                                                                                                    \
            if (idx < TN * 2u * NSB) pf_stage_a(nb, idx / (2u * NSB), idx % (2u * NSB), av[u]);                                               \
        }                                                                                                                                     \
        [[unroll]] for (uint u = 0u; u < NAD; u++) {                                                                                          \
            const uint idx = tid + NT * u;                                                                                                    \
            if (idx < TN * NSB) sad[nb][idx] = adv[u];                                                                                        \
        }                                                                                                                                     \
    }

#if (PF_FORM == 1 || PF_FORM == 2 || PF_FORM == 4) && !PF_V2
#define PF_MAT(T, U) coopmat<T, gl_ScopeSubgroup, 16, 16, U>
const uint NW = NT / 32u;
const uint TT = TN / 16u;                                       // token tiles
#if PF_MODE == 0
const uint NWT = 2u;                                            // weight tiles per wave: gate and up of the wave's 16 hidden rows
const uint NTT = TT < 2u ? TT : 2u;                             // token tiles per wave
#else
const uint NWT = 4u / NW;                                       // 16-row weight tiles per wave (4 tiles of 16 rows per workgroup)
const uint NTT = TT;
#endif
#endif

// ---- the item ---------------------------------------------------------------------------------------------------------------------------
#if PF_V2
#include "pf_moe_v2.glsl"
#else
void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint lane = gl_SubgroupInvocationID;
    const uint wave = tid >> 5;
    const uint item = gl_WorkGroupID.y;
    if (item >= RUE_PTR(RoU32, pc.ctrl, 0u).v[0]) return;          // uniform over the workgroup
    const uvec4 it = RUE_PTR(RoV4, pc.items, item * 16u).v[0];
    const uint expert = it.x, p0 = it.y, n = it.z;
    const uint xb = gl_WorkGroupID.x;

    iq_tbl_init(tid, NT);
#if IQ_T == IQ_IQ1M
    for (uint i = tid; i < 2048u; i += NT) pf_lds_iq1[i] = IQ1S_GRID[i];
#endif
    for (uint i = tid; i < TN; i += NT) {
#if PF_MODE == 0
        stok[i] = i < n ? (RUE_PTR(RoU32, pc.pair, (p0 + i) * 4u).v[0] >> 3) : 0u;
#else
        stok[i] = p0 + i;
#endif
    }
    barrier();

    // weight tile addresses of the NDEC (row, sub-block) decodes of this thread
    uint64_t wtile[NDEC];
    uint wlane[NDEC], wrow[NDEC], wsb[NDEC];
    [[unroll]] for (uint u = 0u; u < NDEC; u++) {
        const uint idx = min(tid + NT * u, 64u * NSB - 1u);
        const uint row = idx / NSB;
        wrow[u] = row;
        wsb[u] = idx % NSB;
#if PF_MODE == 0
        const uint mrow = 32u * xb + (row & 31u);
        const uint64_t base = (row < 32u ? pc.w0 : pc.w1) + uint64_t(expert) * uint64_t(TILE_BYTES_PER_EXPERT);
#else
        const uint mrow = 64u * xb + row;
        const uint64_t base = pc.w0 + uint64_t(expert) * uint64_t(TILE_BYTES_PER_EXPERT);
#endif
        wtile[u] = base;
        wlane[u] = mrow * SBR + (idx % NSB);        // + c * NSB per chunk
    }

    // two register sets of prefetched global data (chunks of even / odd index): the loads of chunk c + 2 are issued at the start of the
    // products of chunk c, i.e. two chunks ahead of their use (measured: 0 - 6 % faster than one chunk ahead)
    IqRaw raw0[NDEC], raw1[NDEC];
    uvec4 av0[NAV], av1[NAV];
    float adv0[NAD], adv1[NAD];

    PF_LOAD_W(raw0, 0u)
    PF_LOAD_ACT(av0, adv0, 0u)
    PF_LOAD_W(raw1, 1u)
    PF_LOAD_ACT(av1, adv1, 1u)
    PF_STAGE(0u, raw0, av0, adv0, 0u)
    barrier();

#if PF_FORM == 0 || PF_FORM == 3 || PF_FORM == 5 || PF_FORM == 6
    float acc[32];
    [[unroll]] for (uint i = 0u; i < 32u; i++) acc[i] = 0.0;
    // compute-thread mapping: 16 row groups x TN / 8 token groups; consecutive lanes = consecutive rows, tokens interleaved by NTG
    const uint rp = tid & 15u, tg = tid >> 4;
    const uint NTG = TN / 8u;
    const bool live_t = tg < NTG;
    const bool wave_live = (wave * 2u) < n;     // the tokens of a thread are tg + j * NTG (tg = 2 w or 2 w + 1 in wave w): none below n when 2 w >= n
    const uint wr[4] = uint[4](rp, 16u + rp, 32u + rp, 48u + rp);
#else
    const uint hg = wave & 1u;
    PF_MAT(float, gl_MatrixUseAccumulator) accf[8];
    PF_MAT(float, gl_MatrixUseAccumulator) accsb[8];
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        accf[i] = PF_MAT(float, gl_MatrixUseAccumulator)(0.0);
        accsb[i] = PF_MAT(float, gl_MatrixUseAccumulator)(0.0);
    }
#if PF_FORM == 4
    PF_MAT(int32_t, gl_MatrixUseAccumulator) acci[8];
    [[unroll]] for (uint i = 0u; i < 8u; i++) acci[i] = PF_MAT(int32_t, gl_MatrixUseAccumulator)(0);
#endif
#if PF_MODE == 0
    const uint wt0 = 16u * hg, wt1 = 32u + 16u * hg;           // weight tile row starts (gate, up)
    const uint tt0 = (wave >> 1) * NTT;                         // first token tile of the wave
#else
    const uint wt0 = 16u * (wave * NWT);
    const uint tt0 = 0u;
#endif
    const uint lm = lane >> 4, ln = lane & 15u;                 // accumulator element e <-> row 2e + lm, column ln
#if PF_MODE == 0
#define PF_WTROW(i) ((i) == 0u ? wt0 : wt1)
#else
#define PF_WTROW(i) (wt0 + 16u * (i))
#endif
#endif

    [[dont_unroll]] for (uint c0 = 0u; c0 < NCH; c0 += 2u) {
      [[unroll]] for (uint cc = 0u; cc < 2u; cc++) {
        const uint c = c0 + cc;
        const uint b = cc;
        const bool more = c + 1u < NCH;
        if (c + 2u < NCH) {
            if (cc == 0u) {
                PF_LOAD_W(raw0, c + 2u)
                PF_LOAD_ACT(av0, adv0, c + 2u)
            } else {
                PF_LOAD_W(raw1, c + 2u)
                PF_LOAD_ACT(av1, adv1, c + 2u)
            }
        }
        // ---- products of chunk c ----
#if PF_FORM == 0
        if (live_t && wave_live) {
            [[unroll]] for (uint sbl = 0u; sbl < NSB; sbl++) {
                uvec4 wl[4], wh[4];
                float ws[4];
                uint wp[4];
                [[unroll]] for (uint r = 0u; r < 4u; r++) {
                    wl[r] = sw[b][wr[r] * RS + sbl * 2u];
                    wh[r] = sw[b][wr[r] * RS + sbl * 2u + 1u];
                    uvec2 m = swm[b][wr[r] * NSB + sbl];
                    ws[r] = uintBitsToFloat(m.x);
                    wp[r] = m.y;
                }
                [[unroll]] for (uint j = 0u; j < 8u; j++) {
                    if (j * NTG + wave * 2u >= n) break;                   // uniform per wave: no token of this slot exists
                    const uint tk = j * NTG + tg;
                    const uvec4 al = sa[b][tk * RS + sbl * 2u];
                    const uvec4 ah = sa[b][tk * RS + sbl * 2u + 1u];
                    const float da = sad[b][tk * NSB + sbl];
                    [[unroll]] for (uint r = 0u; r < 4u; r++) {
                        int s0 = iq_dot(wl[r].x, al.x, 0);
                        s0 = iq_dot(wl[r].y, al.y, s0);
                        s0 = iq_dot(wl[r].z, al.z, s0);
                        s0 = iq_dot(wl[r].w, al.w, s0);
                        int s1 = iq_dot(wh[r].x, ah.x, 0);
                        s1 = iq_dot(wh[r].y, ah.y, s1);
                        s1 = iq_dot(wh[r].z, ah.z, s1);
                        s1 = iq_dot(wh[r].w, ah.w, s1);
#if PF_PER16
                        const int isum = s0 * bitfieldExtract(int(wp[r]), 0, 16) + s1 * bitfieldExtract(int(wp[r]), 16, 16);
                        acc[r * 8u + j] = fma(float(isum), ws[r] * da, acc[r * 8u + j]);
#else
                        acc[r * 8u + j] = fma(float(s0 + s1), ws[r] * da, acc[r * 8u + j]);
#endif
                    }
                }
            }
        }
#elif PF_FORM == 1 || PF_FORM == 2 || PF_FORM == 4
        // A = activations (rows = tokens), B = weights (columns = weight rows): D[token 2e + lm][weight row ln]
        [[unroll]] for (uint sbl = 0u; sbl < NSB; sbl++) {
#if PF_FORM == 4
            // CONTROL A (P1): the matrix products and operand loads of the A-form with NO epilogue: the int32 sums run through the whole K
            [[unroll]] for (uint kk = 0u; kk < 2u; kk++) {
                PF_MAT(int8_t, gl_MatrixUseA) A[4];
                PF_MAT(int8_t, gl_MatrixUseB) B[2];
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    if (j < NTT && (tt0 + j) * 16u < n) coopMatLoad(A[j], sa[b], (tt0 + j) * 16u * RS + sbl * 2u + kk, RS, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0u; i < 2u; i++)
                    if (i < NWT) coopMatLoad(B[i], sw[b], PF_WTROW(i) * RS + sbl * 2u + kk, RS, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint i = 0u; i < 2u; i++)
                    [[unroll]] for (uint j = 0u; j < 4u; j++)
                        if (i < NWT && j < NTT && (tt0 + j) * 16u < n) acci[i * 4u + j] = coopMatMulAdd(A[j], B[i], acci[i * 4u + j]);
            }
#elif PF_FORM == 1
#if PF_PER16
            const uint NGRP = 2u, KPG = 1u;                                 // one scale per 16 weights: an epilogue per k16 step
#else
            const uint NGRP = 1u, KPG = 2u;                                 // one scale per 32 weights: two k16 steps, one epilogue
#endif
            [[unroll]] for (uint grp = 0u; grp < NGRP; grp++) {
                PF_MAT(int32_t, gl_MatrixUseAccumulator) D[8];
                [[unroll]] for (uint kk = 0u; kk < KPG; kk++) {
                    PF_MAT(int8_t, gl_MatrixUseA) A[4];
                    PF_MAT(int8_t, gl_MatrixUseB) B[2];
                    const uint kidx = grp * KPG + kk;
                    [[unroll]] for (uint j = 0u; j < 4u; j++)
                        if (j < NTT && (tt0 + j) * 16u < n) coopMatLoad(A[j], sa[b], (tt0 + j) * 16u * RS + sbl * 2u + kidx, RS, gl_CooperativeMatrixLayoutRowMajor);
                    [[unroll]] for (uint i = 0u; i < 2u; i++)
                        if (i < NWT) coopMatLoad(B[i], sw[b], PF_WTROW(i) * RS + sbl * 2u + kidx, RS, gl_CooperativeMatrixLayoutColumnMajor);
                    [[unroll]] for (uint i = 0u; i < 2u; i++)
                        [[unroll]] for (uint j = 0u; j < 4u; j++)
                            if (i < NWT && j < NTT && (tt0 + j) * 16u < n) {
                                if (kk == 0u) D[i * 4u + j] = coopMatMulAdd(A[j], B[i], PF_MAT(int32_t, gl_MatrixUseAccumulator)(0));
                                else D[i * 4u + j] = coopMatMulAdd(A[j], B[i], D[i * 4u + j]);
                            }
                }
                float wsc[2];
                [[unroll]] for (uint i = 0u; i < 2u; i++) {
                    wsc[i] = 0.0;
                    if (i < NWT) {
                        const uvec2 wm = swm[b][(PF_WTROW(i) + ln) * NSB + sbl];
#if PF_PER16
                        wsc[i] = uintBitsToFloat(wm.x) * float(bitfieldExtract(int(wm.y), int(16u * grp), 16));
#else
                        wsc[i] = uintBitsToFloat(wm.x);
#endif
                    }
                }
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    if (j < NTT && (tt0 + j) * 16u < n) {
                        float dav[8];
                        [[unroll]] for (uint e = 0u; e < 8u; e++) dav[e] = sad[b][((tt0 + j) * 16u + 2u * e + lm) * NSB + sbl];
                        [[unroll]] for (uint i = 0u; i < 2u; i++)
                            if (i < NWT) {
                                [[unroll]] for (uint e = 0u; e < 8u; e++) accf[i * 4u + j][e] = fma(float(D[i * 4u + j][e]), wsc[i] * dav[e], accf[i * 4u + j][e]);
                            }
                    }
            }
#else   // PF_FORM == 2
            PF_MAT(float, gl_MatrixUseAccumulator) D[8];
            [[unroll]] for (uint kk = 0u; kk < 2u; kk++) {
                PF_MAT(float16_t, gl_MatrixUseA) A[4];
                PF_MAT(float16_t, gl_MatrixUseB) B[2];
                [[unroll]] for (uint j = 0u; j < 4u; j++)
                    if (j < NTT && (tt0 + j) * 16u < n) coopMatLoad(A[j], sa[b], (tt0 + j) * 16u * RS + (sbl * 2u + kk) * 2u, RS, gl_CooperativeMatrixLayoutRowMajor);
                [[unroll]] for (uint i = 0u; i < 2u; i++)
                    if (i < NWT) coopMatLoad(B[i], sw[b], PF_WTROW(i) * RS + (sbl * 2u + kk) * 2u, RS, gl_CooperativeMatrixLayoutColumnMajor);
                [[unroll]] for (uint i = 0u; i < 2u; i++)
                    [[unroll]] for (uint j = 0u; j < 4u; j++)
                        if (i < NWT && j < NTT && (tt0 + j) * 16u < n) {
                            if (kk == 0u) D[i * 4u + j] = coopMatMulAdd(A[j], B[i], PF_MAT(float, gl_MatrixUseAccumulator)(0.0));
                            else D[i * 4u + j] = coopMatMulAdd(A[j], B[i], D[i * 4u + j]);
                        }
            }
            // epilogue: accsb += D * act_d (one fma per element); after every 8 sub-blocks (256 weights, one dscale) accf += accsb * dscale
            [[unroll]] for (uint j = 0u; j < 4u; j++)
                if (j < NTT && (tt0 + j) * 16u < n) {
                    float dav[8];
                    [[unroll]] for (uint e = 0u; e < 8u; e++) dav[e] = sad[b][((tt0 + j) * 16u + 2u * e + lm) * NSB + sbl];
                    [[unroll]] for (uint i = 0u; i < 2u; i++)
                        if (i < NWT) {
                            [[unroll]] for (uint e = 0u; e < 8u; e++) accsb[i * 4u + j][e] = fma(D[i * 4u + j][e], dav[e], accsb[i * 4u + j][e]);
                        }
                }
            if (((c * NSB + sbl) & 7u) == 7u) {
                [[unroll]] for (uint i = 0u; i < 2u; i++)
                    if (i < NWT) {
                        const float dw = uintBitsToFloat(swm[b][(PF_WTROW(i) + ln) * NSB + sbl].x);
                        [[unroll]] for (uint j = 0u; j < 4u; j++)
                            if (j < NTT) {
                                [[unroll]] for (uint e = 0u; e < 8u; e++) {
                                    accf[i * 4u + j][e] = fma(accsb[i * 4u + j][e], dw, accf[i * 4u + j][e]);
                                    accsb[i * 4u + j][e] = 0.0;
                                }
                            }
                    }
            }
#endif
        }
#endif
        // ---- decode chunk c + 1 into the other buffer ----
        if (more) {
            if (cc == 0u) {
                PF_STAGE(1u, raw1, av1, adv1, c + 1u)
            } else {
                PF_STAGE(0u, raw0, av0, adv0, c + 1u)
            }
        }
        barrier();
      }
    }

    // ---- epilogue ----
#if PF_FORM == 4
    [[unroll]] for (uint i = 0u; i < 8u; i++)
        [[unroll]] for (uint e = 0u; e < 8u; e++) accf[i][e] = float(acci[i][e]);
#endif
#if PF_MODE == 0
    // h = silu(g) * u -> LDS floats (the weight buffers, free now) -> one act32 block per (token, wave)
#define PF_SHV_BUF(i) (((i) >> 2) / (64u * RS))
#define PF_SHV_IDX(i) (((i) >> 2) % (64u * RS))
#if PF_FORM == 0 || PF_FORM == 3 || PF_FORM == 5 || PF_FORM == 6
    if (live_t) {
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            [[unroll]] for (uint hr = 0u; hr < 2u; hr++) {
                const float g = acc[hr * 8u + j], u = acc[(2u + hr) * 8u + j];
                const float h = (g / (1.0 + exp(-g))) * u;
                const uint i = (j * NTG + tg) * 32u + 16u * hr + rp;
                sw[PF_SHV_BUF(i)][PF_SHV_IDX(i)][i & 3u] = floatBitsToUint(h);
            }
        }
    }
#else
    [[unroll]] for (uint j = 0u; j < 4u; j++)
        if (j < NTT) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const float g = accf[j][e], u = accf[4u + j][e];
                const float h = (g / (1.0 + exp(-g))) * u;
                const uint i = ((tt0 + j) * 16u + 2u * e + lm) * 32u + 16u * hg + ln;
                sw[PF_SHV_BUF(i)][PF_SHV_IDX(i)][i & 3u] = floatBitsToUint(h);
            }
        }
#endif
    barrier();
    for (uint t = wave; t < n; t += NT / 32u) {
        const uint i = t * 32u + lane;
        const float v = uintBitsToFloat(sw[PF_SHV_BUF(i)][PF_SHV_IDX(i)][i & 3u]);
        Act32Out o = act32_block(v);
        act32_store(o, pc.hq, pc.hd, pc.hs, (p0 + t) * 16u + xb);
    }
#else
#if PF_FORM == 0 || PF_FORM == 3 || PF_FORM == 5 || PF_FORM == 6
    if (live_t) {
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            const uint tk = j * NTG + tg;
            if (tk < n) {
                const uint pflat = RUE_PTR(RoU32, pc.pair, (p0 + tk) * 4u).v[0];
                [[unroll]] for (uint r = 0u; r < 4u; r++) RUE_PTR(RwF32, pc.out_pair, (pflat * 2048u + 64u * xb + 16u * r + rp) * 4u).v[0] = acc[r * 8u + j];
            }
        }
    }
#else
    [[unroll]] for (uint j = 0u; j < 4u; j++)
        if (j < NTT) {
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const uint tk = (tt0 + j) * 16u + 2u * e + lm;
                if (tk < n) {
                    const uint pflat = RUE_PTR(RoU32, pc.pair, (p0 + tk) * 4u).v[0];
                    [[unroll]] for (uint i = 0u; i < 2u; i++)
                        if (i < NWT) RUE_PTR(RwF32, pc.out_pair, (pflat * 2048u + 64u * xb + PF_WTROW(i) + ln) * 4u).v[0] = accf[i * 4u + j][e];
                }
            }
        }
#endif
#endif
}

#endif   // PF_V2

#endif
