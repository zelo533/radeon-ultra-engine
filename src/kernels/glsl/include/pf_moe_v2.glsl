// pf_moe_v2.glsl: the second generation of the grouped expert GEMM of prompt reading. Included at the end of
// pf_moe_core.glsl when PF_V2 = 1 (form 1 only: int8 matrix cores, IQ3_S / IQ4_XS / IQ3_XXS / IQ2_XXS / IQ2_XS / IQ2_S).
//
// SAME ARITHMETIC AS v0 FORM 1 (integer sums per 32-weight sub-block exact on the matrix cores, float part acc = fma(float(D), wscale * ascale, acc) in
// K order). What changes is how the work is issued (the ISA of v0 showed why it ran at about 1250 SIMD cycles per wave and chunk against about 800 of
// matrix + epilogue + decode):
//   * every control-flow condition is wave-uniform (the wave index comes from subgroupBroadcastFirst, not from the thread id): v0 had 30 exec-masked
//     branches inside the loop, one around every matrix instruction, which cut the code into basic blocks of one WMMA each;
//   * the global loads of weights and activations are UNCONDITIONAL (rows / tokens beyond the item read the first valid pair): v0 loaded them inside
//     divergent branches and the compiler put an `s_waitcnt vmcnt(0)` at the join, so the "two chunks ahead" prefetch was fully exposed latency;
//   * weight addresses are (uniform 64-bit base) + (32-bit per-thread offset), one add per plane, not a 64-bit divergent pointer rebuilt for every plane;
//   * the activation scales sit in LDS in the order the epilogue reads them (8 consecutive floats per lane and tile: two b128 reads instead of eight b32);
//   * the matrix tiles of a wave are all computed when the wave has any valid token (the tile that is only partly valid is computed in full; rows of
//     tokens >= n are never stored): no branch around single matrix instructions;
//   * item size TN may be 128 (workgroup 256 = 8 waves) so that one decode of an expert serves up to 128 pairs; the down kernel maps 8 waves as 4 weight
//     tiles x 2 token groups.
#if PF_V2
#if PF_FORM != 1
#error "PF_V2 implements form 1 only"
#endif
// CONTROLS (bench only, wrong output; PF_CTRL bit mask, shader variants v10 + mask): 1 = no weight decode (the raw words are staged as they are),
// 2 = no epilogue (int32 sums chained through the whole K, converted once), 4 = no matrix products (splat accumulators, no operand loads),
// 8 = no global activation loads (constants are staged), 16 = no output stores (the results are kept alive by an impossible condition),
// 32 = no global weight loads (constants are decoded), 64 = every row reads the same tile (a tenth of the cache lines per load instruction)
#ifndef PF_CTRL
#define PF_CTRL 0
#endif
#ifndef PF_SBC
#define PF_SBC 0        // v8: small planes read once per super-block
#endif
#ifndef PF_VST
#define PF_VST 0        // DOWN: stage the output tile in shared memory and store 16 bytes per lane (v4)
#endif

// ---- raw loads with a uniform base and a 32-bit byte offset (tile offset + lane record) ---------------------------------------------------------
#if IQ_T == IQ_IQ3S
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, base, off + 256u + lane * 4u);
    RoU16 pd = RUE_PTR(RoU16, base, off + 384u + (lane >> 3) * 2u);
    RoU8 ph = RUE_PTR(RoU8, base, off + 392u + lane);
    RoU8 pc = RUE_PTR(RoU8, base, off + 424u + (lane >> 3) * 4u + ((lane & 7u) >> 1));
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, ps.v[0], 0u);
    r.m = uvec4(uint(ph.v[0]), uint(pc.v[0]), uint(pd.v[0]), 0u);
    return r;
}
#elif IQ_T == IQ_IQ4XS
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoV4 pq = RUE_PTR(RoV4, base, off + lane * 16u);
    RoU16 pd = RUE_PTR(RoU16, base, off + 512u + (lane >> 3) * 2u);
    RoU16 ph = RUE_PTR(RoU16, base, off + 520u + (lane >> 3) * 2u);
    RoU8 pl = RUE_PTR(RoU8, base, off + 528u + (lane >> 3) * 4u + ((lane & 7u) >> 1));
    r.q = pq.v[0];
    r.m = uvec4(uint(pd.v[0]), uint(ph.v[0]), uint(pl.v[0]), 0u);
    return r;
}
#elif IQ_T == IQ_IQ3XXS
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, base, off + 256u + lane * 4u);
    RoU16 pd = RUE_PTR(RoU16, base, off + 384u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, ps.v[0], 0u);
    r.m = uvec4(uint(pd.v[0]), 0u, 0u, 0u);
    return r;
}
#elif IQ_T == IQ_IQ2XXS
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU16 pd = RUE_PTR(RoU16, base, off + 256u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, 0u, 0u);
    r.m = uvec4(uint(pd.v[0]), 0u, 0u, 0u);
    return r;
}
#elif IQ_T == IQ_IQ2XS
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU8 pc = RUE_PTR(RoU8, base, off + 256u + lane);
    RoU16 pd = RUE_PTR(RoU16, base, off + 288u + (lane >> 3) * 2u);
    uvec2 qs = pq.v[0];
    r.q = uvec4(qs, 0u, 0u);
    r.m = uvec4(uint(pc.v[0]), uint(pd.v[0]), 0u, 0u);
    return r;
}
#elif IQ_T == IQ_IQ2S
IqRaw pf_ld(uint64_t base, uint off, uint lane) {
    IqRaw r;
    RoU32 pq = RUE_PTR(RoU32, base, off + lane * 4u);
    RoU32 pg = RUE_PTR(RoU32, base, off + 128u + lane * 4u);
    RoU8 ph = RUE_PTR(RoU8, base, off + 256u + lane);
    RoU8 pc = RUE_PTR(RoU8, base, off + 288u + lane);
    RoU16 pd = RUE_PTR(RoU16, base, off + 320u + (lane >> 3) * 2u);
    r.q = uvec4(pq.v[0], pg.v[0], 0u, 0u);
    r.m = uvec4(uint(ph.v[0]), uint(pc.v[0]), uint(pd.v[0]), 0u);
    return r;
}
#else
#error "PF_V2: no loader for this type"
#endif

// ---- PF_SBC: the small planes (one record per super-block of 8 sub-blocks: d, scales, or one byte per sub-block: qh) are read ONCE per super-block (every fourth chunk)
// instead of with three more load instructions per chunk; the per-chunk loads are the two big planes only (the number of load instructions per sub-block drops
// from 5 to 2 + 3 / 4, and every load instruction of the small planes serves four chunks). Types IQ3_S, IQ4_XS, IQ3_XXS, IQ2_XXS.
#if PF_SBC
#if IQ_T == IQ_IQ3S
uvec4 pf_ldq(uint64_t base, uint off, uint lane) {
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, base, off + 256u + lane * 4u);
    const uvec2 qs = pq.v[0];
    return uvec4(qs, ps.v[0], 0u);
}
uvec4 pf_ldsb(uint64_t base, uint off, uint s) {         // s = lane >> 3: the super-block of the tile
    RoU32x2 ph = RUE_PTR(RoU32x2, base, off + 392u + s * 8u);
    RoU32 pc = RUE_PTR(RoU32, base, off + 424u + s * 4u);
    RoU16 pd = RUE_PTR(RoU16, base, off + 384u + s * 2u);
    const uvec2 qh = ph.v[0];
    return uvec4(qh, uint(pd.v[0]), pc.v[0]);
}
IqRaw pf_mk(uvec4 q, uvec4 sb, uint lane) {
    IqRaw r;
    r.q = q;
    const uint i8 = lane & 7u;
    r.m = uvec4((((i8 < 4u) ? sb.x : sb.y) >> (8u * (i8 & 3u))) & 255u, (sb.w >> (8u * (i8 >> 1))) & 255u, sb.z, 0u);
    return r;
}
#elif IQ_T == IQ_IQ4XS
uvec4 pf_ldq(uint64_t base, uint off, uint lane) { return RUE_PTR(RoV4, base, off + lane * 16u).v[0]; }
uvec4 pf_ldsb(uint64_t base, uint off, uint s) {
    RoU16 pd = RUE_PTR(RoU16, base, off + 512u + s * 2u);
    RoU16 ph = RUE_PTR(RoU16, base, off + 520u + s * 2u);
    RoU32 pl = RUE_PTR(RoU32, base, off + 528u + s * 4u);
    return uvec4(uint(pd.v[0]), uint(ph.v[0]), pl.v[0], 0u);
}
IqRaw pf_mk(uvec4 q, uvec4 sb, uint lane) {
    IqRaw r;
    r.q = q;
    r.m = uvec4(sb.x, sb.y, (sb.z >> (8u * ((lane & 7u) >> 1))) & 255u, 0u);
    return r;
}
#elif IQ_T == IQ_IQ3XXS
uvec4 pf_ldq(uint64_t base, uint off, uint lane) {
    RoU32x2 pq = RUE_PTR(RoU32x2, base, off + lane * 8u);
    RoU32 ps = RUE_PTR(RoU32, base, off + 256u + lane * 4u);
    const uvec2 qs = pq.v[0];
    return uvec4(qs, ps.v[0], 0u);
}
uvec4 pf_ldsb(uint64_t base, uint off, uint s) { return uvec4(uint(RUE_PTR(RoU16, base, off + 384u + s * 2u).v[0]), 0u, 0u, 0u); }
IqRaw pf_mk(uvec4 q, uvec4 sb, uint lane) { IqRaw r; r.q = q; r.m = uvec4(sb.x, 0u, 0u, 0u); return r; }
#elif IQ_T == IQ_IQ2XXS
uvec4 pf_ldq(uint64_t base, uint off, uint lane) {
    const uvec2 qs = RUE_PTR(RoU32x2, base, off + lane * 8u).v[0];
    return uvec4(qs, 0u, 0u);
}
uvec4 pf_ldsb(uint64_t base, uint off, uint s) { return uvec4(uint(RUE_PTR(RoU16, base, off + 256u + s * 2u).v[0]), 0u, 0u, 0u); }
IqRaw pf_mk(uvec4 q, uvec4 sb, uint lane) { IqRaw r; r.q = q; r.m = uvec4(sb.x, 0u, 0u, 0u); return r; }
#else
#error "PF_SBC: types IQ3_S, IQ4_XS, IQ3_XXS, IQ2_XXS only"
#endif
#define PF2_RAWT uvec4
#else
#define PF2_RAWT IqRaw
#endif

// ---- geometry ------------------------------------------------------------------------------------------------------------------------------
#define PF2_MAT(T, U) coopmat<T, gl_ScopeSubgroup, 16, 16, U>
const uint NW = NT / 32u;                                       // waves
const uint TT = TN / 16u;                                       // 16-token tiles of the item
#if PF_MODE == 0
const uint HR = 32u * PF_RBF;                                   // hidden rows per workgroup (gate rows 0 .. HR-1 and up rows HR .. 2 HR-1 of the staged weights)
const uint NHG = 2u * PF_RBF;                                   // row groups of 16 hidden rows
const uint NWT = 2u;                                            // weight tiles per wave: gate and up of the wave's 16 hidden rows
const uint NWG = NW / NHG;                                      // token groups (the waves are NHG row groups x NWG token groups)
#else
const uint NHG = 4u * PF_RBF;                                   // row groups of 16 output rows
const uint NWT = NW >= NHG ? 1u : NHG / NW;                     // 16-row weight tiles per wave
const uint NWG = NW >= NHG ? NW / NHG : 1u;                     // token groups
#endif
const uint NTT = TT / NWG;                                      // token tiles per wave
#if PF_MODE == 0
#define PF2_NTM_N 2                                             // most token tiles per wave this kernel is built for (TN <= 64)
#else
#define PF2_NTM_N 4
#endif
#define PF2_NTM uint(PF2_NTM_N)
#define PF2_NWM 2u                                              // most weight tiles per wave
const uint NACC = PF2_NWM * PF2_NTM;

shared vec4 sad4[2][TN * NSB / 4u];     // act32 scale per (token, sub-block) in the order the epilogue reads it: [sub-block][token tile][lm][8 floats of e]
shared uint spf[TN];                    // DOWN: flat pair row (token * 8 + slot) of the item's pair t
#define PF2_SADV(j, tile, lm, h) ((((j) * TT + (tile)) * 2u + (lm)) * 2u + (h))

const uint NACTV = TN * 2u * NSB;       // 16-byte activation loads per chunk
const uint NSCAL = TN * NSB;            // activation scales per chunk

#if PF_LAY
void pf2_stage_w(uint nb, uint row, uint sbl, PfDec d) {
    sw[nb][(sbl * 2u) * PPW + row] = d.lo;
    sw[nb][(sbl * 2u + 1u) * PPW + row] = d.hi;
#if PF_PER16
    swm[nb][row * NSB + sbl] = uvec2(floatBitsToUint(d.ds), d.isp);
#else
    swm[nb][row * NSB + sbl] = d.ds;
#endif
}
#define PF2_STAGEW(nb, row, sbl, d) pf2_stage_w(nb, row, sbl, d)
#define PF2_STAGEA(nb, idx, v) sa[nb][((idx) % (2u * NSB)) * PPA + (idx) / (2u * NSB)] = (v)
#else
#define PF2_STAGEW(nb, row, sbl, d) pf_stage_w(nb, row, sbl, d)
#define PF2_STAGEA(nb, idx, v) sa[nb][((idx) / (2u * NSB)) * RS + (idx) % (2u * NSB)] = (v)
#endif

#if PF_SBC
#define PF2_RAWIQ(r, u, chunk, l) pf_mk(r, ((((chunk) >> 2) & 1u) == 0u) ? sbA[u] : sbB[u], l)
#else
#define PF2_RAWIQ(r, u, chunk, l) (r)
#endif
#if (PF_CTRL & 1) != 0
PfDec pf2_nodec(IqRaw r) { PfDec d; d.lo = r.q; d.hi = r.m; d.ds = uintBitsToFloat(r.m.z); d.isp = r.m.y; return d; }
#define PF2_DECR(r, u, chunk, l) pf2_nodec(PF2_RAWIQ(r, u, chunk, l))
#else
#define PF2_DECR(r, u, chunk, l) pf_decode(PF2_RAWIQ(r, u, chunk, l), l)
#endif

void main() {
    const uint tid = gl_LocalInvocationID.x;
    const uint lane = gl_SubgroupInvocationID;
    const uint wave = subgroupBroadcastFirst(tid >> 5);
    const uint item = gl_WorkGroupID.y;
    if (item >= RUE_PTR(RoU32, pc.ctrl, 0u).v[0]) return;          // uniform over the workgroup
    const uvec4 it = RUE_PTR(RoV4, pc.items, item * 16u).v[0];
    const uint expert = subgroupBroadcastFirst(it.x), p0 = subgroupBroadcastFirst(it.y), n = subgroupBroadcastFirst(it.z);
    const uint nm1 = max(n, 1u) - 1u;
    const uint xb = gl_WorkGroupID.x;

    // ---- per-thread addresses (all constant over the K loop) ----
    // weights: NDEC (row, sub-block) decodes per thread; waves beyond the 64 * NSB decodes of a chunk do not decode (uniform)
    const bool dec_wave = (NT <= PF_WR * NSB) || (wave * 32u < PF_WR * NSB);
    uint64_t wbase[NDEC];
    uint wg0[NDEC], wrow[NDEC], wsb[NDEC];
    const uint eoff = expert * TILE_BYTES_PER_EXPERT;
    [[unroll]] for (uint u = 0u; u < NDEC; u++) {
        const uint idx = min(tid + NT * u, PF_WR * NSB - 1u);
        const uint row = idx / NSB;
        wrow[u] = row;
        wsb[u] = idx % NSB;
#if PF_MODE == 0
        const uint mrow = HR * xb + (row & (HR - 1u));
        wbase[u] = (wave * 32u + NT * u) < HR * NSB ? pc.w0 : pc.w1;        // rows 0 .. HR-1 gate, HR .. 2 HR-1 up: uniform per wave
#else
        const uint mrow = PF_WR * xb + row;
        wbase[u] = pc.w0;
#endif
        wg0[u] = mrow * SBR + wsb[u];
    }

    PF2_RAWT raw0[NDEC], raw1[NDEC];
#if PF_SBC
    uvec4 sbA[NDEC], sbB[NDEC];             // small planes of the super-block of the chunks in flight (even / odd super-block index)
#endif
    uvec4 av0[NAV], av1[NAV];
    float adv0[NAD], adv1[NAD];
    uint aoff[NAV], soff[NAV], doff[NAD], sadv[NAD], sadc[NAD];

#if PF_MODE == 0
#define PF2_XQ pc.xq
#define PF2_XD pc.xd
#else
#define PF2_XQ pc.hq
#define PF2_XD pc.hd
#endif
#if PF_SBC
#define PF2_LOADW(raw, c)                                                                                                                       \
    {                                                                                                                                           \
        if (dec_wave) {                                                                                                                         \
            [[unroll]] for (uint u = 0u; u < NDEC; u++) {                                                                                       \
                const uint g = wg0[u] + (c) * NSB;                                                                                              \
                const uint toff = ((PF_CTRL & 64) != 0) ? eoff : eoff + (g >> 5) * IQ_TILE_BYTES;                                               \
                if ((PF_CTRL & 32) != 0) raw[u] = uvec4(g, g + 1u, g + 2u, g + 3u);                                                             \
                else raw[u] = pf_ldq(wbase[u], toff, g & 31u);                                                                                   \
                if ((((c) & 3u) == 0u)) {                                                                                                       \
                    const uvec4 sbv = ((PF_CTRL & 32) != 0) ? uvec4(g + 5u, 0x3c00u, 0x3c00u, 7u) : pf_ldsb(wbase[u], toff, (g & 31u) >> 3);    \
                    if (((((c) >> 2) & 1u)) == 0u) sbA[u] = sbv; else sbB[u] = sbv;                                                             \
                }                                                                                                                               \
            }                                                                                                                                   \
        }                                                                                                                                       \
    }
#else
#define PF2_LOADW(raw, c)                                                                                                                       \
    {                                                                                                                                           \
        if (dec_wave) {                                                                                                                         \
            [[unroll]] for (uint u = 0u; u < NDEC; u++) {                                                                                       \
                const uint g = wg0[u] + (c) * NSB;                                                                                              \
                if ((PF_CTRL & 32) != 0) { raw[u].q = uvec4(g, g + 1u, g + 2u, g + 3u); raw[u].m = uvec4(g + 5u, 0x3c00u, 0x3c00u, 7u); }              \
                else if ((PF_CTRL & 64) != 0) raw[u] = pf_ld(wbase[u], eoff, g & 31u);                                                           \
                else raw[u] = pf_ld(wbase[u], eoff + (g >> 5) * IQ_TILE_BYTES, g & 31u);                                                         \
            }                                                                                                                                   \
        }                                                                                                                                       \
    }
#endif
#define PF2_LOADA(av, adv, c)                                                                                                                   \
    {                                                                                                                                           \
        [[unroll]] for (uint u = 0u; u < NAV; u++) av[u] = ((PF_CTRL & 8) != 0) ? uvec4(c) : RUE_PTR(RoV4, PF2_XQ, aoff[u] + (c) * (32u * NSB)).v[0];  \
        [[unroll]] for (uint u = 0u; u < NAD; u++) adv[u] = ((PF_CTRL & 8) != 0) ? float(c + 1u) : RUE_PTR(RoF32, PF2_XD, doff[u] + (c) * (4u * NSB)).v[0]; \
    }
#define PF2_LOAD(raw, av, adv, c) { PF2_LOADW(raw, c) PF2_LOADA(av, adv, c) }

    // the first two chunks of weights go out before anything else is computed (they need the expert only)
    PF2_LOADW(raw0, 0u)
    PF2_LOADW(raw1, 1u)
    // activation columns: the token of every load (GU: through the pair list, one global read per thread and load; DOWN: the column is the sorted pair itself)
    [[unroll]] for (uint u = 0u; u < NAV; u++) {
        const uint idx = min(tid + NT * u, NACTV - 1u);
        const uint t = min(idx / (2u * NSB), nm1);
#if PF_MODE == 0
        const uint col = RUE_PTR(RoU32, pc.pair, (p0 + t) * 4u).v[0] >> 3;
#else
        const uint col = p0 + t;
#endif
        aoff[u] = col * KDIM + (idx % (2u * NSB)) * 16u;
        soff[u] = tid + NT * u;
    }
    [[unroll]] for (uint u = 0u; u < NAD; u++) {
        const uint idx = min(tid + NT * u, NSCAL - 1u);
        const uint t = idx / NSB, j = idx % NSB;
#if PF_MODE == 0
        const uint col = RUE_PTR(RoU32, pc.pair, (p0 + min(t, nm1)) * 4u).v[0] >> 3;
#else
        const uint col = p0 + min(t, nm1);
#endif
        doff[u] = (col * SBR + j) * 4u;
        const uint e = (t >> 1) & 7u;
        sadv[u] = PF2_SADV(j, t >> 4, t & 1u, e >> 2);
        sadc[u] = e & 3u;
    }
    PF2_LOADA(av0, adv0, 0u)
    PF2_LOADA(av1, adv1, 1u)

    iq_tbl_init(tid, NT);
#if PF_MODE == 1
    for (uint i = tid; i < TN; i += NT) spf[i] = RUE_PTR(RoU32, pc.pair, (p0 + min(i, nm1)) * 4u).v[0];
#endif
#define PF2_STAGE(nb, raw, av, adv, chunk)                                                                                                      \
    {                                                                                                                                           \
        if (dec_wave) {                                                                                                                         \
            [[unroll]] for (uint u = 0u; u < NDEC; u++)                                                                                         \
                PF2_STAGEW(nb, wrow[u], wsb[u], PF2_DECR(raw[u], u, chunk, (wg0[u] + (chunk) * NSB) & 31u));                                   \
        }                                                                                                                                       \
        [[unroll]] for (uint u = 0u; u < NAV; u++) {                                                                                            \
            if (NT * (u + 1u) <= NACTV || soff[u] < NACTV) PF2_STAGEA(nb, soff[u], av[u]);                                                           \
        }                                                                                                                                       \
        [[unroll]] for (uint u = 0u; u < NAD; u++) {                                                                                            \
            if (NT * (u + 1u) <= NSCAL || tid + NT * u < NSCAL) sad4[nb][sadv[u]][sadc[u]] = adv[u];                                            \
        }                                                                                                                                       \
    }

    barrier();      // codebooks (and the pair rows of DOWN) in shared memory
    PF2_STAGE(0u, raw0, av0, adv0, 0u)
    barrier();

    const uint lm = lane >> 4, ln = lane & 15u;                 // accumulator element e <-> row 2e + lm, column ln
#if PF_MODE == 0
    const uint hg = wave % NHG;
    const uint wtb = 0u;
    const uint tt0 = (wave / NHG) * NTT;                        // first token tile of the wave
#define PF2_WTROW(i) ((i) == 0u ? 16u * hg : HR + 16u * hg)     // gate rows, up rows of the wave's hidden rows
#else
    const uint wtb = (wave % NHG) * NWT;                        // first 16-row weight tile of the wave
    const uint tt0 = NW >= NHG ? (wave / NHG) * NTT : 0u;
#define PF2_WTROW(i) (16u * (wtb + (i)))
#endif
    const bool wave_live = tt0 * 16u < n;                       // uniform: some token of this wave's tiles exists

    PF2_MAT(float, gl_MatrixUseAccumulator) accf[NACC];
    [[unroll]] for (uint i = 0u; i < NACC; i++) accf[i] = PF2_MAT(float, gl_MatrixUseAccumulator)(0.0);
    const uint nj = min(NTT, (n + 15u) / 16u - min(tt0, (n + 15u) / 16u));      // valid token tiles of this wave (uniform; >= 1 when wave_live)
#if (PF_CTRL & 2) != 0
    PF2_MAT(int32_t, gl_MatrixUseAccumulator) acci[NACC];
    [[unroll]] for (uint i = 0u; i < NACC; i++) acci[i] = PF2_MAT(int32_t, gl_MatrixUseAccumulator)(0);
#endif

    [[dont_unroll]] for (uint c0 = 0u; c0 < NCH; c0 += 2u) {
      [[unroll]] for (uint cc = 0u; cc < 2u; cc++) {
        const uint c = c0 + cc;
        const uint b = cc;
        if (c + 2u < NCH) {
            if (cc == 0u) { PF2_LOAD(raw0, av0, adv0, c + 2u) }
            else { PF2_LOAD(raw1, av1, adv1, c + 2u) }
        }
        // ---- products of chunk c ----
        if (wave_live) {
            if (nj >= 4u) {
#if PF2_NTM_N >= 4
#define PF2_NJ 4u
#include "pf_moe_v2_prod.glsl"
#undef PF2_NJ
#endif
            } else if (nj == 3u) {
#if PF2_NTM_N >= 4
#define PF2_NJ 3u
#include "pf_moe_v2_prod.glsl"
#undef PF2_NJ
#endif
            } else if (nj == 2u) {
#define PF2_NJ 2u
#include "pf_moe_v2_prod.glsl"
#undef PF2_NJ
            } else {
#define PF2_NJ 1u
#include "pf_moe_v2_prod.glsl"
#undef PF2_NJ
            }
        }
        // ---- decode chunk c + 1 into the other buffer ----
        if (c + 1u < NCH) {
            if (cc == 0u) { PF2_STAGE(1u, raw1, av1, adv1, c + 1u) }
            else { PF2_STAGE(0u, raw0, av0, adv0, c + 1u) }
        }
        barrier();
      }
    }

    // ---- epilogue ----
#if (PF_CTRL & 2) != 0
    [[unroll]] for (uint i = 0u; i < NACC; i++)
        [[unroll]] for (uint e = 0u; e < 8u; e++) accf[i][e] = float(acci[i][e]);
#endif
#if PF_MODE == 0
    // h = silu(g) * u -> LDS floats (the weight / activation buffers, free now) -> one act32 block (32 hidden values) per (token, block, wave)
#if PF_RBF == 1
#define PF2_SCR sa
#define PF2_SCRN (TN * RS)   // (old layout only)
#else
#define PF2_SCR sw
#define PF2_SCRN (PF_WR * RS)
#endif
#if PF_LAY
// scratch tile of 32 tokens per buffer ([token][HR] f32): no division by a buffer size that is not a power of two
#define PF2_SCR_W(tk, col, val) PF2_SCR[(tk) >> 5][((((tk) & 31u) * HR + (col)) >> 2)][(col) & 3u] = (val)
#define PF2_SCR_R(tk, col) PF2_SCR[(tk) >> 5][((((tk) & 31u) * HR + (col)) >> 2)][(col) & 3u]
#else
#define PF2_SCR_W(tk, col, val) PF2_SCR[(((tk) * HR + (col)) >> 2) / PF2_SCRN][(((tk) * HR + (col)) >> 2) % PF2_SCRN][(col) & 3u] = (val)
#define PF2_SCR_R(tk, col) PF2_SCR[(((tk) * HR + (col)) >> 2) / PF2_SCRN][(((tk) * HR + (col)) >> 2) % PF2_SCRN][(col) & 3u]
#endif
    if (wave_live) {
        [[unroll]] for (uint j = 0u; j < PF2_NTM; j++)
            if (j < nj)
              [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const float g = accf[j][e], u = accf[PF2_NTM + j][e];
                const float h = (g / (1.0 + exp(-g))) * u;
                PF2_SCR_W((tt0 + j) * 16u + 2u * e + lm, 16u * hg + ln, floatBitsToUint(h));
            }
    }
    barrier();
    for (uint q = wave; q < n * PF_RBF; q += NW) {
        const uint t = q / PF_RBF, bl = q % PF_RBF;
        const float v = uintBitsToFloat(PF2_SCR_R(t, 32u * bl + lane));
        Act32Out o = act32_block(v);
#if (PF_CTRL & 16) != 0
        if (o.d == -1.0)
#endif
        act32_store(o, pc.hq, pc.hd, pc.hs, (p0 + t) * 16u + xb * PF_RBF + bl);
    }
#else
#if PF_VST
    // DOWN, vector stores (PF_RBF 1, 64 pairs, 4 waves of one 16-row tile each): the wave tiles go to shared memory as [token][64 rows] f32, one 16-token
    // tile per buffer (the free weight buffers sw[0..1], then the activation buffers sa[0..1]: 256 uvec4 each), then every thread stores 16 bytes: one
    // wave-wide store writes two 256-byte token segments in full
    if (wave_live) {
        [[unroll]] for (uint j = 0u; j < PF2_NTM; j++)
            if (j < nj)
              [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const uint vi = (2u * e + lm) * 16u + 4u * wtb + (ln >> 2);
                const uint val = floatBitsToUint(accf[j][e]);
                if (j < 2u) sw[j][vi][ln & 3u] = val;
                else sa[j - 2u][vi][ln & 3u] = val;
            }
    }
    barrier();
    for (uint q = tid; q < n * 16u; q += NT) {
        const uint t = q >> 4, quad = q & 15u;
        const uint vi = (t & 15u) * 16u + quad;
        uvec4 w;
        if ((t >> 4) < 2u) w = sw[t >> 4][vi];
        else w = sa[(t >> 4) - 2u][vi];
#if (PF_CTRL & 16) != 0
        if (w.x == 0x7fc00001u)
#endif
        RUE_PTR(RwV4, pc.out_pair, (spf[t] * 2048u + 64u * xb + quad * 4u) * 4u).v[0] = w;
    }
#else
    if (wave_live) {
        [[unroll]] for (uint j = 0u; j < PF2_NTM; j++)
            if (j < nj)
              [[unroll]] for (uint e = 0u; e < 8u; e++) {
                const uint tk = (tt0 + j) * 16u + 2u * e + lm;
                if (tk < n) {
                    const uint pflat = spf[tk];
                    [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
                        if (i < NWT) {
                            const float val = accf[i * PF2_NTM + j][e];
#if (PF_CTRL & 16) != 0
                            if (val == -1.0e30)
#endif
                            RUE_PTR(RwF32, pc.out_pair, (pflat * 2048u + PF_WR * xb + PF2_WTROW(i) + ln) * 4u).v[0] = val;
                        }
                }
            }
    }
#endif
#endif
}
#endif
