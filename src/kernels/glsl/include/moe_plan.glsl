// moe_plan.glsl: the routing of a verification window, computed once per layer by ONE workgroup (docs/DESIGN-windows.md 4.2).
//
// Used by moe_plan.comp (a stage of its own) and by mv_f.comp (spec PLAN: the last workgroup of the router product to finish computes it in the router stage itself).
// Include after rue_bda.glsl. The includer defines, before the include:
//   MP_COLS   columns of the window (1..16; a constant expression)
//   MP_ON     constant expression: false = the shared arrays shrink to one word (the function is then never called)
//
//   ids[c][8], wts[c][8]   the top-8 expert ids of column c (ranked, ties to the lowest index) and their softmax weights: the words of moe_gu at COLS = 1 (top8.glsl, the same
//                          calls, the same operations)
//   plan[r] (16 bytes), r = 0 .. 8 * COLS - 1: the U distinct experts of the window in canonical order (column-major, slot-minor, by first occurrence), then the unused entries
//     word 0  the expert id of rank r (r < U), else 0xFFFFFFFF
//     word 1  nibbles of the columns 0..7: nibble c = 1 + the slot in which column c selected this expert, 0 = column c did not select it
//     word 2  the same for the columns 8..15
//     word 3  U
// The work is O(COLS): every (column, slot) pair enters its position and its nibble in two tables of 256 experts in shared memory, the first position wins. Any workgroup size
// that is a multiple of 32 (a wave takes the columns wave, wave + NW, ...). The logits of column c are at c * 1,024 bytes (the column stride of the router stage).
#ifndef MOE_PLAN_GLSL
#define MOE_PLAN_GLSL
#include "top8.glsl"

shared uint mp_first[MP_ON ? 256u : 1u];                              // expert -> lowest pair index c * 8 + s that selected it
shared uint mp_nib[MP_ON ? 256u * ((MP_COLS + 7u) / 8u) : 1u];        // expert -> nibbles (columns 0..7, then 8..15)
shared uint mp_mask[4];                                               // bit c * 8 + s: this pair is the first occurrence of its expert

// plain (not readonly) views: the loads stay ordered behind the caller's memory barrier
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer MpF4 { vec4 v[]; };

// Order-preserving unsigned key of a logit: a > b as floats <=> key(a) > key(b); NaN counts as -infinity, -0 as +0 (the order of top8_select()); every key is > 0, 0 = taken.
uint mp_key(float v) {
    const uint b = isnan(v) ? 0xFF800000u : v == 0.0 ? 0u : floatBitsToUint(v);
    return (b & 0x80000000u) != 0u ? ~b : b | 0x80000000u;
}
float mp_unkey(uint k) { return uintBitsToFloat((k & 0x80000000u) != 0u ? k & 0x7FFFFFFFu : ~k); }

// every thread of the workgroup calls it (uniform control flow)
void moe_plan_make(uint64_t logits, uint64_t ids_a, uint64_t wts_a, uint64_t plan_a) {
    const uint lane = gl_SubgroupInvocationID;
    const uint NWV = gl_WorkGroupSize.x / 32u;
    const uint wave = gl_LocalInvocationID.x >> 5;
    const uint CPW = (MP_COLS + NWV - 1u) / NWV;
    const uint NP = 8u * MP_COLS;
    vec4 la[CPW], lb[CPW];
    [[unroll]] for (uint k = 0u; k < CPW; k++) {
        const uint c = wave + k * NWV;
        if (c < MP_COLS) { MpF4 lp = MpF4(logits + uint64_t(c * 1024u + lane * 32u)); la[k] = lp.v[0]; lb[k] = lp.v[1]; }
    }
    for (uint i = gl_LocalInvocationID.x; i < 256u; i += gl_WorkGroupSize.x) {
        mp_first[i] = 0xFFFFFFFFu;
        mp_nib[i] = 0u;
        if (MP_COLS > 8u) mp_nib[256u + i] = 0u;
    }
    if (gl_LocalInvocationID.x < 4u) mp_mask[gl_LocalInvocationID.x] = 0u;
    barrier();
    // The selection of top8_select() (descending, equal logits: lowest index first) for all columns of the wave at once: this workgroup runs alone at the end of its stage, so its LATENCY
    // counts. The rounds of the columns are interleaved, the lane's best of 8 is a tournament of depth 3 (a tie keeps the lower index), across the lanes the lowest lane wins a tie.
    uint mine[CPW];
    uint key[CPW * 8u], idsv[CPW * 8u];
    float valv[CPW * 8u];
    [[unroll]] for (uint k = 0u; k < CPW; k++) {
        key[k * 8u] = mp_key(la[k].x); key[k * 8u + 1u] = mp_key(la[k].y); key[k * 8u + 2u] = mp_key(la[k].z); key[k * 8u + 3u] = mp_key(la[k].w);
        key[k * 8u + 4u] = mp_key(lb[k].x); key[k * 8u + 5u] = mp_key(lb[k].y); key[k * 8u + 6u] = mp_key(lb[k].z); key[k * 8u + 7u] = mp_key(lb[k].w);
    }
    [[unroll]] for (uint r = 0u; r < 8u; r++) {
        uint bk[CPW * 4u], bi[CPW * 4u];
        [[unroll]] for (uint j = 0u; j < CPW * 4u; j++) {
            const uint a = key[2u * j], b = key[2u * j + 1u];
            bi[j] = b > a ? 2u * (j & 3u) + 1u : 2u * (j & 3u);
            bk[j] = max(a, b);
        }
        uint gm[CPW];
        [[unroll]] for (uint k = 0u; k < CPW; k++) {
            const uint i01 = bk[k * 4u + 1u] > bk[k * 4u] ? bi[k * 4u + 1u] : bi[k * 4u], i23 = bk[k * 4u + 3u] > bk[k * 4u + 2u] ? bi[k * 4u + 3u] : bi[k * 4u + 2u];
            const uint k01 = max(bk[k * 4u], bk[k * 4u + 1u]), k23 = max(bk[k * 4u + 2u], bk[k * 4u + 3u]);
            bi[k * 4u] = k23 > k01 ? i23 : i01;
            bk[k * 4u] = max(k01, k23);
            gm[k] = subgroupMax(bk[k * 4u]);
        }
        [[unroll]] for (uint k = 0u; k < CPW; k++) {
            const uint win = subgroupBallotFindLSB(subgroupBallot(bk[k * 4u] == gm[k]));
            idsv[k * 8u + r] = 8u * win + subgroupShuffle(bi[k * 4u], win);
            valv[k * 8u + r] = mp_unkey(gm[k]);
            const uint gone = lane == win ? bi[k * 4u] : 8u;
            [[unroll]] for (uint i = 0u; i < 8u; i++) key[k * 8u + i] = gone == i ? 0u : key[k * 8u + i];
        }
    }
    [[unroll]] for (uint k = 0u; k < CPW; k++) {
        const uint c = wave + k * NWV;
        mine[k] = 0u;
        if (c < MP_COLS) {
            uint ids[8];
            float vals[8], w[8];
            [[unroll]] for (uint r = 0u; r < 8u; r++) { ids[r] = idsv[k * 8u + r]; vals[r] = valv[k * 8u + r]; }
            top8_weights(vals, w);
            uint e = 0u;
            float we = 0.0;
            [[unroll]] for (uint r = 0u; r < 8u; r++) if (lane == r) { e = ids[r]; we = w[r]; }
            mine[k] = e;
            if (lane < 8u) {
                RUE_PTR(RwU32, ids_a, (c * 8u + lane) * 4u).v[0] = e;
                RUE_PTR(RwF32, wts_a, (c * 8u + lane) * 4u).v[0] = we;
                atomicMin(mp_first[e & 255u], c * 8u + lane);
                atomicOr(mp_nib[(c >> 3) * 256u + (e & 255u)], (lane + 1u) << (4u * (c & 7u)));
            }
        }
    }
    barrier();
    bool first[CPW];
    [[unroll]] for (uint k = 0u; k < CPW; k++) {
        const uint c = wave + k * NWV;
        first[k] = false;
        if (c < MP_COLS && lane < 8u) {
            first[k] = mp_first[mine[k] & 255u] == c * 8u + lane;
            if (first[k]) atomicOr(mp_mask[c >> 2], 1u << (8u * (c & 3u) + lane));
        }
    }
    barrier();
    const uvec4 m = uvec4(mp_mask[0], mp_mask[1], mp_mask[2], mp_mask[3]);
    const uint U = uint(bitCount(m.x) + bitCount(m.y) + bitCount(m.z) + bitCount(m.w));
    [[unroll]] for (uint k = 0u; k < CPW; k++) {
        const uint c = wave + k * NWV;
        if (c < MP_COLS && lane < 8u) {
            const uint y = c * 8u + lane, q = y >> 5;
            const uvec4 below = uvec4(q > 0u ? m.x : 0u, q > 1u ? m.y : 0u, q > 2u ? m.z : 0u, 0u);
            const uint mq = q == 0u ? m.x : q == 1u ? m.y : q == 2u ? m.z : m.w;
            const uint rank = uint(bitCount(below.x) + bitCount(below.y) + bitCount(below.z) + bitCount(mq & ((1u << (y & 31u)) - 1u)));   // distinct experts before pair y
            uvec4 ent = uvec4(0xFFFFFFFFu, 0u, 0u, U);
            uint pos = NP - 1u - (y - rank);   // a repeated expert: its pair fills one of the unused entries, from the end
            if (first[k]) {
                const uint e = mine[k] & 255u;
                pos = rank;
                ent = uvec4(e, mp_nib[e], 0u, U);
                if (MP_COLS > 8u) ent.z = mp_nib[256u + e];
            }
            RwU32 pw = RUE_PTR(RwU32, plan_a, pos * 16u);
            pw.v[0] = ent.x; pw.v[1] = ent.y; pw.v[2] = ent.z; pw.v[3] = ent.w;
        }
    }
}
#endif
