// head_q6.glsl: the Q6_K output-head row dot products shared by head_pre, head_exact and head_rescore.
//
// Weight layout ("split head", row-contiguous, see defs/head_common.hpp for the host-side builder):
//   pre  row (656 B): hi2 [512] = qh bytes of the 8 super-blocks (64 B each, GGUF order) | scales [128] = int8 sc[16] per super-block |
//                     d [16] = 8 x f16 (one per super-block)
//   low  row (1024 B): ql bytes of the 8 super-blocks (128 B each, GGUF order)
//   b3   row (256 B): bit 3 of every 4-bit quant, 8 bytes per lane (only read by the 3-bit preselector)
// A wave32 handles ONE row; lane = sb * 4 + j (sb = super-block 0..7, j = 0..3, h = j >> 1 = half, lh = j & 1 = 16-weight half of
// the 32 positions l): the lane owns the 64 weights y = 128 h + 32 k + 16 lh + t (k = 0..3, t = 0..15) of its super-block.
// With qh word i (bytes 16 lh + 4 i .. +3 of the half) and qlA / qlB (ql bytes l and l + 32) the 4 consecutive weights of word i and
// field k are  q = ((ql{A,B}[i] >> 4 (k >> 1)) & 0x0F0F0F0F) | (((qh[i] >> 2 k) & 0x03030303) << 4),   k even -> A, k odd -> B.
//
// Activation (act32, DESIGN 4) of column c is read from LDS in per-lane slices: xs[(c * 32 + lane) * 6 + slot]
//   slot 0..3: the 16 int8 values of field k as 4 uints; slot 4: the 4 block scales dx[8 sb + 4 h + k] (float bits);
//   slot 5: the 4 half-block sums s[16 sb + 8 h + 2 k + lh] (int).
//
// Arithmetic of one lane (the CPU reference in head_common.hpp does exactly this, in this order):
//   exact:  acc = 0; for k: v = sc_k * (isum_k - 32 * s_k); acc = fma(float(v), dx_k, acc);   lane = d_sb * acc
//   pre2:   v = sc_k * (32 * A_k - 49 * s_k)   (A_k = sum of hi2 * x; weights ~ 16 hi2 - 24.5),  lane = (d_sb * acc) * 0.5
//   pre3:   v = sc_k * (16 * A_k - 57 * s_k)   (hi3 = 2 hi2 + b3; weights ~ 8 hi3 - 28.5),     lane = (d_sb * acc) * 0.5
//   row = butterfly sum over the 32 lanes (xor 16, 8, 4, 2, 1), all lanes hold the result.
// Needs: rue_bda.glsl, a spec constant COLS before this include, wave32 pipelines.
#ifndef RUE_HEAD_Q6_GLSL
#define RUE_HEAD_Q6_GLSL

// The including shader enables, BEFORE its first declaration: GL_EXT_integer_dot_product, GL_EXT_control_flow_attributes,
// GL_KHR_shader_subgroup_basic / shuffle / arithmetic (an #extension after a declaration is an error).

const uint HEAD_PRE_ROW = 656u, HEAD_LOW_ROW = 1024u, HEAD_B3_ROW = 256u;
const float HEAD_NEG_INF = uintBitsToFloat(0xFF800000u);
const uint HEAD_NO_ID = 0xFFFFFFFFu;
// a score used for selection: NaN -> -inf, -0 -> +0 (subgroupMax of +0 / -0 may return either; the lists must have one canonical zero)
float head_canon(float v) { return isnan(v) ? HEAD_NEG_INF : (v == 0.0 ? 0.0 : v); }

shared uvec4 head_xs[COLS * 32u * 6u];

// Fills head_xs for columns col0 .. col0 + COLS - 1 from the act32 arrays (column c: q at xq + c*2048 B, d at xd + c*256 B, s at xsum + c*512 B).
// Ends with a barrier.
void head_stage_x(uint64_t xq, uint64_t xd, uint64_t xsum, uint col0) {
    for (uint e = gl_LocalInvocationID.x; e < COLS * 32u * 6u; e += gl_WorkGroupSize.x) {
        uint slot = e % 6u, lane = (e / 6u) % 32u, c = e / 192u;
        uint sb = lane >> 2, j = lane & 3u, h = j >> 1, lh = j & 1u;
        uint cc = col0 + c;
        uvec4 v;
        if (slot < 4u) {
            RoV4 p = RUE_PTR(RoV4, xq, cc * 2048u + sb * 256u + 128u * h + 32u * slot + 16u * lh);
            v = p.v[0];
        } else if (slot == 4u) {
            RoV4 p = RUE_PTR(RoV4, xd, cc * 256u + (8u * sb + 4u * h) * 4u);
            v = p.v[0];
        } else {
            RoI32 p = RUE_PTR(RoI32, xsum, cc * 512u + (16u * sb + 8u * h + lh) * 4u);
            v = uvec4(uint(p.v[0]), uint(p.v[2]), uint(p.v[4]), uint(p.v[6]));
        }
        head_xs[e] = v;
    }
    barrier();
}

float head_wave_sum(float v) {
    v += subgroupShuffleXor(v, 16u);
    v += subgroupShuffleXor(v, 8u);
    v += subgroupShuffleXor(v, 4u);
    v += subgroupShuffleXor(v, 2u);
    v += subgroupShuffleXor(v, 1u);
    return v;
}

// The two uvec4 loads of the low part of a row, for the calling lane.
void head_load_low(uint64_t low, uint row, out uvec4 qa, out uvec4 qb) {
    uint lane = gl_SubgroupInvocationID;
    uint sb = lane >> 2, j = lane & 3u;
    uint off = row * HEAD_LOW_ROW + sb * 128u + 64u * (j >> 1) + 16u * (j & 1u);
    RoV4 pa = RUE_PTR(RoV4, low, off);
    RoV4 pb = RUE_PTR(RoV4, low, off + 32u);
    qa = pa.v[0];
    qb = pb.v[0];
}
// The loads of the pre part of a row: hi2 bytes (16 B), scales (8 B) and the word holding d of the super-block pair.
void head_load_pre(uint64_t pre, uint row, out uvec4 qh, out uvec2 scw, out uint dw) {
    uint lane = gl_SubgroupInvocationID;
    uint sb = lane >> 2, j = lane & 3u;
    uint base = row * HEAD_PRE_ROW;
    RoV4 ph = RUE_PTR(RoV4, pre, base + lane * 16u);
    RoU32x2 ps = RUE_PTR(RoU32x2, pre, base + 512u + sb * 16u + 8u * (j >> 1));
    RoU32 pd = RUE_PTR(RoU32, pre, base + 640u + (sb >> 1) * 4u);
    qh = ph.v[0];
    scw = ps.v[0];
    dw = pd.v[0];
}

float head_part_exact(uvec4 qh, uvec4 qa, uvec4 qb, uvec2 scw, uint dw, uint c) {
    const uint lane = gl_SubgroupInvocationID;
    const uint sb = lane >> 2, lh = lane & 1u;
    uvec4 dxu = head_xs[(c * 32u + lane) * 6u + 4u];
    uvec4 sxu = head_xs[(c * 32u + lane) * 6u + 5u];
    precise float acc = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uvec4 xw = head_xs[(c * 32u + lane) * 6u + k];
        uvec4 ql = (k & 1u) == 0u ? qa : qb;
        const uint sh = (k >> 1) * 4u;
        int isum = 0;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            uint q4 = ((ql[i] >> sh) & 0x0F0F0F0Fu) | (((qh[i] >> (2u * k)) & 0x03030303u) << 4);
            isum = dotPacked4x8AccSatEXT(int(q4), int(xw[i]), isum);
        }
        const uint bi = lh + 2u * k;
        int sc = bitfieldExtract(int(scw[bi >> 2]), int(8u * (bi & 3u)), 8);
        int v = sc * (isum - 32 * int(sxu[k]));
        acc = fma(float(v), uintBitsToFloat(dxu[k]), acc);
    }
    precise float dsb = unpackHalf2x16(dw)[sb & 1u];
    precise float r = dsb * acc;
    return r;
}

// The activation slice of the calling lane for column c (6 LDS reads). A window kernel loads it ONCE per column and uses it for every row in flight (RPW rows share it):
// re-reading it from LDS for every (row, column) is 3 KB of LDS traffic per row and column = about half of the cost of an added column of head_pre.
struct HeadAct {
    uvec4 xw[4];
    uvec4 dxu, sxu;
};
HeadAct head_act(uint c) {
    const uint lane = gl_SubgroupInvocationID;
    HeadAct a;
    a.dxu = head_xs[(c * 32u + lane) * 6u + 4u];
    a.sxu = head_xs[(c * 32u + lane) * 6u + 5u];
    [[unroll]] for (uint k = 0u; k < 4u; k++) a.xw[k] = head_xs[(c * 32u + lane) * 6u + k];
    return a;
}

// Approximate part from the hi2 plane (PB = 2) or hi2 + b3 plane (PB = 3; b3 = the 8 bytes of this lane), activation slice given.
float head_part_pre_a(uvec4 qh, uvec2 b3, uvec2 scw, uint dw, HeadAct act, uint PB) {
    const uint lane = gl_SubgroupInvocationID;
    const uint sb = lane >> 2, lh = lane & 1u;
    precise float acc = 0.0;
    [[unroll]] for (uint k = 0u; k < 4u; k++) {
        uvec4 xw = act.xw[k];
        int a = 0;
        [[unroll]] for (uint i = 0u; i < 4u; i++) {
            uint hi = (qh[i] >> (2u * k)) & 0x03030303u;
            if (PB == 3u) {
                uint nib = (b3[k >> 1] >> (16u * (k & 1u) + 4u * i)) & 0xFu;
                hi = (hi << 1) | ((nib * 0x00204081u) & 0x01010101u);
            }
            a = dotPacked4x8AccSatEXT(int(hi), int(xw[i]), a);
        }
        const uint bi = lh + 2u * k;
        int sc = bitfieldExtract(int(scw[bi >> 2]), int(8u * (bi & 3u)), 8);
        int v = PB == 3u ? sc * (16 * a - 57 * int(act.sxu[k])) : sc * (32 * a - 49 * int(act.sxu[k]));
        acc = fma(float(v), uintBitsToFloat(act.dxu[k]), acc);
    }
    precise float dsb = unpackHalf2x16(dw)[sb & 1u];
    precise float r = (dsb * acc) * 0.5;
    return r;
}

float head_part_pre(uvec4 qh, uvec2 b3, uvec2 scw, uint dw, uint c, uint PB) { return head_part_pre_a(qh, b3, scw, dw, head_act(c), PB); }

// ---- selection --------------------------------------------------------------------------------------------------
// Every lane holds 8 (value, id) slots; one round removes and returns the best slot of the whole wave (largest value, ties -> lowest id).
// NaN must have been replaced by HEAD_NEG_INF before. A result of HEAD_NEG_INF returns the id HEAD_NO_ID.
void head_wave_pick(inout float v[8], inout uint id[8], out float gv, out uint gid) {
    float mx = max(max(max(v[0], v[1]), max(v[2], v[3])), max(max(v[4], v[5]), max(v[6], v[7])));
    gv = subgroupMax(mx);
    uint c = HEAD_NO_ID;
    [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv) c = min(c, id[m]);
    gid = subgroupMin(c);
    [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv && id[m] == gid) v[m] = HEAD_NEG_INF;
    if (gv == HEAD_NEG_INF) gid = HEAD_NO_ID;
}

#endif
