// dec_k.glsl: decoders of the dense quantised weight types Q8_0, Q4_K, Q5_K, Q6_K against act32 activations, as GLSL
// functions other kernels can embed. Written from docs/FORMATS.md; the integer dot product is the packed
// 8-bit dot (v_dot4_i32_iu8 on RDNA3). The ideas (unit per lane, activation sums for the K-quant minimum terms) follow
// Citron's compact_dot / qwen4_* shaders and llama.cpp's mmvq (both MIT); no code is copied.
//
// INTERFACE (all functions are pure; nothing here touches shared memory or barriers)
//
//   A UNIT is the group of weights one lane processes at once:  Q8_0, Q4_K, Q5_K: 64 weights;  Q6_K: 128 weights.
//   A row of K weights has K/64 resp. K/128 units; unit u covers weights [64u, 64u+64) resp. [128u, 128u+128).
//
//   act32 activations (docs/DESIGN.md 4; kernels/support/act32.hpp) are three arrays per column: int8 q[K], float d[K/32],
//   int32 s[K/16] (sums of q over each half block of 16). dk_act64(xq, xd, xs, u) reads the 64 values of unit u (two
//   act32 blocks) into a DkAct64; a Q6_K unit takes two of them: units 2u and 2u+1 of the 64-weight grid.
//
//   Weights are loaded by   dk_load_<type>(row_address, unit)  into a small struct held in registers (issue ALL the
//   loads of several units first, then compute: this is what keeps enough loads in flight), turned into ready-to-dot
//   words ONCE per unit by dk_prep_<type>(W[, unit]) (-> DkP8 / DkP45 / DkP6) and consumed per column by
//     float dk_dot_<q8|q45|q6>(P, Act, float acc)  ->  acc + (the unit's contribution to the row dot product)
//   The caller owns the accumulation order across units (rows are summed over units in a fixed lane-strided order and
//   reduced across lanes by the caller), so a column's result never depends on COLS or on other columns (row-exact).
//
//   DK_LAYOUT (a `const uint` declared by the including file BEFORE this include; 0 = GGUF block layout, 1 = LTL-K
//   (src/quant/ltl_k.hpp)) selects the byte positions the loaders read from. `row_address` is the address of the row's
//   first byte (GGUF row = K/32*34 B for Q8_0 and K/256*{144,176,210} B for the K-quants; the LTL-K row has the same size).
//   Q6_K: the GGUF layout works (dword loads + funnel shifts, slow, kept for the layout experiment); production uses LTL-K; Q4_K/Q5_K: both; Q8_0: GGUF only; LTL-K needs K % 2048 == 0.
//
// FLOAT ARITHMETIC (fixed; the CPU emulation in defs/mv_k.cpp mirrors it operation by operation)
//   per 32-weight sub-block j of a unit with activation scale dx (float) and exact integer sums:
//     Q8_0:  acc = fma(d_w * dx, float(I), acc)                          I = sum q_w * q_x             (int32, exact)
//     Q4_K / Q5_K:  t = fma(d, float(sc * I), -(dmin * float(m * XS)));  acc = fma(dx, t, acc)
//                   I = sum q_w * q_x with q_w the unsigned 4/5-bit quant, XS = sum q_x (= s[2b] + s[2b+1]), sc, m the 6-bit
//                   scale and minimum of the sub-block; d, dmin the half scales converted to float
//     Q6_K, per act32 block (two 16-weight halves with int8 scales sc_a, sc_b):  A = sc_a * (Iu_a - 32 * S_a) + sc_b * (Iu_b - 32 * S_b)
//                   (all int32, exact: |A| <= 16,646,144 < 2^24), acc = fma(d * dx, float(A), acc);  Iu = sum q6u * q_x with q6u in 0..63
//   Every integer sum is exact in any order, so only the sequence of the float operations above matters.
#ifndef RUE_DEC_K_GLSL
#define RUE_DEC_K_GLSL

#extension GL_EXT_integer_dot_product : require
#extension GL_EXT_control_flow_attributes : require

// dot of four unsigned bytes of w with four signed bytes of x, added to acc (never saturates: sums stay below 2^24)
int dk_dotu(uint w, uint x, int acc) { return dotPacked4x8AccSatEXT(w, int(x), acc); }
// dot of four signed bytes with four signed bytes
int dk_dots(uint w, uint x, int acc) { return dotPacked4x8AccSatEXT(int(w), int(x), acc); }

const uint DK_M4 = 0x0F0F0F0Fu;
const uint DK_M1 = 0x01010101u;
const uint DK_M2 = 0x03030303u;

// ---- activations ---------------------------------------------------------------------------------------------------
struct DkAct64 {
    uvec4 q0, q1, q2, q3;   // 64 int8 values, 4 per uint: q0.x holds values 0..3
    vec2  d;                // scales of the two act32 blocks (values 0..31, 32..63)
    ivec4 s;                // sums over the four 16-value halves
};

// xq: address of the column's int8 array, xd: of its float scales, xs: of its int32 half-block sums; u: unit index (64 values)
DkAct64 dk_act64(uint64_t xq, uint64_t xd, uint64_t xs, uint u) {
    DkAct64 a;
    RoV4 pq = RUE_PTR(RoV4, xq, u * 64u);
    a.q0 = pq.v[0]; a.q1 = pq.v[1]; a.q2 = pq.v[2]; a.q3 = pq.v[3];
    RoU32x2 pd = RUE_PTR(RoU32x2, xd, u * 8u);
    uvec2 dd = pd.v[0];
    a.d = vec2(uintBitsToFloat(dd.x), uintBitsToFloat(dd.y));
    RoV4 ps = RUE_PTR(RoV4, xs, u * 16u);
    a.s = ivec4(ps.v[0]);
    return a;
}

// ---- Q8_0 (GGUF layout only): a unit is a PAIR of 34-byte blocks = 68 bytes = 17 dwords (row start must be 4-byte aligned) --------
struct DkW8 { uint w[17]; };

DkW8 dk_load_q8(uint64_t row, uint u) {
    DkW8 r;
    RoU32 p = RUE_PTR(RoU32, row, u * 68u);
    [[unroll]] for (uint j = 0; j < 17; j++) r.w[j] = p.v[j];
    return r;
}

// Decoding is split in two steps so that a kernel with several columns decodes a unit ONCE: dk_prep_<type>() turns the loaded
// registers into ready-to-dot byte-packed words (and the integer scales), dk_dot_<type>(P, act, acc) is then all that runs per column.
struct DkP8 { uint w0[8]; uint w1[8]; float d0, d1; };

DkP8 dk_prep_q8(DkW8 r) {
    DkP8 p;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        p.w0[j] = (r.w[j] >> 16) | (r.w[j + 1u] << 16);   // block 0: quants start at byte 2
        p.w1[j] = r.w[9u + j];                            // block 1: quants start at byte 36 = dword 9
    }
    p.d0 = unpackHalf2x16(r.w[0]).x;
    p.d1 = unpackHalf2x16(r.w[8]).y;
    return p;
}

float dk_dot_q8(DkP8 p, DkAct64 a, float acc) {
    uint x[16] = uint[16](a.q0.x, a.q0.y, a.q0.z, a.q0.w, a.q1.x, a.q1.y, a.q1.z, a.q1.w,
                          a.q2.x, a.q2.y, a.q2.z, a.q2.w, a.q3.x, a.q3.y, a.q3.z, a.q3.w);
    int i0 = 0, i1 = 0;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        i0 = dk_dots(p.w0[j], x[j], i0);
        i1 = dk_dots(p.w1[j], x[8u + j], i1);
    }
    acc = fma(p.d0 * a.d.x, float(i0), acc);
    acc = fma(p.d1 * a.d.y, float(i1), acc);
    return acc;
}

// The two float steps of a unit as data: acc = fma(t.x, t.y, acc); acc = fma(t.z, t.w, acc) is exactly what dk_dot_q8 / dk_dot_q45 do (the products and
// integer sums do not depend on acc). A kernel that splits the chain of one accumulator over two lanes ships these four floats to the lane that continues it.
vec4 dk_terms_q8(DkP8 p, DkAct64 a) {
    uint x[16] = uint[16](a.q0.x, a.q0.y, a.q0.z, a.q0.w, a.q1.x, a.q1.y, a.q1.z, a.q1.w,
                          a.q2.x, a.q2.y, a.q2.z, a.q2.w, a.q3.x, a.q3.y, a.q3.z, a.q3.w);
    int i0 = 0, i1 = 0;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        i0 = dk_dots(p.w0[j], x[j], i0);
        i1 = dk_dots(p.w1[j], x[8u + j], i1);
    }
    return vec4(p.d0 * a.d.x, float(i0), p.d1 * a.d.y, float(i1));
}

// ---- Q4_K / Q5_K: unit u = 4*sb + p (super-block sb, 32-byte quant group p = sub-blocks 2p, 2p+1) ------------------------------
struct DkW4 { uvec4 q0, q1, m; };               // 32 B of quants, 16 B header (half d, half dmin, scales[12])
struct DkW5 { uvec4 q0, q1, h0, h1, m; };       // + 32 B of high bits (qh)

DkW4 dk_load_q4(uint64_t row, uint u) {
    DkW4 w;
    if (DK_LAYOUT == 0u) {
        uint64_t blk = row + uint64_t((u >> 2) * 144u);
        RoV4 p = RUE_PTR(RoV4, blk, 16u + (u & 3u) * 32u);
        w.q0 = p.v[0]; w.q1 = p.v[1];
        RoV4 pm = RUE_PTR(RoV4, blk, 0u);
        w.m = pm.v[0];
    } else {
        uint64_t sec = row + uint64_t((u >> 5) * 1152u);
        uint ul = u & 31u;
        RoV4 p0 = RUE_PTR(RoV4, sec, ul * 16u);
        RoV4 p1 = RUE_PTR(RoV4, sec, 512u + ul * 16u);
        RoV4 pm = RUE_PTR(RoV4, sec, 1024u + (ul >> 2) * 16u);
        w.q0 = p0.v[0]; w.q1 = p1.v[0]; w.m = pm.v[0];
    }
    return w;
}

DkW5 dk_load_q5(uint64_t row, uint u) {
    DkW5 w;
    if (DK_LAYOUT == 0u) {
        uint64_t blk = row + uint64_t((u >> 2) * 176u);
        RoV4 p = RUE_PTR(RoV4, blk, 48u + (u & 3u) * 32u);
        w.q0 = p.v[0]; w.q1 = p.v[1];
        RoV4 ph = RUE_PTR(RoV4, blk, 16u);
        w.h0 = ph.v[0]; w.h1 = ph.v[1];
        RoV4 pm = RUE_PTR(RoV4, blk, 0u);
        w.m = pm.v[0];
    } else {
        uint64_t sec = row + uint64_t((u >> 5) * 1408u);
        uint ul = u & 31u;
        RoV4 p0 = RUE_PTR(RoV4, sec, ul * 16u);
        RoV4 p1 = RUE_PTR(RoV4, sec, 512u + ul * 16u);
        RoV4 ph = RUE_PTR(RoV4, sec, 1024u + (ul >> 2) * 32u);
        RoV4 pm = RUE_PTR(RoV4, sec, 1280u + (ul >> 2) * 16u);
        w.q0 = p0.v[0]; w.q1 = p1.v[0]; w.h0 = ph.v[0]; w.h1 = ph.v[1]; w.m = pm.v[0];
    }
    return w;
}

// scale and minimum (0..63) of sub-blocks 2p and 2p+1 from the three scale dwords (get_scale_min_k4 of ggml)
void dk_scmin(uvec3 sw, uint p, out int sc0, out int sc1, out int m0, out int m1) {
    uint sh = (p & 1u) * 16u;
    uint a = sw.x >> sh, b = sw.y >> sh, c = sw.z >> sh;      // bytes 0 and 1 are the two sub-blocks
    if (p < 2u) {
        sc0 = int(a & 63u);          sc1 = int((a >> 8) & 63u);
        m0 = int(b & 63u);           m1 = int((b >> 8) & 63u);
    } else {
        sc0 = int((c & 15u) | (((a >> 6) & 3u) << 4));
        sc1 = int(((c >> 8) & 15u) | (((a >> 14) & 3u) << 4));
        m0 = int(((c >> 4) & 15u) | (((b >> 6) & 3u) << 4));
        m1 = int(((c >> 12) & 15u) | (((b >> 14) & 3u) << 4));
    }
}

// prepared Q4_K / Q5_K unit: 16 byte-packed words (unsigned quants 0..15 / 0..31): [0..7] sub-block 2p, [8..15] sub-block 2p+1
struct DkP45 { uint w[16]; float sc0, sc1, m0, m1; vec2 dm; };   // scales and minima as floats: float(sc * I) == float(I) * float(sc) exactly (|sc * I| < 2^24)

DkP45 dk_prep_q4(DkW4 w, uint u) {
    DkP45 p;
    uint n[8] = uint[8](w.q0.x, w.q0.y, w.q0.z, w.q0.w, w.q1.x, w.q1.y, w.q1.z, w.q1.w);
    [[unroll]] for (uint j = 0; j < 8; j++) {
        p.w[j] = n[j] & DK_M4;
        p.w[8u + j] = (n[j] >> 4) & DK_M4;
    }
    int sc0, sc1, m0, m1;
    dk_scmin(w.m.yzw, u & 3u, sc0, sc1, m0, m1);
    p.sc0 = float(sc0); p.sc1 = float(sc1); p.m0 = float(m0); p.m1 = float(m1);
    p.dm = unpackHalf2x16(w.m.x);
    return p;
}

DkP45 dk_prep_q5(DkW5 w, uint u) {
    DkP45 p;
    uint n[8] = uint[8](w.q0.x, w.q0.y, w.q0.z, w.q0.w, w.q1.x, w.q1.y, w.q1.z, w.q1.w);
    uint h[8] = uint[8](w.h0.x, w.h0.y, w.h0.z, w.h0.w, w.h1.x, w.h1.y, w.h1.z, w.h1.w);
    uint pp = u & 3u;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        p.w[j] = (n[j] & DK_M4) | (((h[j] >> (2u * pp)) & DK_M1) << 4);
        p.w[8u + j] = ((n[j] >> 4) & DK_M4) | (((h[j] >> (2u * pp + 1u)) & DK_M1) << 4);
    }
    int sc0, sc1, m0, m1;
    dk_scmin(w.m.yzw, pp, sc0, sc1, m0, m1);
    p.sc0 = float(sc0); p.sc1 = float(sc1); p.m0 = float(m0); p.m1 = float(m1);
    p.dm = unpackHalf2x16(w.m.x);
    return p;
}

float dk_dot_q45(DkP45 p, DkAct64 a, float acc) {
    uint x[16] = uint[16](a.q0.x, a.q0.y, a.q0.z, a.q0.w, a.q1.x, a.q1.y, a.q1.z, a.q1.w,
                          a.q2.x, a.q2.y, a.q2.z, a.q2.w, a.q3.x, a.q3.y, a.q3.z, a.q3.w);
    int il = 0, ih = 0;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        il = dk_dotu(p.w[j], x[j], il);
        ih = dk_dotu(p.w[8u + j], x[8u + j], ih);
    }
    int xs0 = a.s.x + a.s.y, xs1 = a.s.z + a.s.w;
    float t0 = fma(p.dm.x, float(il) * p.sc0, -(p.dm.y * (float(xs0) * p.m0)));
    acc = fma(a.d.x, t0, acc);
    float t1 = fma(p.dm.x, float(ih) * p.sc1, -(p.dm.y * (float(xs1) * p.m1)));
    acc = fma(a.d.y, t1, acc);
    return acc;
}

vec4 dk_terms_q45(DkP45 p, DkAct64 a) {
    uint x[16] = uint[16](a.q0.x, a.q0.y, a.q0.z, a.q0.w, a.q1.x, a.q1.y, a.q1.z, a.q1.w,
                          a.q2.x, a.q2.y, a.q2.z, a.q2.w, a.q3.x, a.q3.y, a.q3.z, a.q3.w);
    int il = 0, ih = 0;
    [[unroll]] for (uint j = 0; j < 8; j++) {
        il = dk_dotu(p.w[j], x[j], il);
        ih = dk_dotu(p.w[8u + j], x[8u + j], ih);
    }
    int xs0 = a.s.x + a.s.y, xs1 = a.s.z + a.s.w;
    float t0 = fma(p.dm.x, float(il) * p.sc0, -(p.dm.y * (float(xs0) * p.m0)));
    float t1 = fma(p.dm.x, float(ih) * p.sc1, -(p.dm.y * (float(xs1) * p.m1)));
    return vec4(a.d.x, t0, a.d.y, t1);
}

// ---- Q6_K (LTL-K layout only): unit u = 2*sb + n = half n of super-block sb (128 weights) -----------------------------------
struct DkW6 { uvec4 ql0, ql1, ql2, ql3, qh0, qh1; uvec2 sc; uint d; };   // 64 B ql, 32 B qh, 8 int8 scales, half d (low 16 bits)

// GGUF layout (M2 experiment only: shows what the planes buy): a block is 210 bytes, so its start is only 2-byte aligned; every field is
// read as 32-bit words from the dword-aligned address below it and shifted together (funnel). `sh` is 0 or 16 bits.
uint dk_fw(RoU32 p, uint j, uint sh) { return (sh == 0u) ? p.v[j] : ((p.v[j] >> sh) | (p.v[j + 1u] << (32u - sh))); }

DkW6 dk_load_q6(uint64_t row, uint u) {
    DkW6 w;
    if (DK_LAYOUT == 0u) {
        uint64_t blk = row + uint64_t((u >> 1) * 210u);
        uint n = u & 1u;
        uint sh = (uint(blk & uint64_t(3))) * 8u;
        uint64_t b0 = blk & ~uint64_t(3);
        RoU32 pq = RUE_PTR(RoU32, b0, 64u * n);          // ql[64n ..]  (offsets 64n, 128 + 32n, 192 + 8n, 208 are multiples of 4: same shift)
        RoU32 ph = RUE_PTR(RoU32, b0, 128u + 32u * n);
        RoU32 ps = RUE_PTR(RoU32, b0, 192u + 8u * n);
        uint ql[16], qh[8];
        [[unroll]] for (uint j = 0; j < 16; j++) ql[j] = dk_fw(pq, j, sh);
        [[unroll]] for (uint j = 0; j < 8; j++) qh[j] = dk_fw(ph, j, sh);
        w.ql0 = uvec4(ql[0], ql[1], ql[2], ql[3]); w.ql1 = uvec4(ql[4], ql[5], ql[6], ql[7]);
        w.ql2 = uvec4(ql[8], ql[9], ql[10], ql[11]); w.ql3 = uvec4(ql[12], ql[13], ql[14], ql[15]);
        w.qh0 = uvec4(qh[0], qh[1], qh[2], qh[3]); w.qh1 = uvec4(qh[4], qh[5], qh[6], qh[7]);
        w.sc = uvec2(dk_fw(ps, 0u, sh), dk_fw(ps, 1u, sh));
        RoU32 pd = RUE_PTR(RoU32, b0, 208u);
        w.d = dk_fw(pd, 0u, sh) & 0xFFFFu;
        return w;
    }
    uint64_t sec = row + uint64_t((u >> 4) * 1680u);
    uint ul = u & 15u;
    w.ql0 = RUE_PTR(RoV4, sec, ul * 16u).v[0];
    w.ql1 = RUE_PTR(RoV4, sec, 256u + ul * 16u).v[0];
    w.ql2 = RUE_PTR(RoV4, sec, 512u + ul * 16u).v[0];
    w.ql3 = RUE_PTR(RoV4, sec, 768u + ul * 16u).v[0];
    w.qh0 = RUE_PTR(RoV4, sec, 1024u + ul * 16u).v[0];
    w.qh1 = RUE_PTR(RoV4, sec, 1280u + ul * 16u).v[0];
    w.sc = RUE_PTR(RoU32x2, sec, 1536u + ul * 8u).v[0];
    w.d = uint(RUE_PTR(RoU16, sec, 1664u + (ul >> 1) * 2u).v[0]);
    return w;
}

// prepared Q6_K unit: 4 groups x 8 byte-packed words of unsigned 6-bit quants (0..63), the 8 int8 scales, d
struct DkP6 { uint w[32]; float sc[8]; float d; };   // scales as floats: exact products below 2^24, see dk_dot_q6

DkP6 dk_prep_q6(DkW6 w) {
    DkP6 p;
    uint ql[16] = uint[16](w.ql0.x, w.ql0.y, w.ql0.z, w.ql0.w, w.ql1.x, w.ql1.y, w.ql1.z, w.ql1.w,
                           w.ql2.x, w.ql2.y, w.ql2.z, w.ql2.w, w.ql3.x, w.ql3.y, w.ql3.z, w.ql3.w);
    uint qh[8] = uint[8](w.qh0.x, w.qh0.y, w.qh0.z, w.qh0.w, w.qh1.x, w.qh1.y, w.qh1.z, w.qh1.w);
    [[unroll]] for (uint g = 0; g < 4; g++) {
        // y-group g (32 weights = one act32 block): low nibbles of ql[0..7] (g=0), ql[8..15] (g=1), high nibbles of ql[0..7] (g=2), ql[8..15] (g=3)
        [[unroll]] for (uint t = 0; t < 8; t++) {
            uint qlw = ql[(g & 1u) * 8u + t];
            uint lo = (g < 2u) ? (qlw & DK_M4) : ((qlw >> 4) & DK_M4);
            p.w[8u * g + t] = lo | (((qh[t] >> (2u * g)) & DK_M2) << 4);
        }
    }
    [[unroll]] for (uint i = 0; i < 8; i++)   // scales[i] of the half; (2g, 2g+1) belong to the two 16-weight halves of block g
        p.sc[i] = float(bitfieldExtract(int((i < 4u ? w.sc.x : w.sc.y) >> ((i & 3u) * 8u)), 0, 8));
    p.d = unpackHalf2x16(w.d).x;
    return p;
}

// a0: values 0..63 of the half, a1: values 64..127 (units 2u and 2u+1 of the 64-value grid)
float dk_dot_q6(DkP6 p, DkAct64 a0, DkAct64 a1, float acc) {
    uint x[32] = uint[32](a0.q0.x, a0.q0.y, a0.q0.z, a0.q0.w, a0.q1.x, a0.q1.y, a0.q1.z, a0.q1.w,
                          a0.q2.x, a0.q2.y, a0.q2.z, a0.q2.w, a0.q3.x, a0.q3.y, a0.q3.z, a0.q3.w,
                          a1.q0.x, a1.q0.y, a1.q0.z, a1.q0.w, a1.q1.x, a1.q1.y, a1.q1.z, a1.q1.w,
                          a1.q2.x, a1.q2.y, a1.q2.z, a1.q2.w, a1.q3.x, a1.q3.y, a1.q3.z, a1.q3.w);
    int sums[8] = int[8](a0.s.x, a0.s.y, a0.s.z, a0.s.w, a1.s.x, a1.s.y, a1.s.z, a1.s.w);
    float dx[4] = float[4](a0.d.x, a0.d.y, a1.d.x, a1.d.y);
    [[unroll]] for (uint g = 0; g < 4; g++) {
        int ia = 0, ib = 0;
        [[unroll]] for (uint t = 0; t < 4; t++) {
            ia = dk_dotu(p.w[8u * g + t], x[8u * g + t], ia);
            ib = dk_dotu(p.w[8u * g + 4u + t], x[8u * g + 4u + t], ib);
        }
        // A = sc_a * (Iu_a - 32 S_a) + sc_b * (Iu_b - 32 S_b), computed in float: both products and their sum stay below 2^24 in magnitude, so every step is exact
        float A = fma(p.sc[2u * g], float(ia - 32 * sums[2u * g]), p.sc[2u * g + 1u] * float(ib - 32 * sums[2u * g + 1u]));
        acc = fma(p.d * dx[g], A, acc);
    }
    return acc;
}

#endif
