// dec_f.glsl: decoders of the float-activation weight types BF16 and F32 (router, k/v/indexer projections, ssm_beta_alpha,
// ple_key/value, output hyper-connection) as GLSL functions other kernels can embed.
//
// INTERFACE
//   A UNIT is 8 consecutive weights of a row (BF16: 16 bytes, F32: 32 bytes); unit u of a row covers weights [8u, 8u+8).
//   The activation of a column is a float array; df_x(x, u) reads the 8 floats of unit u.
//   df_load_bf16(row_address, u) / df_load_f32(row_address, u) load the weights of one unit (issue the loads of several
//   units before using any), df_dot_bf16(w, x, acc) / df_dot_f32(w, x, acc) return acc + sum_{i=0..7} w_i * x_i.
//   Row addresses: BF16 rows are 4 B aligned at least (rows of K*2 bytes), F32 rows 4 B aligned; the loaders use 16-byte
//   loads, so a row must start at a multiple of 16 bytes (true for every BF16/F32 matrix of the model: rows are 4096 or 8192 B).
//
// FLOAT ARITHMETIC (fixed, mirrored by the CPU emulation in defs/mv_f.cpp): acc = fma(w_i, x_i, acc) for i = 0..7 in order,
// BF16 -> float exactly (bits << 16).
#ifndef RUE_DEC_F_GLSL
#define RUE_DEC_F_GLSL

struct DfW { uvec4 a, b; };
struct DfX { vec4 lo, hi; };

DfX df_x(uint64_t x, uint u) {
    RoF4 p = RUE_PTR(RoF4, x, u * 32u);
    DfX r;
    r.lo = p.v[0]; r.hi = p.v[1];
    return r;
}

DfW df_load_bf16(uint64_t row, uint u) {
    DfW w;
    w.a = RUE_PTR(RoV4, row, u * 16u).v[0];
    w.b = uvec4(0u);
    return w;
}

DfW df_load_f32(uint64_t row, uint u) {
    DfW w;
    RoV4 p = RUE_PTR(RoV4, row, u * 32u);
    w.a = p.v[0]; w.b = p.v[1];
    return w;
}

float df_dot_bf16(DfW w, DfX x, float acc) {
    acc = fma(uintBitsToFloat(w.a.x << 16), x.lo.x, acc);
    acc = fma(uintBitsToFloat(w.a.x & 0xFFFF0000u), x.lo.y, acc);
    acc = fma(uintBitsToFloat(w.a.y << 16), x.lo.z, acc);
    acc = fma(uintBitsToFloat(w.a.y & 0xFFFF0000u), x.lo.w, acc);
    acc = fma(uintBitsToFloat(w.a.z << 16), x.hi.x, acc);
    acc = fma(uintBitsToFloat(w.a.z & 0xFFFF0000u), x.hi.y, acc);
    acc = fma(uintBitsToFloat(w.a.w << 16), x.hi.z, acc);
    acc = fma(uintBitsToFloat(w.a.w & 0xFFFF0000u), x.hi.w, acc);
    return acc;
}

float df_dot_f32(DfW w, DfX x, float acc) {
    acc = fma(uintBitsToFloat(w.a.x), x.lo.x, acc);
    acc = fma(uintBitsToFloat(w.a.y), x.lo.y, acc);
    acc = fma(uintBitsToFloat(w.a.z), x.lo.z, acc);
    acc = fma(uintBitsToFloat(w.a.w), x.lo.w, acc);
    acc = fma(uintBitsToFloat(w.b.x), x.hi.x, acc);
    acc = fma(uintBitsToFloat(w.b.y), x.hi.y, acc);
    acc = fma(uintBitsToFloat(w.b.z), x.hi.z, acc);
    acc = fma(uintBitsToFloat(w.b.w), x.hi.w, acc);
    return acc;
}

#endif
