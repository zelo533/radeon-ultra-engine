// nc_exact.glsl: bit-exact float helpers of the Mistral 5 Nano (nemochonk) attention kernels (nc_attn_part, nc_attn_merge,
// nc_idx_score). Their CPU reference is src/ref/nc_ops.cpp, which is bit-exact with ggml's CPU ops; these helpers make the
// card produce the same bits. Include AFTER rue_bda.glsl. The including shader needs the device feature shaderFloat64
// (enabled when present by src/vk/context.cpp; the RX 7900 XT and the 890M have it).
//
// What is in here and why:
//   * DenormPreserve for fp32 (SPV_KHR_float_controls through GL_EXT_spirv_intrinsics): the CPU keeps denormal floats, the
//     card flushes them by default (docs/FINDINGS.md 2.4 trap 3). Tiny exp() results and their products must survive.
//   * nc_expf(x): glibc 2.44's expf (the FMA variant the CPU's ifunc picks) replicated in fp64, for x <= 0 and -inf (every
//     exponent of the attention is of this form: s - M with M >= s). Verified bit for bit against glibc on all
//     1,120,927,745 floats in (-104, 0] (scratch test of 2026-12-18). The 32-entry table lives in shared memory (trap 4):
//     call nc_exp_init() at the start of main() and barrier() before the first nc_expf.
//   * nc_rcp_rn(x): 1.0f / x correctly rounded (plain 1.0 / x is v_rcp_f32, not correctly rounded), x > 0 normal.
//   * nc_sqrt_rn(x): sqrtf(x) correctly rounded, x >= 0.
//   * nc_add(a, b) = fl(a + b) that the compiler cannot contract with a product feeding it: fma(a, one, b) with `one` a
//     run-time 1.0 (push constant). `precise` would do it too but it travels backwards and unfuses the fma of the exact
//     chains (trap 3), so it is not used anywhere in these kernels.
#ifndef NC_EXACT_GLSL
#define NC_EXACT_GLSL

#extension GL_EXT_spirv_intrinsics : require
#extension GL_ARB_gpu_shader_int64 : require

// OpExecutionMode DenormPreserve 32 (mode 4459, capability DenormPreserve 4464)
spirv_execution_mode(extensions = ["SPV_KHR_float_controls"], capabilities = [4464], 4459, 32);

const uint64_t NC_EXP_TAB[32] = uint64_t[32](
    0x3ff0000000000000ul, 0x3fefd9b0d3158574ul, 0x3fefb5586cf9890ful, 0x3fef9301d0125b51ul,
    0x3fef72b83c7d517bul, 0x3fef54873168b9aaul, 0x3fef387a6e756238ul, 0x3fef1e9df51fdee1ul,
    0x3fef06fe0a31b715ul, 0x3feef1a7373aa9cbul, 0x3feedea64c123422ul, 0x3feece086061892dul,
    0x3feebfdad5362a27ul, 0x3feeb42b569d4f82ul, 0x3feeab07dd485429ul, 0x3feea47eb03a5585ul,
    0x3feea09e667f3bcdul, 0x3fee9f75e8ec5f74ul, 0x3feea11473eb0187ul, 0x3feea589994cce13ul,
    0x3feeace5422aa0dbul, 0x3feeb737b0cdc5e5ul, 0x3feec49182a3f090ul, 0x3feed503b23e255dul,
    0x3feee89f995ad3adul, 0x3feeff76f2fb5e47ul, 0x3fef199bdd85529cul, 0x3fef3720dcef9069ul,
    0x3fef5818dcfba487ul, 0x3fef7c97337b9b5ful, 0x3fefa4afa2a490daul, 0x3fefd0765b6e4540ul);
shared uint64_t nc_exp_tab[32];
shared double nc_one_d;   // 1.0, read from shared memory so that no algebraic rule can see it (see nc_expf)

// every invocation calls it; the first 32 of the workgroup fill the table (barrier() before the first nc_expf)
void nc_exp_init(uint tid) {
    if (tid < 32u) nc_exp_tab[tid] = NC_EXP_TAB[tid];
    if (tid == 0u) nc_one_d = 1.0;
}

// glibc expf (sysdeps/ieee754/flt-32/e_expf.c, EXP2F_TABLE_BITS 5, the fused build) for x <= 0 or -inf
float nc_expf(float x) {
    if (!(x >= uintBitsToFloat(0xc2cff1b4u))) return 0.0;          // x < -103.972076 (below the smallest denormal / 2) and -inf
    const double INVLN2N = uint64BitsToDouble(0x40471547652b82feul); // 32 / ln 2
    const double SHIFT = uint64BitsToDouble(0x4338000000000000ul);   // 0x1.8p52
    const double C0 = uint64BitsToDouble(0x3ebc6af84b912394ul);
    const double C1 = uint64BitsToDouble(0x3f2ebfce50fac4f3ul);
    const double C2 = uint64BitsToDouble(0x3f962e42ff0c52d6ul);
    double xd = double(x);
    double kd = fma(INVLN2N, xd, SHIFT);
    uint64_t ki = doubleBitsToUint64(kd);
    kd = fma(kd, nc_one_d, -SHIFT);   // kd - SHIFT; written plainly, (a*b + C) - C was folded to a*b (measured: 1 % errors)
    double r = fma(INVLN2N, xd, -kd);
    uint64_t t = nc_exp_tab[uint(ki) & 31u] + (ki << 47);
    double s = uint64BitsToDouble(t);
    double z = fma(C0, r, C1);
    double r2 = r * r;
    double y = fma(C2, r, 1.0);
    y = fma(z, r2, y);
    y = y * s;
    return float(y);
}

// correctly rounded 1/x for a positive normal x whose reciprocal is normal: the candidate (v_rcp_f32 result and its two
// neighbours) with the smallest exact residual |1 - x*c| (exact in fp64: x*c has 48 bits and 1 - x*c fits in 53)
float nc_rcp_rn(float x) {
    float q = 1.0 / x;
    uint qb = floatBitsToUint(q);
    double xd = double(x);
    float best = q;
    double be = abs(fma(-xd, double(q), 1.0));
    for (int dlt = -1; dlt <= 1; dlt += 2) {
        float c = uintBitsToFloat(uint(int(qb) + dlt));
        double e = abs(fma(-xd, double(c), 1.0));
        if (e < be) { be = e; best = c; }
    }
    return best;
}

// correctly rounded sqrtf(x), x >= 0 finite: start from the fp32 square root and step while a rounding midpoint lies on the
// wrong side (midpoint^2 has at most 50 bits: exact in fp64; x is never exactly a midpoint^2)
float nc_sqrt_rn(float x) {
    if (x == 0.0) return x;
    float s = sqrt(x);
    double xd = double(x);
    for (int it = 0; it < 3; it++) {
        uint sb = floatBitsToUint(s);
        double sd = double(s);
        double up = (double(uintBitsToFloat(sb + 1u)) - sd) * 0.5;   // half the gap above s
        double dn = (sd - double(uintBitsToFloat(sb - 1u))) * 0.5;   // half the gap below s
        double mh = sd + up, ml = sd - dn;
        if (mh * mh < xd) s = uintBitsToFloat(sb + 1u);
        else if (ml * ml > xd) s = uintBitsToFloat(sb - 1u);
        else break;
    }
    return s;
}

// f32 -> f16 bits, round to nearest even (as ggml's F16C / software conversion), in integer arithmetic. The hardware
// conversion float16_t(x) is RNE on RADV (nc_exact_check op 3), but ACO fuses an add or fma feeding it into v_fma_mix*_f16, which
// rounds the exact result to f16 once instead of f32 then f16; going through the f32 bits keeps the f32 rounding.
uint nc_f16_rne(float f) {
    const uint b = floatBitsToUint(f);
    const uint sign = (b >> 16) & 0x8000u;
    const uint a = b & 0x7fffffffu;
    if (a > 0x7f800000u) return sign | 0x7e00u | ((a >> 13) & 0x3ffu);   // NaN
    if (a >= 0x477ff000u) return sign | 0x7c00u;                         // rounds to Inf (65520 and up) / Inf
    if (a < 0x33000001u) return sign;                                    // |f| <= 2^-25: rounds to 0
    const uint e = a >> 23;
    if (e < 113u) {                                                      // subnormal half
        const uint m = (a & 0x7fffffu) | 0x800000u;
        const uint sh = 126u - e;                                        // 14 .. 24
        uint h = m >> sh;
        const uint rem = m & ((1u << sh) - 1u), halfway = 1u << (sh - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u) != 0u)) h++;
        return sign | h;
    }
    uint h = ((e - 112u) << 10) | ((a >> 13) & 0x3ffu);
    const uint rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) h++;       // a carry into the exponent is right (up to Inf)
    return sign | h;
}

#endif
