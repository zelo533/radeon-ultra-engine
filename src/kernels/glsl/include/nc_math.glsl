// nc_math.glsl: scalar math of the Mistral 5 Nano kernels (exp, sigmoid, tanh, relu2 soft clamp, division) built only from
// IEEE single operations, so that the host twin in src/kernels/defs/nc_host.hpp (std::fma, IEEE `/`, flush of denormal
// results) reproduces every bit. The GPU's own exp / tanh / division (v_exp_f32, v_rcp_f32) are not used for results.
//
// Rules (docs/FINDINGS.md 1.4 compiler traps): nothing here is `precise` (it would unfuse the fma of the callers); every
// rounding step is one fma or one multiply / add whose operands cannot be folded together; the last step of a division
// multiplies by r0, not by the refined reciprocal (NIR would factor q + rem * r into r * (a + rem)); no division a / b with a
// variable a goes through Markstein (see nc_div_exact).
// Accuracy against libm (measured on 4e6 points, host twin): sigmoid <= 4 ulp, relu2 <= 3 ulp.
#ifndef RUE_NC_MATH_GLSL
#define RUE_NC_MATH_GLSL

const float NC_LN2_HI = 0.693145751953125;   // 0x3F317200: k * LN2_HI is exact for |k| < 2^11
const float NC_LN2_LO = 1.42860677e-06;
const float NC_LOG2E = 1.44269502;
const float NC_D_MAX = 8.50705917e+37;       // 2^126: above it 1 / d is below the normal range

// 1 / b, correctly rounded for b in [2^-125, 2^126] (Newton-Markstein from v_rcp_f32, as act32_inv127 with a = 1: no
// multiply by a, so there is no bare product next to the final fma that ACO could fuse instead of rem * r0).
float nc_rcp(float b) {
    float r0 = 1.0 / b;
    float e = fma(-b, r0, 1.0);
    float r = fma(e, r0, r0);
    float rem = fma(-b, r, 1.0);
    return fma(rem, r0, r);
}

// a / b for a >= 0, b > 0 (finite, normal or zero a), the IEEE quotient (round to nearest even; denormal quotients -> 0) by
// restoring long division of the significands (25 quotient bits + sticky). For few values (thread 0 of the router): the
// Markstein form a * r + rem * r0 was measured 1 ulp off here, because ACO may fuse a * r instead of rem * r0.
float nc_div_exact(float a, float b) {
    const uint ua = floatBitsToUint(a), ub = floatBitsToUint(b);
    const int ea = int((ua >> 23) & 255u), eb = int((ub >> 23) & 255u);
    uint ma = (ua & 0x7FFFFFu) | 0x800000u, mb = (ub & 0x7FFFFFu) | 0x800000u;
    int ex = ea - eb;
    if (ma < mb) { ma <<= 1; ex -= 1; }
    uint q = 0u, rem = ma;
    for (uint i = 0u; i < 25u; i++) {
        const bool ge = rem >= mb;
        q = (q << 1) | (ge ? 1u : 0u);
        rem = (ge ? rem - mb : rem) << 1;
    }
    uint mant = q >> 1;
    if ((q & 1u) != 0u && (rem != 0u || (mant & 1u) != 0u)) mant++;
    if (mant == 0x1000000u) { mant >>= 1; ex += 1; }
    const float r = ldexp(float(mant), ex - 23);
    return (ea == 0 || ex < -126) ? 0.0 : r;
}

float nc_exp(float t) {
    t = min(max(t, -110.0), 100.0);
    float k = roundEven(t * NC_LOG2E);
    float r = fma(-k, NC_LN2_HI, t);
    r = fma(-k, NC_LN2_LO, r);
    float p = 1.98412701e-04;
    p = fma(p, r, 1.38888892e-03);
    p = fma(p, r, 8.33333377e-03);
    p = fma(p, r, 4.16666679e-02);
    p = fma(p, r, 1.66666672e-01);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    return ldexp(p, int(k));
}

float nc_sigmoid(float x) {
    float d = 1.0 + nc_exp(-x);
    float s = nc_rcp(min(d, NC_D_MAX));
    return (d > NC_D_MAX) ? 0.0 : s;
}

// tanh(u), u > 0
float nc_tanh_pos(float u) {
    float d = nc_exp(u + u) + 1.0;
    float big = 1.0 - 2.0 * nc_rcp(min(d, NC_D_MAX));   // 2 * (1/d) is exact: fused or not, one rounding
    float z = u * u;
    float p = 5.90027426e-04;
    p = fma(p, z, -1.45583437e-03);
    p = fma(p, z, 3.59212793e-03);
    p = fma(p, z, -8.86323582e-03);
    p = fma(p, z, 2.18694881e-02);
    p = fma(p, z, -5.39682545e-02);
    p = fma(p, z, 1.33333340e-01);
    p = fma(p, z, -3.33333343e-01);
    float w = z * p;
    float small = fma(u, w, u);
    return (u > 9.0) ? 1.0 : ((u >= 0.55) ? big : small);
}

// relu(16 tanh(x / 16))^2: nc_ops::relu2_clamp with limit 16. 0 for x <= 0 and NaN.
float nc_relu2(float x) {
    float u = x * 0.0625;
    float t = nc_tanh_pos(max(u, 1e-30)) * 16.0;
    return (x > 0.0 && u != 0.0) ? t * t : 0.0;
}

#endif
