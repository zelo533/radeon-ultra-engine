// head_pen.glsl: the penalties of the keyed truncated head. CPU twin: rue::ksample::penalise() in src/kernels/head_ksample.hpp (read its header for the rule).
//
//   exact:   for count c > 0:  v = z;  if (rep != 1) v = v > 0 ? v / rep : v * rep;  t = float(c) * freq;  t = t + pres;  v = v - t     (every operation rounded, no contraction)
//   approx:  the same with the division replaced by a multiplication by 1/rep (the preselector's scores are bounded with the Lipschitz constant of the map anyway)
//
// The division v / rep is the IEEE one: the host passes inv_rep = RN(1 / rep) and the quotient is formed by the Markstein correction
//   q = RN(v * inv_rep);  r = fma(-rep, q, v) (exact);  q' = RN(q + r * inv_rep)
// which is the correctly rounded v / rep when inv_rep is the correctly rounded reciprocal (tested against the CPU's division on 1.6e8 random pairs: kernels_unit / head_ktop).
#ifndef RUE_HEAD_PEN_GLSL
#define RUE_HEAD_PEN_GLSL
#ifndef RUE_PEN_RES
#define RUE_PEN_RES 0
#endif

// RN(v / rep) for v > 0, rep > 0 (normal floats; inv_rep = RN(1 / rep)).
//   Markstein: q = RN(v * inv_rep); r = v - rep q (EXACT, one fma); RN(q + r * inv_rep).
//   RUE_PEN_DIV_NEAREST: q0 = RN(v * inv_rep) is within 1 ulp of the quotient; of q0 - 1 ulp, q0, q0 + 1 ulp the one with the smallest exact residual |v - rep q| is the correctly rounded
//   quotient (the residuals are exact: a remainder of a faithful quotient); an exact tie (the quotient is a midpoint) goes to the even mantissa.
// NOTE (measured: RADV, Mesa 26.3.1): a `precise` declaration of an fma() result whose first operand is negated made the compiler emit v_mul_f32 + v_sub_f32
// (two roundings) instead of v_fma_f32, which breaks the exact residual. The fma results below are therefore NOT declared precise (fma is fused by definition); only the plain
// multiplications and additions are.
float rue_resid(float rep, float q, float v) {   // v - rep * q, one rounding
#if RUE_PEN_RES == 1
    return fma(rep, -q, v);
#elif RUE_PEN_RES == 2
    return -fma(rep, q, -v);
#else
    return fma(-rep, q, v);
#endif
}

float rue_fdiv_pos(float v, float rep, float inv_rep) {
#ifdef RUE_PEN_DIV_NEAREST
    precise float q0 = v * inv_rep;
    const uint u = floatBitsToUint(q0);
    const float qa = uintBitsToFloat(u - 1u);
    const float qb = uintBitsToFloat(u + 1u);
    const float r0 = abs(rue_resid(rep, q0, v));
    const float ra = abs(rue_resid(rep, qa, v));
    const float rb = abs(rue_resid(rep, qb, v));
    float q = q0, rbest = r0;
    if (ra < rbest || (ra == rbest && (u & 1u) != 0u && ((u - 1u) & 1u) == 0u)) { q = qa; rbest = ra; }
    if (rb < rbest || (rb == rbest && (floatBitsToUint(q) & 1u) != 0u && ((u + 1u) & 1u) == 0u)) { q = qb; rbest = rb; }
    return q;
#else
    precise float q = v * inv_rep;
    const float r = rue_resid(rep, q, v);
    const float q2 = fma(r, inv_rep, q);
    return q2;
#endif
}

float rue_pen_exact(float z, uint cnt, float rep, float inv_rep, float freq, float pres) {
    if (cnt == 0u) return z;
    precise float v = z;
    if (rep != 1.0) {
        if (v > 0.0) {
            precise float q2 = rue_fdiv_pos(v, rep, inv_rep);
            v = q2;
        } else {
            precise float m = v * rep;
            v = m;
        }
    }
    precise float t = float(cnt) * freq;
    precise float t2 = t + pres;
    precise float res = v - t2;
    return res;
}

float rue_pen_approx(float s, uint cnt, float rep, float inv_rep, float freq, float pres) {
    if (cnt == 0u) return s;
    precise float v = s;
    if (rep != 1.0) {
        if (v > 0.0) { precise float a = v * inv_rep; v = a; }
        else { precise float b = v * rep; v = b; }
    }
    precise float t = float(cnt) * freq;
    precise float t2 = t + pres;
    precise float r = v - t2;
    return r;
}

#endif
