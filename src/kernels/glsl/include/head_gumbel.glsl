// head_gumbel.glsl: keyed Gumbel noise for sampling on the card. Bit-identical CPU twin: src/kernels/head_gumbel.hpp (read its
// header for the definition, the keys, why it is exact, and how a drafter uses the same function).
//
//   g(seed, pos, id) = -ln(-ln u),  u from Philox4x32-10 with counter (id, pos, tag, 0) and key (seed_lo, seed_hi)
//   q = fma(z, inv_t, g)            the perturbed value; the sampled token is the argmax of q over the vocabulary (ties: lowest id)
//
// Usage in a kernel:  uvec2 seed = ...; uint pos = ...; float q = fma(z, inv_t, rue_gumbel(seed, pos, id));
// Needs no extensions beyond core GLSL 4.50 (umulExtended). Every operation is IEEE float32 or an explicit fma(); `precise` keeps the compiler
// from contracting the one plain multiply.
#ifndef RUE_HEAD_GUMBEL_GLSL
#define RUE_HEAD_GUMBEL_GLSL

// rue_exp(x), x <= 0: 0 for x < -87; else n = floor(fma(x, log2e, 0.5)), r = fma(-n, ln2_lo, fma(-n, ln2_hi, x)), p = degree-7 Taylor polynomial of exp(r) by Horner with fma,
// result p * 2^n (exponent bits). The deterministic exponential of the head kernels (nucleus masses, log-sum-exp); CPU twin: rue_exp() in kernels/defs/head_common.hpp.
float rue_exp(float x) {
    if (x < -87.0) return 0.0;
    precise float t = fma(x, 1.44269502e+00, 0.5);
    precise float n = floor(t);
    precise float r = fma(-n, 0.693145752, x);
    r = fma(-n, 1.42860677e-06, r);
    precise float p = 1.98412701e-04;                 // 1/5040
    p = fma(p, r, 1.38888891e-03);                    // 1/720
    p = fma(p, r, 8.33333377e-03);                    // 1/120
    p = fma(p, r, 4.16666679e-02);                    // 1/24
    p = fma(p, r, 1.66666672e-01);                    // 1/6
    p = fma(p, r, 5.00000000e-01);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    precise float res = p * uintBitsToFloat(uint(int(n) + 127) << 23);
    return res;
}

const uint RUE_GUMBEL_TAG = 0x4B4D5547u;

uint rue_philox_word0(uint id, uint pos, uvec2 seed) {
    uint c0 = id, c1 = pos, c2 = RUE_GUMBEL_TAG, c3 = 0u;
    uint k0 = seed.x, k1 = seed.y;
    for (uint r = 0u; r < 10u; r++) {
        uint hi0, lo0, hi1, lo1;
        umulExtended(0xD2511F53u, c0, hi0, lo0);
        umulExtended(0xCD9E8D57u, c2, hi1, lo1);
        uint n0 = hi1 ^ c1 ^ k0, n2 = hi0 ^ c3 ^ k1;
        c0 = n0; c1 = lo1; c2 = n2; c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return c0;
}

float rue_log(float x) {
    uint b = floatBitsToUint(x);
    int e = int(b >> 23) - 127;
    float m = uintBitsToFloat((b & 0x7FFFFFu) | 0x3F800000u);
    if (m > 1.41421354) { m = m * 0.5; e += 1; }
    precise float f = m - 1.0;
    precise float p = -7.451186218e-02;
    p = fma(p, f, 1.280661043e-01);
    p = fma(p, f, -1.326603136e-01);
    p = fma(p, f, 1.419965010e-01);
    p = fma(p, f, -1.660836941e-01);
    p = fma(p, f, 2.000093944e-01);
    p = fma(p, f, -2.500157910e-01);
    p = fma(p, f, 3.333334535e-01);
    p = fma(p, f, -4.999998850e-01);
    p = fma(p, f, 9.999999994e-01);
    precise float t = f * p;
    t = fma(float(e), 1.42860677e-06, t);
    t = fma(float(e), 0.693145752, t);
    return t;
}

float rue_nlog1m(float v) {
    precise float p = 1.733611944e+00;
    p = fma(p, v, -2.458961870e+00);
    p = fma(p, v, 1.959870565e+00);
    p = fma(p, v, -5.900886989e-01);
    p = fma(p, v, 3.407464703e-01);
    p = fma(p, v, 1.754407729e-01);
    p = fma(p, v, 2.519567942e-01);
    p = fma(p, v, 3.332551620e-01);
    p = fma(p, v, 5.000011986e-01);
    p = fma(p, v, 9.999999970e-01);
    precise float r = v * p;
    return r;
}

float rue_gumbel(uvec2 seed, uint pos, uint id) {
    uint w = rue_philox_word0(id, pos, seed);
    uint k = w >> 8;
    const float s25 = uintBitsToFloat(0x33000000u);
    precise float E;
    if (k < 0x800000u) {
        precise float u = float(2u * k + 1u) * s25;
        E = -rue_log(u);
    } else {
        uint m = 0x1000000u - k;
        precise float v = float(2u * m - 1u) * s25;
        E = rue_nlog1m(v);
    }
    return -rue_log(E);
}

#endif
