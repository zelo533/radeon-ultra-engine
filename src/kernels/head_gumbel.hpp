// head_gumbel.hpp: keyed Gumbel noise for sampling on the card, CPU twin of glsl/include/head_gumbel.glsl.
//
// WHAT IT IS. g(seed, pos, id) is a standard Gumbel variate, a pure function of three keys:
//     seed  64 bit, the request's seed (SamplingParams::seed);
//     pos   the ABSOLUTE position (in the sequence) of the token being sampled, i.e. the position of the token the logits predict
//           (= the position of the token fed to the step + 1); it is the same number whatever the batch size of the pass;
//     id    the vocabulary id of the candidate token.
// Sampling a token from softmax(z / T) is then   token = argmax_i ( z_i / T + g(seed, pos, i) )   (Gumbel-max trick; exact for the
// continuous distribution, up to the 24-bit resolution of u below). It is reproducible for a seed, needs no sequential RNG state (the draw
// of position p is the same in a pass that verifies 1 or 8 positions, and in a rejected-and-redrawn position), and a drafter can add the same
// noise to its own logits (same seed, same pos, same id) so that its proposal is the token the verifier would draw if the logits agreed.
//
// GENERATOR. Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC11; 10 rounds, the published multipliers
// 0xD2511F53 / 0xCD9E8D57 and Weyl constants 0x9E3779B9 / 0xBB67AE85; passes BigCrush), counter (id, pos, kTag, 0), key (seed_lo, seed_hi);
// only output word 0 is used. u = (k + 0.5) * 2^-24 with k = word0 >> 8 (24 bits, u in (0,1), never 0 or 1). g = -ln(-ln u).
//
// BIT EXACTNESS. Every operation is a float32 IEEE operation or an explicit fma, in the order written here; the GLSL twin does the same
// (`precise`, fma()). ln() is NOT the library's: rue_log() below is a degree-9 polynomial (max error 6e-9 absolute), so CPU and GPU agree
// bit for bit (tested: head_gumbel_unit_test and the kernel parity tests). For u > 1/2 the value -ln u is computed from v = 1 - u
// (exactly representable, 24 bits) by a polynomial, because u itself is not representable close to 1: the largest g is therefore
// -ln(-ln(1 - 2^-25)) = 17.3 and the smallest -ln(-ln(2^-25)) = -2.85 (the tails are cut at probability 3e-8 per token).
//
// Header only, no dependencies beyond <cstdint>, <cmath>, <cstring>. Namespace rue::gumbel.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace rue::gumbel {

constexpr uint32_t kTag = 0x4B4D5547u;   // counter word 2: the stream "GUMK"; another use of the generator takes another tag

inline void philox4x32_10(uint32_t c[4], uint32_t k0, uint32_t k1) {
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = uint64_t(0xD2511F53u) * c[0], p1 = uint64_t(0xCD9E8D57u) * c[2];
    const uint32_t hi0 = uint32_t(p0 >> 32), lo0 = uint32_t(p0), hi1 = uint32_t(p1 >> 32), lo1 = uint32_t(p1);
    const uint32_t n0 = hi1 ^ c[1] ^ k0, n1 = lo1, n2 = hi0 ^ c[3] ^ k1, n3 = lo0;
    c[0] = n0; c[1] = n1; c[2] = n2; c[3] = n3;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
}

inline float bits_f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

// natural logarithm of a positive normal float: x = m 2^e, m in (0.7071, 1.4142], ln x = e ln2 + f P(f), f = m - 1 (exact)
inline float rue_log(float x) {
  const uint32_t b = f_bits(x);
  int e = int(b >> 23) - 127;
  float m = bits_f((b & 0x7FFFFFu) | 0x3F800000u);
  if (m > 1.41421354f) { m = m * 0.5f; e += 1; }
  const float f = m - 1.0f;
  float p = -7.451186218e-02f;
  p = std::fmaf(p, f, 1.280661043e-01f);
  p = std::fmaf(p, f, -1.326603136e-01f);
  p = std::fmaf(p, f, 1.419965010e-01f);
  p = std::fmaf(p, f, -1.660836941e-01f);
  p = std::fmaf(p, f, 2.000093944e-01f);
  p = std::fmaf(p, f, -2.500157910e-01f);
  p = std::fmaf(p, f, 3.333334535e-01f);
  p = std::fmaf(p, f, -4.999998850e-01f);
  p = std::fmaf(p, f, 9.999999994e-01f);
  float t = f * p;
  t = std::fmaf(float(e), 1.42860677e-06f, t);
  t = std::fmaf(float(e), 0.693145752f, t);
  return t;
}

// -ln(1 - v) for v in (0, 0.5]
inline float rue_nlog1m(float v) {
  float p = 1.733611944e+00f;
  p = std::fmaf(p, v, -2.458961870e+00f);
  p = std::fmaf(p, v, 1.959870565e+00f);
  p = std::fmaf(p, v, -5.900886989e-01f);
  p = std::fmaf(p, v, 3.407464703e-01f);
  p = std::fmaf(p, v, 1.754407729e-01f);
  p = std::fmaf(p, v, 2.519567942e-01f);
  p = std::fmaf(p, v, 3.332551620e-01f);
  p = std::fmaf(p, v, 5.000011986e-01f);
  p = std::fmaf(p, v, 9.999999970e-01f);
  return v * p;
}

// E = -ln u (an Exp(1) variate) from the 32-bit Philox word
inline float exp1_from_word(uint32_t w) {
  const uint32_t k = w >> 8;
  const float s25 = bits_f(0x33000000u);   // 2^-25
  if (k < 0x800000u) return -rue_log(float(2u * k + 1u) * s25);
  const uint32_t m = 0x1000000u - k;       // 1 .. 2^23
  return rue_nlog1m(float(2u * m - 1u) * s25);
}

// the noise: g = -ln(E)
inline float gumbel(uint64_t seed, uint32_t pos, uint32_t id) {
  uint32_t c[4] = {id, pos, kTag, 0u};
  philox4x32_10(c, uint32_t(seed), uint32_t(seed >> 32));
  return -rue_log(exp1_from_word(c[0]));
}

// the perturbed value of a logit: q = z * inv_t + g  (ONE fma, the value the card compares); argmax of q, ties to the lowest id
inline float perturbed(float z, float inv_t, float g) { return std::fmaf(z, inv_t, g); }

// reference sampler over a full logit row: the token the card must pick when the logits agree
inline uint32_t sample_row(const float* z, uint32_t n, float inv_t, uint64_t seed, uint32_t pos) {
  uint32_t best = 0;
  float bq = -INFINITY;
  for (uint32_t i = 0; i < n; ++i) {
    const float q = perturbed(z[i], inv_t, gumbel(seed, pos, i));
    if (q > bq) { bq = q; best = i; }
  }
  return best;
}

}  // namespace rue::gumbel
