// Unit test of the pieces of the reference that need no model file: the n-gram hash (hand-computed and oracle values),
// RoPE, one step of the gated delta rule, the conv state shifting, top-k with ties, the activation quantisers, the
// integer dot products against the independent decoders of rue_quant, ggml's expf, the dump writer and the comparison.
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "quant/quant.hpp"
#include "ref/a32.hpp"
#include "ref/dump.hpp"
#include "ref/ggml_math.hpp"
#include "ref/nc_dump.hpp"
#include "ref/nc_ref.hpp"
#include "ref/ops.hpp"
#include "ref/ref.hpp"
#include "ref/state_io.hpp"
#include "ref/threads.hpp"

using namespace rue;
using namespace rue::ref;

static int g_bad = 0, g_checks = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_bad;                                                               \
    }                                                                        \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                                       \
  do {                                                                                                              \
    ++g_checks;                                                                                                     \
    const double a_ = (a), b_ = (b), t_ = (tol);                                                                    \
    if (!(std::fabs(a_ - b_) <= t_)) {                                                                              \
      std::fprintf(stderr, "FAIL %s:%d: %s = %.9g vs %s = %.9g (tol %g)\n", __FILE__, __LINE__, #a, a_, #b, b_, t_); \
      ++g_bad;                                                                                                      \
    }                                                                                                               \
  } while (0)

// ---------------------------------------------------------------------------------------------------------------
static void test_ngram() {
  // hand-computed: n_gram 3, one head per order, multipliers 3 5 7, vocabularies 101 and 103 (offsets 0 and 101), EOS 9
  ops::PleParams p;
  p.n_gram = 3;
  p.heads_per_ngram = 1;
  p.n_heads = 2;
  p.eos = 9;
  p.mult[0] = 3; p.mult[1] = 5; p.mult[2] = 7;
  p.vocab[0] = 101; p.vocab[1] = 103;
  p.offset[0] = 0; p.offset[1] = 101;
  int32_t r[2];
  // first token (4) of a sequence: ctx = [4, EOS, EOS]; bigram (12 ^ 45) = 33; trigram 33 ^ 63 = 30 -> 30 % 103 + 101
  ops::ngram_rows(p, 4, -1, -1, r);
  CHECK(r[0] == 33 && r[1] == 131);
  // second token (6) after 4: ctx = [6, 4, EOS]; bigram 18 ^ 20 = 6; trigram 6 ^ 63 = 57 -> 57 + 101 = 158
  ops::ngram_rows(p, 6, 4, -1, r);
  CHECK(r[0] == 6 && r[1] == 158);
  // an EOS before the token cuts all older context: token 5 after EOS(9), before that 7 -> ctx = [5, 9, 9]
  ops::ngram_rows(p, 5, 9, 7, r);
  CHECK(r[0] == 34 && r[1] == 130);
  // the EOS token itself does not cut its own context: token 9 after 4, before that 5 -> ctx = [9, 4, 5]
  ops::ngram_rows(p, 9, 4, 5, r);
  CHECK(r[0] == 15 && r[1] == 145);
  // an EOS two back cuts only the oldest: token 5, prev 4, prev2 EOS -> ctx = [5, 4, 9]
  ops::ngram_rows(p, 5, 4, 9, r);
  CHECK(r[0] == ((15 ^ 20) % 101) && r[1] == ((15 ^ 20 ^ 63) % 103) + 101);

  // oracle values: the real model constants, the first tokens of the short24 fixture (llama.cpp's graph input, 16 rows)
  ops::PleParams q;
  q.n_gram = 3;
  q.heads_per_ngram = 8;
  q.n_heads = 16;
  q.eos = 248044;
  q.mult[0] = 23703573157769ull; q.mult[1] = 20109073645365ull; q.mult[2] = 8052911324071ull;
  const uint32_t voc[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  uint64_t off = 0;
  for (int h = 0; h < 16; ++h) {
    q.vocab[h] = voc[h];
    q.offset[h] = static_cast<uint32_t>(off);
    off += voc[h];
  }
  const int32_t ids[24] = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046,
                           198, 248045, 846, 198, 25128, 411, 25, 687, 884, 2784, 11, 292};
  struct Gold { int pos; int32_t rows[16]; };
  const Gold gold[] = {
      {0, {9099422, 11480803, 26399629, 33825922, 40884038, 50040723, 60718268, 75471548, 89441606, 93962207, 102222825, 119876381, 121298804, 137535089, 144108711, 155630898}},
      {1, {8363483, 15508183, 22787089, 32403792, 45583904, 51342448, 65468817, 73853300, 85866329, 96775944, 108250904, 118324883, 129209570, 137292932, 148591912, 159197041}},
      {2, {6288163, 10938866, 28404426, 32855437, 48465373, 53604722, 67056906, 71239351, 82513618, 99183057, 107209409, 119224745, 127323980, 133289128, 141324882, 158305257}},
      {3, {2641592, 18394353, 20406179, 31306632, 45971263, 58944290, 65443578, 74233811, 84378918, 95835827, 102997019, 116314714, 121461602, 139058453, 142050184, 154981932}},
      {7, {651582, 12732388, 21780910, 33648425, 45585438, 51360569, 62301492, 70219377, 88546410, 97512519, 104621366, 113728139, 125925207, 131259191, 140984075, 158120245}},
      {23, {4051568, 10850852, 29709004, 33904391, 48144359, 56396083, 61976292, 74599589, 89243077, 93253689, 105392499, 119474680, 121611569, 131827446, 140850402, 156607547}},
  };
  for (const Gold& g : gold) {
    int32_t rows[16];
    ops::ngram_rows(q, ids[g.pos], g.pos >= 1 ? ids[g.pos - 1] : -1, g.pos >= 2 ? ids[g.pos - 2] : -1, rows);
    CHECK(std::memcmp(rows, g.rows, sizeof rows) == 0);
  }
}

static void test_rope() {
  // n_dims 4, base 10000: theta_scale = 0.01, pair angles at position p are p and 0.01 p; pairs are (0,2) and (1,3)
  const float ts = ops::rope_theta_scale(10000.f, 4);
  CHECK_NEAR(ts, 0.01, 1e-8);
  float cache[4];
  ops::rope_cache(3, 4, ts, cache);
  float x[4] = {1, 2, 3, 4};
  ops::rope_apply(x, 4, cache);
  CHECK_NEAR(x[0], -1.4133525, 1e-6);
  CHECK_NEAR(x[2], -2.8288575, 1e-6);
  CHECK_NEAR(x[1], 1.87911806, 1e-6);
  CHECK_NEAR(x[3], 4.05819112, 1e-6);
  // position 0 is the identity; dims beyond n_dims are untouched
  ops::rope_cache(0, 4, ts, cache);
  float y[6] = {1, 2, 3, 4, 5, 6};
  ops::rope_apply(y, 4, cache);
  CHECK(y[0] == 1 && y[1] == 2 && y[2] == 3 && y[3] == 4 && y[4] == 5 && y[5] == 6);
  // against double precision for the model's geometry: 64 rotated dims, base 1e7, a few positions
  const float tsm = ops::rope_theta_scale(1e7f, 64);
  for (int64_t pos : {1, 17, 2051, 5000}) {
    float c[64];
    ops::rope_cache(pos, 64, tsm, c);
    for (int i = 0; i < 32; ++i) {
      const double ang = static_cast<double>(pos) * std::pow(1e7, -2.0 * i / 64.0);
      // float iterated products carry about pos * freq * 6e-8 * i of angle error: loose tolerance, tight for small angles
      const double tol = 2e-7 * std::fabs(ang) * (i + 1) + 1e-6;
      CHECK_NEAR(c[2 * i], std::cos(ang), tol);
      CHECK_NEAR(c[2 * i + 1], std::sin(ang), tol);
    }
  }
}

static void test_delta_rule() {
  // d = 2 by hand. Step 1: S = 0, k = (1,0), q = (1,0), v = (2,4), beta = 1, g = 0 -> out = (2,4)/sqrt(2).
  float S[4] = {0, 0, 0, 0};   // S[j*2 + i]
  float out[2];
  const float k1[2] = {1, 0}, q1[2] = {1, 0}, v1[2] = {2, 4};
  ops::delta_rule_step(S, q1, k1, v1, 0.0f, 1.0f, out, 2);
  CHECK_NEAR(out[0], 1.41421356, 1e-6);
  CHECK_NEAR(out[1], 2.82842712, 1e-6);
  CHECK(S[0] == 2 && S[1] == 0 && S[2] == 4 && S[3] == 0);
  // Step 2: decay 0.5, k = (0,1), q = (1,1), v = (1,1), beta = 0.5 -> kv = 0, delta = (0.5,0.5); out = (1.5, 2.5)/sqrt(2)
  const float k2[2] = {0, 1}, q2[2] = {1, 1}, v2[2] = {1, 1};
  ops::delta_rule_step(S, q2, k2, v2, std::log(0.5f), 0.5f, out, 2);
  CHECK_NEAR(out[0], 1.06066017, 1e-6);
  CHECK_NEAR(out[1], 1.76776695, 1e-6);
  CHECK_NEAR(S[0], 1.0, 1e-6); CHECK_NEAR(S[1], 0.5, 1e-6); CHECK_NEAR(S[2], 2.0, 1e-6); CHECK_NEAR(S[3], 0.5, 1e-6);
  // random d = 16 against a plain double implementation of the definition, 20 chained tokens
  const int d = 16;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> Sf(d * d, 0.f);
  std::vector<double> Sd(d * d, 0.0);   // Sd[i*d + j] = S[i][j]
  for (int t = 0; t < 20; ++t) {
    std::vector<float> q(d), k(d), v(d);
    for (int i = 0; i < d; ++i) { q[i] = nd(rng) / 4; k[i] = nd(rng) / 4; v[i] = nd(rng); }
    const float g = -0.3f * std::fabs(nd(rng)), beta = 1.f / (1.f + std::exp(-nd(rng)));
    std::vector<float> o(d);
    ops::delta_rule_step(Sf.data(), q.data(), k.data(), v.data(), g, beta, o.data(), d);
    for (double& s : Sd) s *= std::exp(static_cast<double>(g));
    std::vector<double> kv(d, 0.0), delta(d);
    for (int j = 0; j < d; ++j) for (int i = 0; i < d; ++i) kv[j] += Sd[i * d + j] * k[i];
    for (int j = 0; j < d; ++j) delta[j] = (v[j] - kv[j]) * beta;
    for (int i = 0; i < d; ++i) for (int j = 0; j < d; ++j) Sd[i * d + j] += static_cast<double>(k[i]) * delta[j];
    for (int j = 0; j < d; ++j) {
      double acc = 0;
      for (int i = 0; i < d; ++i) acc += Sd[i * d + j] * q[i];
      CHECK_NEAR(o[j], acc / std::sqrt(static_cast<double>(d)), 1e-5 * (1 + std::fabs(acc)));
    }
  }
}

static void test_conv() {
  // GDN conv: 3-column history, taps w[0..3], tap 3 multiplies the current column
  const int C = 3, T = 12;
  std::vector<float> w = {0.5f, -1.f, 2.f, 3.f,   1.f, 1.f, 1.f, 1.f,   -2.f, 0.f, 0.f, 1.f};
  std::vector<std::vector<float>> x(C, std::vector<float>(T));
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  for (auto& r : x) for (auto& v : r) v = u(rng);
  std::vector<float> st(C * 3, 0.f), cur(C), out(C);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) cur[c] = x[c][t];
    ops::conv4_step(st.data(), cur.data(), w.data(), out.data(), C);
    for (int c = 0; c < C; ++c) {
      double ref = 0;
      for (int k = 0; k < 4; ++k) {
        const int src = t - 3 + k;
        ref += static_cast<double>(w[c * 4 + k]) * (src >= 0 ? x[c][src] : 0.0f);
      }
      CHECK_NEAR(out[c], ref, 1e-6);
    }
  }
  // the state after T steps holds the last 3 columns, oldest first
  for (int c = 0; c < C; ++c)
    for (int k = 0; k < 3; ++k) CHECK(st[c * 3 + k] == x[c][T - 3 + k]);
  // PLE conv: dilation 3, taps at t-9, t-6, t-3, t; 9 history columns
  std::vector<std::vector<float>> y(C, std::vector<float>(40));
  for (auto& r : y) for (auto& v : r) v = u(rng);
  std::vector<float> h(C * 9, 0.f);
  for (int t = 0; t < 40; ++t) {
    for (int c = 0; c < C; ++c) cur[c] = y[c][t];
    ops::conv_ple_step(h.data(), cur.data(), w.data(), out.data(), C);
    for (int c = 0; c < C; ++c) {
      double ref = 0;
      for (int k = 0; k < 4; ++k) {
        const int src = t - 3 * (3 - k);
        ref += static_cast<double>(w[c * 4 + k]) * (src >= 0 ? y[c][src] : 0.0f);
      }
      CHECK_NEAR(out[c], ref, 1e-6);
    }
  }
  for (int c = 0; c < C; ++c)
    for (int k = 0; k < 9; ++k) CHECK(h[c * 9 + k] == y[c][40 - 9 + k]);
}

static void test_topk() {
  int32_t idx[8];
  const float a[6] = {1, 3, 3, 2, 3, 0};
  ops::topk_desc(a, 6, 3, idx);                      // ties: the lower index first
  CHECK(idx[0] == 1 && idx[1] == 2 && idx[2] == 4);
  ops::topk_desc(a, 6, 5, idx);
  CHECK(idx[0] == 1 && idx[1] == 2 && idx[2] == 4 && idx[3] == 3 && idx[4] == 0);
  const float n[3] = {NAN, 1, 2};
  ops::topk_desc(n, 3, 2, idx);                      // NaN ranks last
  CHECK(idx[0] == 2 && idx[1] == 1);
  const float m[3] = {-1, -2, -1};
  ops::topk_desc(m, 3, 2, idx);
  CHECK(idx[0] == 0 && idx[1] == 2);
  const float e[4] = {4, 4, 4, 4};
  ops::topk_desc(e, 4, 2, idx);
  CHECK(idx[0] == 0 && idx[1] == 1);
  ops::topk_desc(e, 4, 9, idx);                      // k larger than n returns n entries
  CHECK(idx[3] == 3);
  // 256 random values: the 8 best, descending, equals a full sort
  std::mt19937 rng(11);
  std::vector<float> v(256);
  for (auto& f : v) f = std::uniform_real_distribution<float>(0, 1)(rng);
  int32_t top[8];
  ops::topk_desc(v.data(), 256, 8, top);
  std::vector<int> all(256);
  for (int i = 0; i < 256; ++i) all[i] = i;
  std::sort(all.begin(), all.end(), [&](int p, int q) { return v[p] > v[q]; });
  for (int i = 0; i < 8; ++i) CHECK(top[i] == all[i]);
}

static void test_quantisers() {
  // BF16: ties round to even
  CHECK(gm::f32_to_bf16(1.00390625f) == 0x3F80);   // halfway between 3F80 and 3F81 -> even
  CHECK(gm::f32_to_bf16(1.01171875f) == 0x3F82);   // halfway between 3F81 and 3F82 -> even
  CHECK(gm::f32_to_bf16(1.0f) == 0x3F80);
  CHECK(gm::f32_to_bf16(-2.0f) == 0xC000);
  CHECK(gm::round_f16(1.00048828125f) == 1.0f);    // 1 + 2^-11: halfway to the next half -> even
  CHECK(gm::round_f16(2049.0f) == 2048.0f);
  CHECK(gm::round_f16(2051.0f) == 2052.0f);
  // Q8_0: amax = 127 -> d = 1, id = 1; round half to even
  float x0[32] = {};
  x0[0] = 127.0f; x0[1] = 2.5f; x0[2] = 3.5f; x0[3] = -2.5f; x0[4] = 126.5f; x0[5] = -127.0f; x0[6] = 0.49f;
  gm::BlockQ8_0 b0;
  gm::quantize_q8_0(x0, &b0, 32);
  CHECK(gm::f16_to_f32(b0.d) == 1.0f);
  CHECK(b0.qs[0] == 127 && b0.qs[1] == 2 && b0.qs[2] == 4 && b0.qs[3] == -2 && b0.qs[4] == 126 && b0.qs[5] == -127 && b0.qs[6] == 0);
  // Q8_K: scale from the SIGNED max-abs element: iscale = -127 / max; d = 1 / iscale
  static float x1[256];
  x1[0] = -127.0f; x1[1] = 2.5f; x1[2] = 3.5f; x1[3] = -2.5f; x1[4] = 100.f; x1[16] = 1.0f;
  gm::BlockQ8_K b1;
  gm::quantize_q8_K(x1, &b1, 256);
  CHECK(b1.d == 1.0f);
  CHECK(b1.qs[0] == -127 && b1.qs[1] == 2 && b1.qs[2] == 4 && b1.qs[3] == -2 && b1.qs[4] == 100 && b1.qs[16] == 1);
  CHECK(b1.bsums[0] == -127 + 2 + 4 - 2 + 100 && b1.bsums[1] == 1);
  // a positive max-abs element makes the scale negative (iscale = -127 / max) and flips the signs of the quants
  x1[0] = 127.0f;
  gm::quantize_q8_K(x1, &b1, 256);
  CHECK(b1.d == -1.0f && b1.qs[0] == -127 && b1.qs[1] == -2 && b1.qs[2] == -4);
  // all zero block
  static float z[256];
  gm::quantize_q8_K(z, &b1, 256);
  CHECK(b1.d == 0.0f && b1.qs[7] == 0);
  // reconstruction error bound on random data
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 3.f);
  for (int i = 0; i < 256; ++i) x1[i] = nd(rng);
  gm::quantize_q8_K(x1, &b1, 256);
  for (int i = 0; i < 256; ++i) CHECK(std::fabs(x1[i] - b1.d * b1.qs[i]) <= 0.5f * std::fabs(b1.d) + 1e-6f);
  int s = 0;
  for (int i = 0; i < 16; ++i) s += b1.qs[i];
  CHECK(s == b1.bsums[0]);
}

static void test_math() {
  // ggml_v_expf against libm over the range that matters
  double worst = 0;
  for (double x = -80; x <= 80; x += 0.0137) {
    const float xf = static_cast<float>(x);
    const double e = std::exp(static_cast<double>(xf));
    worst = std::max(worst, std::fabs(gm::v_expf(xf) - e) / e);
  }
  CHECK(worst < 3e-7);
  CHECK(gm::v_expf(0.f) == 1.0f);
  CHECK(gm::v_expf(-200.f) == 0.0f && std::isinf(gm::v_expf(200.f)));
  // softmax, rms norm, silu
  std::mt19937 rng(9);
  std::normal_distribution<float> nd(0.f, 2.f);
  std::vector<float> x(256), y(256);
  for (auto& v : x) v = nd(rng);
  gm::softmax_row(x.data(), y.data(), 256);
  double mx = *std::max_element(x.begin(), x.end()), den = 0;
  for (float v : x) den += std::exp(v - mx);
  for (int i = 0; i < 256; ++i) CHECK_NEAR(y[i], std::exp(x[i] - mx) / den, 2e-7);
  std::vector<float> g(8);
  for (int i = 0; i < 8; ++i) g[i] = 0.5f + i;
  gm::rms_norm(x.data(), y.data(), 8, 1e-6f, g.data());
  double ss = 0;
  for (int i = 0; i < 8; ++i) ss += static_cast<double>(x[i]) * x[i];
  for (int i = 0; i < 8; ++i) CHECK_NEAR(y[i], x[i] / std::sqrt(ss / 8 + 1e-6) * g[i], 1e-6);
  std::vector<float> a(32), b(32);
  for (auto& v : a) v = nd(rng);
  gm::silu_vec(a.data(), b.data(), 32);
  for (int i = 0; i < 32; ++i) CHECK_NEAR(b[i], a[i] / (1 + std::exp(-static_cast<double>(a[i]))), 3e-7 * (1 + std::fabs(a[i])));
}

// integer dot products against decode-then-float with the dequantised activation (the quantisation of the activation is
// part of both sides, so only the float rounding of the two evaluations differs)
static void test_dots() {
  using gguf::Type;
  struct T { Type t; size_t scale_off[2]; };   // byte offsets of fp16 scale fields that must stay finite
  const T types[] = {{Type::Q8_0, {0, 0}},    {Type::Q4_K, {0, 2}},   {Type::Q5_K, {0, 2}},   {Type::Q6_K, {208, 208}},
                     {Type::IQ4_XS, {0, 0}},  {Type::IQ3_S, {0, 0}},  {Type::IQ3_XXS, {0, 0}}, {Type::IQ2_S, {0, 0}},
                     {Type::IQ2_XS, {0, 0}},  {Type::IQ2_XXS, {0, 0}}, {Type::IQ1_M, {0, 0}}};
  std::mt19937 rng(21);
  const size_t K = 1024;
  for (const T& ty : types) {
    const size_t be = quant::block_elems(ty.t), bb = quant::block_bytes(ty.t), nb = K / be;
    for (int trial = 0; trial < 6; ++trial) {
      std::vector<uint8_t> w(nb * bb);
      for (auto& v : w) v = static_cast<uint8_t>(rng());
      for (size_t b = 0; b < nb; ++b) {
        uint8_t* blk = w.data() + b * bb;
        const uint16_t d = gm::f32_to_f16(0.01f * (1 + trial));
        if (ty.t == Type::IQ1_M) {
          blk[55] = static_cast<uint8_t>((blk[55] & 0x0f) | 0x30);
        } else {
          std::memcpy(blk + ty.scale_off[0], &d, 2);
          if (ty.scale_off[1] != ty.scale_off[0]) std::memcpy(blk + ty.scale_off[1], &d, 2);
        }
      }
      std::vector<float> x(K), wf(K), xq(K);
      for (auto& v : x) v = std::normal_distribution<float>(0.f, 1.f)(rng);
      gm::ActBufs a;
      a.x = x.data();
      a.n = K;
      std::vector<gm::BlockQ8_0> q0(K / 32);
      std::vector<gm::BlockQ8_K> qk(K / 256);
      if (gm::act_format(ty.t) == gm::ActFmt::Q8_0) {
        gm::quantize_q8_0(x.data(), q0.data(), K);
        gm::dequantize_q8_0(q0.data(), xq.data(), K);
        a.q8_0 = q0.data();
      } else {
        gm::quantize_q8_K(x.data(), qk.data(), K);
        gm::dequantize_q8_K(qk.data(), xq.data(), K);
        a.q8_k = qk.data();
      }
      quant::dequantize(ty.t, w.data(), wf.data(), K);
      double ref = 0, mag = 0;
      for (size_t i = 0; i < K; ++i) {
        ref += static_cast<double>(wf[i]) * xq[i];
        mag += std::fabs(static_cast<double>(wf[i]) * xq[i]);
      }
      const float got = gm::vec_dot(ty.t, w.data(), a, K);
      if (!(std::fabs(got - ref) <= 3e-6 * mag + 1e-9)) {
        std::fprintf(stderr, "dot %s trial %d: got %.9g ref %.9g mag %.3g\n", gguf::type_name(ty.t), trial, got, ref, mag);
      }
      CHECK(std::fabs(got - ref) <= 3e-6 * mag + 1e-9);
    }
  }
  // F32 and BF16
  std::vector<float> w(2048), x(2048);
  std::vector<uint16_t> wb(2048), xb(2048);
  for (size_t i = 0; i < 2048; ++i) {
    w[i] = std::normal_distribution<float>(0.f, 1.f)(rng);
    x[i] = std::normal_distribution<float>(0.f, 1.f)(rng);
    wb[i] = gm::f32_to_bf16(w[i]);
    xb[i] = gm::f32_to_bf16(x[i]);
  }
  double ref = 0, mag = 0, refb = 0, magb = 0, refc = 0;
  for (size_t i = 0; i < 2048; ++i) {
    ref += static_cast<double>(w[i]) * x[i];
    mag += std::fabs(static_cast<double>(w[i]) * x[i]);
    const double pb = static_cast<double>(gm::bf16_to_f32(wb[i])) * gm::bf16_to_f32(xb[i]);
    refb += pb;
    magb += std::fabs(pb);
  }
  (void)refc;
  CHECK(std::fabs(gm::dot_f32(w.data(), x.data(), 2048) - ref) <= 3e-6 * mag);
  CHECK(std::fabs(gm::dot_f32_clean(w.data(), x.data(), 2048) - ref) <= 3e-6 * mag);
  gm::ActBufs a;
  a.bf16 = xb.data();
  CHECK(std::fabs(gm::vec_dot(Type::BF16, reinterpret_cast<const uint8_t*>(wb.data()), a, 2048) - refb) <= 3e-6 * magb);
}

static void test_flash() {
  // one head, 5 cells in an arbitrary order, K and V cached as F16; reference: double precision softmax over the same
  // F16-widened K and V with the query kept in float32 (q is NOT rounded to F16: this build's vec_dot_type for F16 is F32)
  std::mt19937 rng(17);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int T = 9;
  std::vector<uint16_t> K(T * 512), V(T * 512);
  for (int i = 0; i < T * 512; ++i) {
    K[i] = gm::f32_to_f16(nd(rng));
    V[i] = gm::f32_to_f16(3.f * nd(rng));
  }
  std::vector<float> q(256);
  for (auto& v : q) v = nd(rng) + 0.0001f;    // values F16 cannot represent
  const int32_t cells[5] = {7, 2, 8, 0, 4};
  for (int g = 0; g < 2; ++g) {
    std::vector<float> out(256);
    ops::flash_head(q.data(), K.data(), V.data(), g, cells, 5, 0.0625f, out.data());
    double sc[5], mx = -1e30;
    for (int c = 0; c < 5; ++c) {
      double d = 0;
      for (int i = 0; i < 256; ++i) d += static_cast<double>(q[i]) * gm::f16_to_f32(K[cells[c] * 512 + g * 256 + i]);
      sc[c] = d * 0.0625;
      mx = std::max(mx, sc[c]);
    }
    double den = 0;
    for (int c = 0; c < 5; ++c) den += std::exp(sc[c] - mx);
    for (int i = 0; i < 256; ++i) {
      double o = 0;
      for (int c = 0; c < 5; ++c) o += std::exp(sc[c] - mx) / den * gm::f16_to_f32(V[cells[c] * 512 + g * 256 + i]);
      CHECK_NEAR(out[i], o, 2e-6 * (1 + std::fabs(o)));
    }
  }
  // one cell: the output is exactly V (softmax of a single score)
  std::vector<float> o1(256);
  const int32_t one[1] = {3};
  ops::flash_head(q.data(), K.data(), V.data(), 1, one, 1, 0.0625f, o1.data());
  for (int i = 0; i < 256; ++i) CHECK(o1[i] == gm::f16_to_f32(V[3 * 512 + 256 + i]));
}

static void test_threads() {
  ThreadPool pool(5);
  std::vector<int> hit(10007, 0);
  pool.parallel_for(hit.size(), 13, [&](size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) hit[i]++;
  });
  bool ok = true;
  for (int v : hit) ok &= v == 1;
  CHECK(ok);
  for (int rep = 0; rep < 50; ++rep) pool.parallel_for(100, 1, [&](size_t b, size_t e) { for (size_t i = b; i < e; ++i) hit[i]++; });
  CHECK(hit[0] == 51 && hit[99] == 51 && hit[100] == 1);
}

static void test_dump_compare() {
  char tmpl[] = "/tmp/rue_ref_unit_XXXXXX";
  const char* base = ::mkdtemp(tmpl);
  CHECK(base != nullptr);
  if (!base) return;
  const std::string A = std::string(base) + "/a", B = std::string(base) + "/b";
  std::mt19937 rng(1);
  std::vector<float> v1(1000), v2(1000), v3(8);
  for (auto& f : v1) f = std::normal_distribution<float>(0.f, 1.f)(rng);
  v2 = v1;
  for (size_t i = 0; i < v2.size(); ++i) v2[i] += 1e-3f * static_cast<float>(i == 500);   // one element off by 1e-3
  for (int i = 0; i < 8; ++i) v3[i] = static_cast<float>(i);
  const int32_t top8[8] = {5, 9, 1, 2, 3, 4, 6, 7};
  {
    DumpWriter wa(A), wb(B);
    Taps ta, tb;
    ta.f32("L0.hc_attn.xn", v1.data(), {1000});
    ta.f32("L0.ffn.wts", v3.data(), {8});
    ta.i32("L0.ffn.top8", top8, {8});
    tb.f32("L0.hc_attn.xn", v2.data(), {1000});
    tb.f32("L0.ffn.wts", v3.data(), {8});
    tb.i32("L0.ffn.top8", top8, {8});
    wa.position(0, 42, &ta, 0, 0.0);
    wb.position(0, 42, &tb, 0, 0.0);
  }
  CompareOptions o;
  o.thr = 1e-4;
  const int exceed = compare_dirs(A, B, o);
  CHECK(exceed == 1);   // xn differs by ~1e-3 / max|v| (about 3) = 3e-4 > 1e-4; the others are identical
  o.thr = 1e-2;
  CHECK(compare_dirs(A, B, o) == 0);
  std::string cmd = std::string("rm -rf ") + base;
  CHECK(std::system(cmd.c_str()) == 0);

  // KL from top-64: P = (0.5, 0.5), Q = (0.25, 0.75): KL = 0.5 ln 2 + 0.5 ln(2/3)
  TopKRow p, q;
  p.pos = q.pos = 0; p.argmax = 0; q.argmax = 1;
  p.lse = q.lse = 0.0;
  p.ids = {0, 1}; p.val = {std::log(0.5f), std::log(0.5f)};
  q.ids = {1, 0}; q.val = {std::log(0.75f), std::log(0.25f)};
  KlStats k = kl_from_top64({p}, {q});
  CHECK(k.n == 1);
  CHECK_NEAR(k.mean_kl, 0.5 * std::log(2.0) + 0.5 * std::log(2.0 / 3.0), 1e-6);
  CHECK(k.top1_mismatch == 1);
  KlStats same = kl_from_top64({p}, {p});
  CHECK_NEAR(same.mean_kl, 0.0, 1e-9);
  CHECK(same.top1_agree == 1.0);
}

// ---------------------------------------------------------------------------------------------------------------
// act32 (a32.hpp): hand-computed blocks, the GPU policy for zero / tiny / Inf / NaN blocks, error bound, sums, Mode name
static void test_act32() {
  CHECK(parse_mode("act32") == Mode::Act32);
  CHECK(std::string(mode_name(Mode::Act32)) == "act32");
  // maxabs 127 -> d = 1, inv = 1: q = round_half_even(x): 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> -0, -3.5 -> -4, 126.5 -> 126 (even)
  float x[64] = {};
  x[0] = 127.0f; x[1] = 0.5f; x[2] = 1.5f; x[3] = 2.5f; x[4] = -0.5f; x[5] = -3.5f; x[6] = 126.5f; x[7] = -127.0f;
  float out[64], d[2];
  int8_t q[64];
  int32_t sums[4];
  a32::quantize(x, 64, d, q, sums);
  a32::round_trip(x, 64, out);
  CHECK(d[0] == 1.0f && d[1] == 0.0f);
  CHECK(q[0] == 127 && q[1] == 0 && q[2] == 2 && q[3] == 2 && q[4] == 0 && q[5] == -4 && q[6] == 126 && q[7] == -127);
  for (int i = 0; i < 64; ++i) CHECK(out[i] == static_cast<float>(q[i]) * d[i / 32]);
  CHECK(sums[0] == 127 + 0 + 2 + 2 + 0 - 4 + 126 - 127 && sums[1] == 0 && sums[2] == 0 && sums[3] == 0);   // the second block is all zero
  // policy blocks: exact zero for +-Inf, below 2^-118, all zero; a NaN lane is q = 0 and ignored by the maximum
  float y[32 * 4] = {};
  for (int i = 0; i < 32; ++i) y[i] = 1.0f + i;
  y[32 + 3] = INFINITY;
  y[32 + 4] = 5.0f;
  for (int i = 0; i < 32; ++i) y[64 + i] = 1e-37f * (i + 1);        // maxabs 3.2e-36 > 2^-118 = 3.0e-36: a normal block
  for (int i = 0; i < 32; ++i) y[96 + i] = 1e-38f * (i + 1);        // maxabs 3.2e-37 < 2^-118: exact zero block
  y[64 + 7] = NAN;
  float yo[128];
  a32::round_trip(y, 128, yo);
  for (int i = 0; i < 32; ++i) CHECK(std::fabs(yo[i] - y[i]) <= 0.5f * 32.0f / 127.0f * 1.0001f);
  for (int i = 0; i < 32; ++i) CHECK(yo[32 + i] == 0.0f);
  CHECK(yo[64 + 7] == 0.0f && yo[64 + 31] > 0.0f);
  for (int i = 0; i < 32; ++i) CHECK(yo[96 + i] == 0.0f);
  // random vectors: |round trip - x| <= d / 2 (+ float slack), and dequantised values q*d equal quantize()'s q and d
  std::mt19937_64 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> v(2048), r(2048), dd(64);
  std::vector<int8_t> qq(2048);
  std::vector<int32_t> ss(128);
  for (int rep = 0; rep < 20; ++rep) {
    for (auto& e : v) e = nd(rng) * (rep % 3 == 0 ? 30.0f : 0.7f);
    a32::round_trip(v.data(), v.size(), r.data());
    a32::quantize(v.data(), v.size(), dd.data(), qq.data(), ss.data());
    bool ok = true;
    for (size_t i = 0; i < v.size(); ++i) {
      if (r[i] != static_cast<float>(qq[i]) * dd[i / 32]) ok = false;
      if (std::fabs(r[i] - v[i]) > 0.5f * dd[i / 32] * 1.001f + 1e-30f) ok = false;
    }
    for (size_t b = 0; b < 64; ++b) {
      int s0 = 0, s1 = 0;
      for (int i = 0; i < 16; ++i) { s0 += qq[32 * b + i]; s1 += qq[32 * b + 16 + i]; }
      if (ss[2 * b] != s0 || ss[2 * b + 1] != s1) ok = false;
    }
    CHECK(ok);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// a state snapshot survives a round trip through the disk format (state_io.hpp)
static void test_state_io() {
  State st;
  st.n_pos = 9;
  st.tokens = {5, 6, 7, 8, 9, 10, 11, 12, 13};
  st.conv.assign(30, std::vector<float>(8192 * 3));
  st.S.assign(30, std::vector<float>(static_cast<size_t>(32) * 128 * 128));
  st.ple_hist.assign(static_cast<size_t>(8192) * 9, 0.0f);
  st.attn.resize(10);
  std::mt19937 g(3);
  for (auto& v : st.conv) for (auto& e : v) e = static_cast<float>(g() % 1000) / 7.0f;
  for (auto& v : st.S) for (size_t i = 0; i < v.size(); i += 97) v[i] = static_cast<float>(g() % 1000) / 13.0f;
  for (auto& e : st.ple_hist) e = static_cast<float>(g() % 100);
  for (auto& c : st.attn) {
    c.k.resize(9 * 512); c.v.resize(9 * 512); c.raw.resize(9 * 128); c.pool.resize(2 * 128);
    for (auto& e : c.k) e = static_cast<uint16_t>(g());
    for (auto& e : c.v) e = static_cast<uint16_t>(g());
    for (auto& e : c.raw) e = static_cast<uint16_t>(g());
    for (auto& e : c.pool) e = static_cast<uint16_t>(g());
  }
  char tmpl[] = "/tmp/rue_state_testXXXXXX";
  const char* dir = mkdtemp(tmpl);
  CHECK(dir != nullptr);
  if (!dir) return;
  save_state(st, dir);
  State b = load_state(dir);
  CHECK(b.n_pos == 9 && b.tokens == st.tokens && b.conv == st.conv && b.S == st.S && b.ple_hist == st.ple_hist);
  bool same = b.attn.size() == 10;
  for (size_t i = 0; same && i < 10; ++i) same = b.attn[i].k == st.attn[i].k && b.attn[i].v == st.attn[i].v && b.attn[i].raw == st.attn[i].raw && b.attn[i].pool == st.attn[i].pool;
  CHECK(same);
  std::string cmd = std::string("rm -rf ") + dir;
  if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "could not remove %s\n", dir);
}

// Mistral 5 Nano reference pieces that need no model: the padded cache length, the BF16 dot against its emulation (bit for
// bit when the machine has the instruction), the x86 MXFP4 x Q8_0 order, the oracle-dump-to-tap conversion.
static void test_nc_ref() {
  CHECK(nc::padded_n_kv(1, 4096) == 256);
  CHECK(nc::padded_n_kv(256, 4096) == 256);
  CHECK(nc::padded_n_kv(257, 4096) == 512);
  CHECK(nc::padded_n_kv(4000, 4096) == 4096);
  CHECK(nc::padded_n_kv(100, 200) == 200);

  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (size_t n : {64u, 768u, 3072u, 4160u}) {
    std::vector<uint16_t> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      a[i] = gm::f32_to_bf16(nd(rng) * 0.05f);
      b[i] = gm::f32_to_bf16(nd(rng) * 3.0f);
    }
    double exact = 0;
    for (size_t i = 0; i < n; ++i) exact += static_cast<double>(gm::bf16_to_f32(a[i])) * gm::bf16_to_f32(b[i]);
    const float hw = nc::dot_bf16_ggml(a.data(), b.data(), n), em = nc::dot_bf16_emul(a.data(), b.data(), n);
    CHECK_NEAR(em, exact, 1e-4 * (1.0 + std::fabs(exact)));
    if (nc::have_bf16_instructions()) CHECK(std::memcmp(&hw, &em, 4) == 0);
  }

  for (size_t nb : {2u, 24u, 25u, 128u}) {
    const size_t n = nb * 32;
    std::vector<uint8_t> w(nb * 17);
    for (size_t b = 0; b < nb; ++b) {
      w[b * 17] = static_cast<uint8_t>(118 + rng() % 8);
      for (int j = 1; j < 17; ++j) w[b * 17 + j] = static_cast<uint8_t>(rng());
    }
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    std::vector<gm::BlockQ8_0> q(nb);
    gm::quantize_q8_0(x.data(), q.data(), n);
    const uint8_t* qb = reinterpret_cast<const uint8_t*>(q.data());
    std::vector<float> wf(n), xq(n);
    quant::dequant_mxfp4(w.data(), wf.data(), nb);
    gm::dequantize_q8_0(q.data(), xq.data(), n);
    double exact = 0, mag = 0;
    for (size_t i = 0; i < n; ++i) {
      exact += static_cast<double>(wf[i]) * xq[i];
      mag += std::fabs(static_cast<double>(wf[i]) * xq[i]);
    }
    const float x86 = nc::dot_mxfp4_q8_0_x86(w.data(), qb, n), gen = quant::vec_dot_mxfp4_q8_0(w.data(), qb, n);
    CHECK_NEAR(x86, exact, 1e-6 * mag + 1e-30);
    CHECK_NEAR(x86, gen, 1e-6 * mag + 1e-30);
  }
  {   // a hand-computed pair of blocks (exact in float, so it checks the nibble layout and scales, not the summation order)
    std::vector<uint8_t> w(2 * 17, 0);
    w[0] = 127;   // scale 2^-1 (e8m0 half)
    w[17] = 127;
    for (int j = 1; j < 17; ++j) w[j] = w[17 + j] = 0x11;   // every element = kvalues[1] = 1
    std::vector<gm::BlockQ8_0> q(2);
    for (int b = 0; b < 2; ++b) {
      q[b].d = gm::f32_to_f16(1.0f);
      for (int j = 0; j < 32; ++j) q[b].qs[j] = static_cast<int8_t>(j + 1);
    }
    // lane l of a block = sum of (4l+1 .. 4l+4) = 16l + 10; scaled by 0.5; two blocks -> 16l + 10 per lane
    const float got = nc::dot_mxfp4_q8_0_x86(w.data(), reinterpret_cast<const uint8_t*>(q.data()), 64);
    CHECK(got == 528.0f);   // sum over l of (16l + 10) = 448 + 80
  }

  // oracle dump -> taps: names "X-N" -> "LN.X", repeats get "#k", F16 data become float32
  char tmpl[] = "/tmp/rue_nc_dump_XXXXXX";
  const char* dir = mkdtemp(tmpl);
  CHECK(dir != nullptr);
  if (!dir) return;
  const std::string od = std::string(dir) + "/oracle", ud = std::string(dir) + "/taps";
  ::mkdir(od.c_str(), 0775);
  ::mkdir((od + "/data").c_str(), 0775);
  FILE* f = std::fopen((od + "/index.tsv").c_str(), "w");
  std::fprintf(f, "pos\tname\top\tshape\tdtype\tfile\tsum\tmin\tmax\tord\tnan\tinf\tsrcs\tnote\n");
  std::fprintf(f, "0\tl_out-0\tADD\t3x2x1x1\tf32\tdata/a.bin\t0\t0\t0\t0\t0\t0\t-\t-\n");
  std::fprintf(f, "0\tnorm-1\tMUL\t2x1x1x1\tf16\tdata/b.bin\t0\t0\t0\t1\t0\t0\t-\t-\n");
  std::fprintf(f, "0\tnorm-1\tMUL\t2x1x1x1\tf32\tdata/c.bin\t0\t0\t0\t2\t0\t0\t-\t-\n");
  std::fprintf(f, "0\tresult_norm\tMUL\t2x1x1x1\tf32\t-\t0\t0\t0\t3\t0\t0\t-\t-\n");
  std::fclose(f);
  const float av[6] = {1, 2, 3, 4, 5, 6}, cv[2] = {7, 8};
  const uint16_t bv[2] = {gm::f32_to_f16(0.5f), gm::f32_to_f16(-2.0f)};
  f = std::fopen((od + "/data/a.bin").c_str(), "wb"); std::fwrite(av, 4, 6, f); std::fclose(f);
  f = std::fopen((od + "/data/b.bin").c_str(), "wb"); std::fwrite(bv, 2, 2, f); std::fclose(f);
  f = std::fopen((od + "/data/c.bin").c_str(), "wb"); std::fwrite(cv, 4, 2, f); std::fclose(f);
  CHECK(nc::is_nc_oracle_dump(od));
  CHECK(nc::oracle_to_taps(od, ud) == 3);
  auto rows = read_index(ud);
  CHECK(rows.size() == 3);
  if (rows.size() == 3) {
    CHECK(rows[0].name == "L0.l_out" && rows[1].name == "L1.norm" && rows[2].name == "L1.norm#1");
    auto b1 = read_file_bytes(ud + "/" + rows[1].file);
    CHECK(b1.size() == 8 && reinterpret_cast<const float*>(b1.data())[1] == -2.0f);
    auto b0 = read_file_bytes(ud + "/" + rows[0].file);
    CHECK(b0.size() == 24 && reinterpret_cast<const float*>(b0.data())[5] == 6.0f);
  }
  std::string cmd = std::string("rm -rf ") + dir;
  if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "could not remove %s\n", dir);
}

int main() {
  test_ngram();
  test_rope();
  test_delta_rule();
  test_conv();
  test_topk();
  test_quantisers();
  test_math();
  test_dots();
  test_flash();
  test_threads();
  test_dump_compare();
  test_act32();
  test_state_io();
  test_nc_ref();
  std::printf("ref_unit_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
