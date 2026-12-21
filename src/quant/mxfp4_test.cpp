// Unit test of MXFP4 (GGUF type 39): the decoder and the MXFP4 x Q8_0 dot product (quant/mxfp4.cpp). No model file, no ggml.
//   * testdata/mxfp4.bin: blocks, activations and the results of ggml's own functions (tools/oracle/mxfp4_fixture.c, run on the
//     box against the llama.cpp tree src-m5n): decoder bit for bit, the scalar dot product bit for bit, ggml's default CPU dot
//     product (another summation order) within rounding;
//   * hand-built blocks whose values are derived from the E2M1 / E8M0 definitions, not from the code under test.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "quant/quant.hpp"

using namespace rue;
using gguf::Type;

static int g_bad = 0, g_checks = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_bad;                                                               \
    }                                                                        \
  } while (0)
#define CHECK_THROWS(expr, needle)                                                                          \
  do {                                                                                                      \
    ++g_checks;                                                                                             \
    bool threw_ = false;                                                                                    \
    std::string msg_;                                                                                       \
    try {                                                                                                   \
      (void)(expr);                                                                                         \
    } catch (const rue::Error& e_) {                                                                        \
      threw_ = true;                                                                                        \
      msg_ = e_.what();                                                                                     \
    }                                                                                                       \
    if (!threw_ || msg_.find(needle) == std::string::npos) {                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s: expected Error containing '%s', got '%s'\n", __FILE__, __LINE__, \
                   #expr, needle, threw_ ? msg_.c_str() : "(no exception)");                                \
      ++g_bad;                                                                                              \
    }                                                                                                       \
  } while (0)

static uint32_t bits_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
static bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// The value of an E2M1 nibble (sign, 2 exponent bits, 1 mantissa bit) from the format definition: 0, 0.5, 1, 1.5, 2, 3, 4, 6, signed.
static double e2m1(int nib) {
  const int s = nib >> 3, e = (nib >> 1) & 3, m = nib & 1;
  const double mag = e == 0 ? 0.5 * m : std::ldexp(1.0 + 0.5 * m, e - 1);
  return s ? -mag : mag;
}

static void test_geometry() {
  CHECK(quant::block_elems(Type::MXFP4) == 32);
  CHECK(quant::block_bytes(Type::MXFP4) == 17);
  CHECK(quant::bits_per_weight(Type::MXFP4) == 4.25f);
  CHECK(quant::supported(Type::MXFP4));
  CHECK(!quant::supported(Type::NVFP4) && !quant::supported(Type::F8_E4M3));
}

static void test_e8m0() {
  // 2^(e-128): half of the E8M0 scale 2^(e-127), because the stored E2M1 values are doubled
  CHECK(bits_of(quant::e8m0_to_f32_half(127)) == bits_of(0.5f));
  CHECK(bits_of(quant::e8m0_to_f32_half(128)) == bits_of(1.0f));
  CHECK(bits_of(quant::e8m0_to_f32_half(120)) == bits_of(0x1p-8f));
  CHECK(bits_of(quant::e8m0_to_f32_half(254)) == bits_of(0x1p126f));
  CHECK(bits_of(quant::e8m0_to_f32_half(255)) == bits_of(0x1p127f));   // not a NaN here, as in ggml
  CHECK(bits_of(quant::e8m0_to_f32_half(2)) == bits_of(0x1p-126f));    // the smallest normal
  CHECK(bits_of(quant::e8m0_to_f32_half(1)) == bits_of(0x1p-127f));    // denormals
  CHECK(bits_of(quant::e8m0_to_f32_half(0)) == bits_of(0x1p-128f));
  for (int e = 0; e < 256; e++) CHECK(quant::e8m0_to_f32_half(uint8_t(e)) == float(std::ldexp(1.0, e - 128)));
}

// Every nibble pair at every scale, against the format definition: element j is the low nibble of byte j, element j + 16 the high one.
static void test_hand_blocks() {
  for (int e : {0, 1, 2, 100, 127, 128, 129, 200, 254, 255}) {
    uint8_t blk[17];
    blk[0] = uint8_t(e);
    for (int j = 0; j < 16; j++) blk[1 + j] = uint8_t(j | ((15 - j) << 4));
    float y[32];
    quant::dequant_mxfp4(blk, y, 1);
    bool ok = true;
    for (int j = 0; j < 16; j++) {
      ok = ok && y[j] == float(e2m1(j) * std::ldexp(1.0, e - 127));
      ok = ok && y[16 + j] == float(e2m1(15 - j) * std::ldexp(1.0, e - 127));
    }
    CHECK(ok);
    CHECK(bits_of(y[8]) == 0u && bits_of(y[16 + 7]) == 0u);   // nibble 8 is "-0" in E2M1 but ggml's table holds +0
  }
  // fixed expectations typed out (scale 1: e = 127 gives the E2M1 values themselves)
  uint8_t blk[17] = {127, 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE, 0, 0, 0, 0, 0, 0, 0, 0};
  float y[32];
  quant::dequant_mxfp4(blk, y, 1);
  // byte j holds element j (low nibble) and element j + 16 (high nibble): bytes 0x10 0x32 0x54 0x76 0x98 0xBA 0xDC 0xFE, then zeros
  const float want[32] = {0.f, 1.f, 2.f, 4.f, 0.f, -1.f, -2.f, -4.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
                          0.5f, 1.5f, 3.f, 6.f, -0.5f, -1.5f, -3.f, -6.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  CHECK(same_bits(y, want, 32));
  // two blocks in a row with different scales
  uint8_t two[34];
  std::memset(two, 0x22, sizeof two);   // every nibble = 2 (value 1.0 before scaling)
  two[0] = 127;
  two[17] = 130;
  float y2[64];
  quant::dequant_mxfp4(two, y2, 2);
  bool ok = true;
  for (int j = 0; j < 32; j++) ok = ok && y2[j] == 1.0f && y2[32 + j] == 8.0f;
  CHECK(ok);
  quant::dequant_mxfp4(two, y2, 0);   // zero blocks: nothing to do
}

static void test_dot_hand() {
  // MXFP4 block, scale 2^-1 (e = 127) with every nibble 7 (stored 12): and a Q8_0 block d = 1 (fp16 0x3c00), q = 1 -> 32 * 12 * 0.5
  uint8_t w[17], a[34];
  w[0] = 127;
  std::memset(w + 1, 0x77, 16);
  a[0] = 0x00;
  a[1] = 0x3c;
  std::memset(a + 2, 1, 32);
  CHECK(quant::vec_dot_mxfp4_q8_0(w, a, 32) == 192.0f);
  // the low nibbles meet the first 16 activations, the high nibbles the last 16: nibbles 1 (low) and 0xF (-12, high)
  std::memset(w + 1, 0xF1, 16);
  for (int j = 0; j < 32; j++) a[2 + j] = uint8_t(int8_t(j < 16 ? 2 : -3));
  // sum = 16 * (1 * 2) + 16 * (-12 * -3) = 32 + 576 = 608, times d = 1 * 0.5
  CHECK(quant::vec_dot_mxfp4_q8_0(w, a, 32) == 304.0f);
  // a zero scale of the activations (d = 0) gives exactly zero whatever the quants
  a[0] = a[1] = 0;
  CHECK(bits_of(quant::vec_dot_mxfp4_q8_0(w, a, 32)) == 0u);
  CHECK(quant::vec_dot_mxfp4_q8_0(w, a, 0) == 0.0f);
  CHECK_THROWS(quant::vec_dot_mxfp4_q8_0(w, a, 33), "whole number of blocks");
}

struct Fixture {
  uint32_t nb_w = 0, nb_a = 0, n_cases = 0;
  std::vector<uint8_t> w, q8;
  std::vector<float> deq, act, dot1;
  struct Case { uint32_t n; float generic, cpu; };
  std::vector<Case> cases;
};

static bool load_fixture(Fixture& fx) {
  const std::string path = std::string(RUE_QUANT_TESTDATA_DIR) + "/mxfp4.bin";
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
    return false;
  }
  char magic[4];
  uint32_t hdr[4];
  f.read(magic, 4);
  f.read(reinterpret_cast<char*>(hdr), 16);
  if (!f || std::memcmp(magic, "RUEX", 4) != 0 || hdr[0] != 1) {
    std::fprintf(stderr, "FAIL: %s is not a version 1 mxfp4 fixture\n", path.c_str());
    return false;
  }
  fx.nb_w = hdr[1], fx.nb_a = hdr[2], fx.n_cases = hdr[3];
  fx.w.resize(fx.nb_w * 17);
  fx.deq.resize(fx.nb_w * 32);
  fx.act.resize(fx.nb_a * 32);
  fx.q8.resize(fx.nb_a * 34);
  fx.dot1.resize(fx.nb_a);
  f.read(reinterpret_cast<char*>(fx.w.data()), std::streamsize(fx.w.size()));
  f.read(reinterpret_cast<char*>(fx.deq.data()), std::streamsize(fx.deq.size() * 4));
  f.read(reinterpret_cast<char*>(fx.act.data()), std::streamsize(fx.act.size() * 4));
  f.read(reinterpret_cast<char*>(fx.q8.data()), std::streamsize(fx.q8.size()));
  f.read(reinterpret_cast<char*>(fx.dot1.data()), std::streamsize(fx.dot1.size() * 4));
  for (uint32_t c = 0; c < fx.n_cases; c++) {
    Fixture::Case k{};
    f.read(reinterpret_cast<char*>(&k.n), 4);
    f.read(reinterpret_cast<char*>(&k.generic), 4);
    f.read(reinterpret_cast<char*>(&k.cpu), 4);
    fx.cases.push_back(k);
  }
  if (!f) {
    std::fprintf(stderr, "FAIL: %s is truncated\n", path.c_str());
    return false;
  }
  return true;
}

static void test_golden(const Fixture& fx) {
  CHECK(fx.nb_w == 72 && fx.nb_a == 64 && fx.cases.size() == 6);
  // the scale bytes of the fixture include the extremes 0, 1, 2, 3, 127, 128, 254, 255
  CHECK(fx.w[64 * 17] == 0 && fx.w[71 * 17] == 255);
  std::vector<float> got(fx.deq.size(), 1234.f);
  quant::dequant_mxfp4(fx.w.data(), got.data(), fx.nb_w);
  CHECK(same_bits(got.data(), fx.deq.data(), got.size()));
  quant::dequantize(Type::MXFP4, fx.w.data(), got.data(), got.size());   // through the type registry
  CHECK(same_bits(got.data(), fx.deq.data(), got.size()));
  bool ok = true;   // block by block: no dependence on neighbours
  float one[32];
  for (uint32_t b = 0; b < fx.nb_w; b++) {
    quant::dequant_mxfp4(fx.w.data() + b * 17, one, 1);
    ok = ok && same_bits(one, fx.deq.data() + b * 32, 32);
  }
  CHECK(ok);
  std::vector<uint8_t> shifted(fx.w.size() + 1);   // unaligned source
  std::memcpy(shifted.data() + 1, fx.w.data(), fx.w.size());
  quant::dequant_mxfp4(shifted.data() + 1, got.data(), fx.nb_w);
  CHECK(same_bits(got.data(), fx.deq.data(), got.size()));
  CHECK_THROWS(quant::dequantize(Type::MXFP4, fx.w.data(), got.data(), 33), "whole number");

  // rows of a tensor: [64, 6] = 6 rows of 2 blocks; row r, expert-style addressing is the generic one
  gguf::Tensor t;
  t.name = "synthetic_exps";
  t.type = Type::MXFP4;
  t.dims = {64, 3, 2};
  t.nbytes = 6 * 34;
  t.data = fx.w.data();
  CHECK(t.row_bytes() == 34 && t.n_rows() == 6);
  std::vector<float> rows(64 * 3);
  quant::dequantize_rows(t, 2, 3, rows.data());
  CHECK(same_bits(rows.data(), fx.deq.data() + 2 * 64, 64 * 3));
}

static void test_dot(const Fixture& fx) {
  const size_t nb = fx.nb_a;
  // the dequantised activations, from the Q8_0 blocks themselves
  std::vector<double> qa(nb * 32);
  for (size_t b = 0; b < nb; b++) {
    uint16_t dh;
    std::memcpy(&dh, fx.q8.data() + b * 34, 2);
    const double d = quant::f16_to_f32(dh);
    for (int j = 0; j < 32; j++) qa[b * 32 + j] = d * int8_t(fx.q8[b * 34 + 2 + j]);
  }
  // one block at a time: bit for bit
  bool ok = true;
  for (size_t b = 0; b < nb; b++)
    ok = ok && bits_of(quant::vec_dot_mxfp4_q8_0(fx.w.data() + b * 17, fx.q8.data() + b * 34, 32)) == bits_of(fx.dot1[b]);
  CHECK(ok);
  CHECK(bits_of(fx.dot1[10]) == 0u);   // the all-zero activation block
  for (const auto& c : fx.cases) {
    const float got = quant::vec_dot_mxfp4_q8_0(fx.w.data(), fx.q8.data(), c.n * 32);
    CHECK(bits_of(got) == bits_of(c.generic));   // ggml_vec_dot_mxfp4_q8_0_generic
    // against the decoded values: float rounding only. Sum of |terms| bounds the error of a float sum of c.n partial sums.
    double exact = 0, l1 = 0;
    for (size_t i = 0; i < size_t(c.n) * 32; i++) {
      const double t = double(fx.deq[i]) * qa[i];
      exact += t;
      l1 += std::fabs(t);
    }
    const double bound = 2.0 * (c.n + 1) * 0x1p-24 * l1;
    CHECK(std::fabs(double(got) - exact) <= bound);
    // ggml's default CPU function sums in another order (8 lanes, fused multiply-add): equal up to the same rounding
    CHECK(std::fabs(double(got) - double(c.cpu)) <= bound);
  }
  // unaligned operands
  std::vector<uint8_t> w2(fx.w.size() + 1), q2(fx.q8.size() + 1);
  std::memcpy(w2.data() + 1, fx.w.data(), fx.w.size());
  std::memcpy(q2.data() + 1, fx.q8.data(), fx.q8.size());
  CHECK(bits_of(quant::vec_dot_mxfp4_q8_0(w2.data() + 1, q2.data() + 1, 64 * 32)) == bits_of(fx.cases.back().generic));
}

int main() {
  test_geometry();
  test_e8m0();
  test_hand_blocks();
  test_dot_hand();
  Fixture fx;
  if (!load_fixture(fx)) return 1;
  test_golden(fx);
  test_dot(fx);
  std::printf("mxfp4_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
