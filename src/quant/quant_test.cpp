// Unit test of the CPU decoders without a model file or ggml: golden vectors generated once from ggml
// (testdata/*.bin, bit-for-bit comparison), hand-computed blocks, table invariants, row addressing, error handling.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "quant/quant.hpp"
#include "quant/tables.hpp"

using namespace rue;
using gguf::Type;
namespace tables = rue::quant::tables;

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

static bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

static const Type kTypes[] = {Type::F32, Type::F16, Type::BF16, Type::Q4_0, Type::Q8_0, Type::Q4_K, Type::Q5_K,
                              Type::Q6_K, Type::IQ4_NL, Type::IQ4_XS, Type::IQ3_S, Type::IQ3_XXS, Type::IQ2_S,
                              Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_S, Type::IQ1_M};

static void test_geometry() {
  struct Row { Type t; size_t e, b; float bpw; };
  const Row rows[] = {
      {Type::F32, 1, 4, 32}, {Type::F16, 1, 2, 16}, {Type::BF16, 1, 2, 16}, {Type::Q4_0, 32, 18, 4.5f},
      {Type::Q8_0, 32, 34, 8.5f}, {Type::Q4_K, 256, 144, 4.5f}, {Type::Q5_K, 256, 176, 5.5f},
      {Type::Q6_K, 256, 210, 6.5625f}, {Type::IQ4_NL, 32, 18, 4.5f}, {Type::IQ4_XS, 256, 136, 4.25f},
      {Type::IQ3_S, 256, 110, 3.4375f}, {Type::IQ3_XXS, 256, 98, 3.0625f}, {Type::IQ2_S, 256, 82, 2.5625f},
      {Type::IQ2_XS, 256, 74, 2.3125f}, {Type::IQ2_XXS, 256, 66, 2.0625f}, {Type::IQ1_S, 256, 50, 1.5625f},
      {Type::IQ1_M, 256, 56, 1.75f},
  };
  for (const Row& r : rows) {
    CHECK(quant::block_elems(r.t) == r.e);
    CHECK(quant::block_bytes(r.t) == r.b);
    CHECK(quant::bits_per_weight(r.t) == r.bpw);
    CHECK(quant::supported(r.t));
  }
  CHECK(!quant::supported(Type::Q2_K) && !quant::supported(Type::Q4_1) && !quant::supported(Type::I8) &&
        !quant::supported(Type(4)));
  CHECK(quant::bits_per_weight(Type(4)) == 0.f);
}

static void test_conversions() {
  CHECK(quant::f16_to_f32(0x3c00) == 1.0f);
  CHECK(quant::f16_to_f32(0xc000) == -2.0f);
  CHECK(quant::f16_to_f32(0x7bff) == 65504.0f);
  CHECK(quant::f16_to_f32(0x0001) == 0x1p-24f);
  CHECK(quant::f16_to_f32(0x03ff) == 1023 * 0x1p-24f);
  CHECK(quant::f16_to_f32(0x0400) == 0x1p-14f);
  CHECK(quant::f16_to_f32(0x0000) == 0.0f && !std::signbit(quant::f16_to_f32(0x0000)));
  CHECK(quant::f16_to_f32(0x8000) == 0.0f && std::signbit(quant::f16_to_f32(0x8000)));
  CHECK(std::isinf(quant::f16_to_f32(0x7c00)) && quant::f16_to_f32(0x7c00) > 0);
  CHECK(std::isinf(quant::f16_to_f32(0xfc00)) && quant::f16_to_f32(0xfc00) < 0);
  CHECK(std::isnan(quant::f16_to_f32(0x7e00)) && std::isnan(quant::f16_to_f32(0x7c01)));
  CHECK(quant::f16_to_f32(0x3555) == 0.333251953125f);
  CHECK(quant::bf16_to_f32(0x3f80) == 1.0f && quant::bf16_to_f32(0xc000) == -2.0f);
  CHECK(quant::bf16_to_f32(0x0000) == 0.0f && std::isinf(quant::bf16_to_f32(0x7f80)));
}

static void test_hand_blocks() {
  // Q8_0: d = 0.5, qs[j] = j - 16
  {
    uint8_t blk[34] = {0x00, 0x38};
    for (int j = 0; j < 32; j++) blk[2 + j] = uint8_t(int8_t(j - 16));
    float y[32];
    quant::dequantize(Type::Q8_0, blk, y, 32);
    bool ok = true;
    for (int j = 0; j < 32; j++) ok = ok && y[j] == 0.5f * float(j - 16);
    CHECK(ok);
  }
  // Q4_0: d = 1, qs[j] = low nibble j%16, high nibble 15 - j%16: y[j] = lo - 8, y[j+16] = hi - 8
  {
    uint8_t blk[18] = {0x00, 0x3c};
    for (int j = 0; j < 16; j++) blk[2 + j] = uint8_t(j | ((15 - j) << 4));
    float y[32];
    quant::dequantize(Type::Q4_0, blk, y, 32);
    bool ok = true;
    for (int j = 0; j < 16; j++) ok = ok && y[j] == float(j - 8) && y[j + 16] == float(15 - j - 8);
    CHECK(ok);
  }
  // IQ4_NL: d = 2, nibble i maps to 2 * kvalues[i]
  {
    uint8_t blk[18] = {0x00, 0x40};
    for (int j = 0; j < 16; j++) blk[2 + j] = uint8_t(j | (((j + 5) & 15) << 4));
    float y[32];
    quant::dequantize(Type::IQ4_NL, blk, y, 32);
    bool ok = true;
    for (int j = 0; j < 16; j++)
      ok = ok && y[j] == 2.0f * tables::kvalues_iq4nl[j] && y[j + 16] == 2.0f * tables::kvalues_iq4nl[(j + 5) & 15];
    CHECK(ok);
  }
  // Q4_K: d = 1, dmin = 2; scale0 = 3, min0 = 1 (sub-block 0), scale1 = 5, min1 = 4 (sub-block 1); qs[l] = l | (15-l)<<4 (l<16)
  {
    uint8_t blk[144] = {};
    blk[1] = 0x3c;   // d = 1.0
    blk[3] = 0x40;   // dmin = 2.0
    blk[4 + 0] = 3; blk[4 + 1] = 5; blk[4 + 4] = 1; blk[4 + 5] = 4;
    for (int l = 0; l < 32; l++) blk[16 + l] = uint8_t((l & 15) | ((15 - (l & 15)) << 4));
    float y[256];
    quant::dequantize(Type::Q4_K, blk, y, 256);
    bool ok = true;
    for (int l = 0; l < 32; l++) {
      ok = ok && y[l] == 3.0f * float(l & 15) - 2.0f * 1.0f;
      ok = ok && y[32 + l] == 5.0f * float(15 - (l & 15)) - 2.0f * 4.0f;
    }
    CHECK(ok);
    for (int i = 64; i < 256; i++) CHECK(y[i] == 0.0f);
  }
  // Q6_K: d = 0.5, scale[0] = 2, ql all 0x21 -> q (lo) = 1 | (qh=0) -> 1 - 32 = -31; y[0] = 0.5 * 2 * -31
  {
    uint8_t blk[210] = {};
    std::memset(blk, 0x21, 128);   // ql
    blk[192] = 2;                  // scales[0]
    blk[208] = 0x00; blk[209] = 0x38;   // d = 0.5
    float y[256];
    quant::dequantize(Type::Q6_K, blk, y, 256);
    CHECK(y[0] == 0.5f * 2 * -31.0f);
    CHECK(y[15] == 0.5f * 2 * -31.0f);
    CHECK(y[16] == 0.0f);      // scale[1] = 0
    CHECK(y[64] == 0.0f);      // scales[4] = 0 and q3 = (0x2) - 32
  }
  // IQ2_XXS: d = 1; group 0: grid index 0 (iq2xxs_grid[0] = 0x0808080808080808), signs code 0, scale nibble 3
  // -> db = 1 * (0.5 + 3) * 0.25 = 0.875, y = 0.875 * 8 = 7 for the first 8 values (index 0 gives all 8s)
  {
    uint8_t blk[66] = {0x00, 0x3c};
    uint32_t aux1 = 3u << 28;
    std::memcpy(blk + 2 + 4, &aux1, 4);
    float y[256];
    quant::dequantize(Type::IQ2_XXS, blk, y, 256);
    CHECK(y[0] == 7.0f && y[7] == 7.0f && y[8] == 7.0f && y[31] == 7.0f);
    // sign code 1 (-> ksigns[1] = 129: bits 0 and 7) on the first 8 values negates values 0 and 7
    aux1 |= 1u;
    std::memcpy(blk + 2 + 4, &aux1, 4);
    quant::dequantize(Type::IQ2_XXS, blk, y, 256);
    CHECK(y[0] == -7.0f && y[1] == 7.0f && y[6] == 7.0f && y[7] == -7.0f && y[8] == 7.0f);
  }
  // IQ3_S: d = 1; all-zero block: grid index 0 = iq3s_grid[0] (bytes 1,1,1,1), scale nibble 0 -> db = 1 * (1 + 0) = 1
  {
    uint8_t blk[110] = {0x00, 0x3c};
    float y[256];
    quant::dequantize(Type::IQ3_S, blk, y, 256);
    bool ok = true;
    for (int i = 0; i < 256; i++) ok = ok && y[i] == float(int(tables::iq3s_grid[0] & 0xff));
    CHECK(ok && y[0] == 1.0f);
    blk[74] = 0x01;   // signs[0] bit 0: first value negative
    blk[106] = 0x21;  // scales[0]: low nibble 1 -> db1 = 3, high nibble 2 -> db2 = 5
    quant::dequantize(Type::IQ3_S, blk, y, 256);
    CHECK(y[0] == -3.0f && y[1] == 3.0f && y[32] == 5.0f && y[64] == 1.0f);
  }
  // IQ1_M: no d field: scale f16 = 1.0 (0x3c00) spread over the top nibbles of the four scale words
  {
    uint8_t blk[56] = {};
    const uint16_t h = 0x3c00;
    uint16_t sc[4] = {uint16_t((h & 0xf) << 12), uint16_t(((h >> 4) & 0xf) << 12), uint16_t(((h >> 8) & 0xf) << 12),
                      uint16_t(((h >> 12) & 0xf) << 12)};
    sc[0] |= 1;   // 3-bit scale 1 for the first 16 values of sub-block 0 -> dl = 1 * (2*1+1) = 3
    std::memcpy(blk + 48, sc, 8);
    float y[256];
    quant::dequantize(Type::IQ1_M, blk, y, 256);
    // grid index 0 = all -1; delta = +0.125 (qh bit clear): y = 3 * (-1 + 0.125) = -2.625 ; the second half-block has 3-bit scale 0, so dl = 1
    CHECK(y[0] == 3.0f * (-1.0f + 0.125f) && y[15] == 3.0f * (-1.0f + 0.125f));
    CHECK(y[16] == 1.0f * (-1.0f + 0.125f));   // second half: 3-bit scale 0 -> dl = 2*0+1 = 1
  }
}

static void test_table_invariants() {
  using namespace rue::quant::tables;
  for (int i = 0; i < 8; i++) CHECK(kmask_iq2xs[i] == (1 << i));
  for (int i = 0; i < 128; i++) {   // low 7 bits = the code, bit 7 = parity of the code: an even number of minus signs
    CHECK((ksigns_iq2xs[i] & 127) == i);
    CHECK((ksigns_iq2xs[i] >> 7) == (__builtin_popcount(unsigned(i)) & 1));
  }
  static const int8_t k4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  CHECK(std::memcmp(kvalues_iq4nl, k4, 16) == 0);
  auto bytes_in = [](const uint64_t* g, size_t n, bool sgn, std::vector<int>& vals) {
    for (size_t i = 0; i < n; i++)
      for (int j = 0; j < 8; j++) {
        int b = int((g[i] >> (8 * j)) & 0xff);
        if (sgn && b > 127) b -= 256;
        if (std::find(vals.begin(), vals.end(), b) == vals.end()) vals.push_back(b);
      }
    std::sort(vals.begin(), vals.end());
  };
  std::vector<int> v;
  bytes_in(iq2xxs_grid, 256, false, v);
  CHECK((v == std::vector<int>{8, 25, 43}));
  v.clear(); bytes_in(iq2xs_grid, 512, false, v);
  CHECK((v == std::vector<int>{8, 25, 43}));
  v.clear(); bytes_in(iq2s_grid, 1024, false, v);
  CHECK((v == std::vector<int>{8, 25, 43}));
  v.clear(); bytes_in(iq1s_grid, 2048, true, v);
  CHECK((v == std::vector<int>{-1, 0, 1}));
  v.clear();
  for (int i = 0; i < 256; i++)
    for (int j = 0; j < 4; j++) {
      int b = int((iq3xxs_grid[i] >> (8 * j)) & 0xff);
      if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
    }
  std::sort(v.begin(), v.end());
  CHECK((v == std::vector<int>{4, 12, 20, 28, 36, 44, 52, 62}));
  v.clear();
  for (int i = 0; i < 512; i++)
    for (int j = 0; j < 4; j++) {
      int b = int((iq3s_grid[i] >> (8 * j)) & 0xff);
      if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
    }
  std::sort(v.begin(), v.end());
  CHECK((v == std::vector<int>{1, 3, 5, 7, 9, 11, 13, 15}));
  CHECK(iq2xxs_grid[0] == 0x0808080808080808ull && iq3s_grid[0] == 0x01010101u && iq1s_grid[0] == 0xffffffffffffffffull);
}

static std::string golden_dir() { return RUE_QUANT_TESTDATA_DIR; }

static void test_golden() {
  for (Type t : kTypes) {
    const std::string path = golden_dir() + "/" + gguf::type_name(t) + ".bin";
    std::ifstream f(path, std::ios::binary);
    if (!f) {
      std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
      ++g_bad;
      continue;
    }
    char magic[4];
    uint32_t hdr[4];
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(hdr), 16);
    CHECK(std::memcmp(magic, "RUEG", 4) == 0 && hdr[0] == uint32_t(t));
    CHECK(hdr[2] == hdr[1] * quant::block_elems(t) && hdr[3] == hdr[1] * quant::block_bytes(t));
    std::vector<uint8_t> src(hdr[3]);
    std::vector<float> ref(hdr[2]), got(hdr[2], 1234.f);
    f.read(reinterpret_cast<char*>(src.data()), std::streamsize(src.size()));
    f.read(reinterpret_cast<char*>(ref.data()), std::streamsize(ref.size() * 4));
    CHECK(bool(f));
    quant::dequantize(t, src.data(), got.data(), got.size());
    CHECK(same_bits(ref.data(), got.data(), got.size()));
    // block by block too (the decoders must not depend on neighbouring blocks)
    const size_t be = quant::block_elems(t), bb = quant::block_bytes(t);
    std::vector<float> one(be);
    bool ok = true;
    for (size_t b = 0; b < hdr[1]; b++) {
      quant::dequantize(t, src.data() + b * bb, one.data(), be);
      ok = ok && same_bits(one.data(), ref.data() + b * be, be);
    }
    CHECK(ok);
    // unaligned source
    std::vector<uint8_t> shifted(src.size() + 1);
    std::memcpy(shifted.data() + 1, src.data(), src.size());
    quant::dequantize(t, shifted.data() + 1, got.data(), got.size());
    CHECK(same_bits(ref.data(), got.data(), got.size()));
  }
}

static void test_rows() {
  // a 3-D "expert" tensor [512, 3, 2]: row index = expert * 3 + row
  for (Type t : {Type::Q4_K, Type::IQ3_S, Type::Q8_0, Type::BF16, Type::F32}) {
    const uint64_t K = 512, R = 3, E = 2;
    const size_t rb = K / quant::block_elems(t) * quant::block_bytes(t);
    std::vector<uint8_t> data(rb * R * E + 3);
    std::mt19937_64 rng(5);
    for (auto& b : data) b = uint8_t(rng());
    gguf::Tensor ten;
    ten.name = "synthetic";
    ten.type = t;
    ten.dims = {K, R, E};
    ten.nbytes = rb * R * E;
    ten.data = data.data() + 3;   // not 4-byte aligned on purpose
    CHECK(ten.n_rows() == R * E && ten.row_bytes() == rb && ten.row_elems() == K);
    std::vector<float> all(K * R * E);
    quant::dequantize_rows(ten, 0, R * E, all.data());
    std::vector<float> whole(K * R * E);
    quant::dequantize(t, ten.data, whole.data(), whole.size());
    CHECK(same_bits(all.data(), whole.data(), all.size()));
    // expert 1, row 2 = row 5
    std::vector<float> row(K);
    quant::dequantize_rows(ten, 1 * R + 2, 1, row.data());
    CHECK(same_bits(row.data(), whole.data() + 5 * K, K));
    std::vector<float> mid(K * 3);
    quant::dequantize_rows(ten, 2, 3, mid.data());
    CHECK(same_bits(mid.data(), whole.data() + 2 * K, K * 3));
    quant::dequantize_rows(ten, 6, 0, row.data());   // empty range at the end is fine
    CHECK_THROWS(quant::dequantize_rows(ten, 5, 2, row.data()), "outside tensor");
    CHECK_THROWS(quant::dequantize_rows(ten, 7, 0, row.data()), "outside tensor");
    CHECK_THROWS(quant::dequantize_rows(ten, ~0ull, 2, row.data()), "outside tensor");
    CHECK_THROWS(quant::dequantize_rows(ten, 1, ~0ull, row.data()), "outside tensor");
  }
  gguf::Tensor bad;
  bad.name = "q2";
  bad.type = Type::Q2_K;
  bad.dims = {256};
  uint8_t z[84] = {};
  bad.data = z;
  float out[256];
  CHECK_THROWS(quant::dequantize_rows(bad, 0, 1, out), "unsupported type Q2_K");
  CHECK_THROWS(quant::dequantize(Type::Q2_K, z, out, 256), "not supported");
  CHECK_THROWS(quant::dequantize(Type::Q4_K, z, out, 100), "whole number");
  CHECK_THROWS(quant::dequantize(Type::Q8_0, z, out, 33), "whole number");
  quant::dequantize(Type::Q4_K, z, out, 0);   // zero elements: nothing to do
}

int main() {
  test_geometry();
  test_conversions();
  test_hand_blocks();
  test_table_invariants();
  test_golden();
  test_rows();
  std::printf("quant_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
