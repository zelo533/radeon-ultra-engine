// See ggml_math.hpp. Everything here is float32 arithmetic in ggml's order; built with -ffp-contract=off so that
// the only fused operations are the explicit fmaf() calls that ggml's vector code also has.
#include "ref/ggml_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "quant/quant.hpp"
#include "quant/tables.hpp"

namespace rue::ref::gm {

namespace tb = rue::quant::tables;
using gguf::Type;

// ---------------------------------------------------------------------------------------------------------------
// conversions
// ---------------------------------------------------------------------------------------------------------------
uint16_t f32_to_f16(float x) {
  _Float16 h = static_cast<_Float16>(x);
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
float f16_to_f32(uint16_t h) { return quant::f16_to_f32(h); }
uint16_t f32_to_bf16(float s) {
  uint32_t i;
  std::memcpy(&i, &s, 4);
  if ((i & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((i >> 16) | 64);
  return static_cast<uint16_t>((i + (0x7fffu + ((i >> 16) & 1u))) >> 16);
}
float bf16_to_f32(uint16_t h) { return quant::bf16_to_f32(h); }

// ---------------------------------------------------------------------------------------------------------------
// activation quantisers
// ---------------------------------------------------------------------------------------------------------------
static inline int nearest_int(float fval) {   // ggml-quants.c: magic-number round to nearest even
  float val = fval + 12582912.f;
  int i;
  std::memcpy(&i, &val, sizeof(int));
  return (i & 0x007fffff) - 0x00400000;
}

void quantize_q8_0(const float* x, BlockQ8_0* y, size_t n) {
  const size_t nb = n / 32;
  for (size_t i = 0; i < nb; ++i) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[i * 32 + j]));
    const float d = amax / 127.f;
    y[i].d = f32_to_f16(d);
    const float id = (amax != 0.0f) ? 127.f / amax : 0.0f;
    for (int j = 0; j < 32; ++j) {
      const float v = x[i * 32 + j] * id;
      // _mm256_round_ps(NEAREST) = round half to even; then cvtps_epi32 and a saturating pack to int8
      int q = static_cast<int>(std::nearbyintf(v));
      q = std::max(-128, std::min(127, q));
      y[i].qs[j] = static_cast<int8_t>(q);
    }
  }
}

void quantize_q8_K(const float* x, BlockQ8_K* y, size_t n) {
  const size_t nb = n / 256;
  for (size_t i = 0; i < nb; ++i) {
    float max = 0;
    float amax = 0;
    for (int j = 0; j < 256; ++j) {
      float ax = std::fabs(x[j]);
      if (ax > amax) {
        amax = ax;
        max = x[j];
      }
    }
    if (!amax) {
      y[i].d = 0;
      std::memset(y[i].qs, 0, 256);
      std::memset(y[i].bsums, 0, sizeof(y[i].bsums));
      x += 256;
      continue;
    }
    const float iscale = -127.f / max;
    for (int j = 0; j < 256; ++j) {
      int v = nearest_int(iscale * x[j]);
      y[i].qs[j] = static_cast<int8_t>(std::min(127, v));
    }
    for (int j = 0; j < 16; ++j) {
      int sum = 0;
      for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
      y[i].bsums[j] = static_cast<int16_t>(sum);
    }
    y[i].d = 1 / iscale;
    x += 256;
  }
}

void quantize_bf16(const float* x, uint16_t* y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] = f32_to_bf16(x[i]);
}

void dequantize_q8_0(const BlockQ8_0* x, float* y, size_t n) {
  for (size_t i = 0; i < n / 32; ++i) {
    const float d = f16_to_f32(x[i].d);
    for (int j = 0; j < 32; ++j) y[i * 32 + j] = d * x[i].qs[j];
  }
}
void dequantize_q8_K(const BlockQ8_K* x, float* y, size_t n) {
  for (size_t i = 0; i < n / 256; ++i)
    for (int j = 0; j < 256; ++j) y[i * 256 + j] = x[i].d * x[i].qs[j];
}

ActFmt act_format(Type t) {
  switch (t) {
    case Type::F32: return ActFmt::F32;
    case Type::BF16: return ActFmt::BF16;
    case Type::Q8_0: return ActFmt::Q8_0;
    case Type::Q4_K: case Type::Q5_K: case Type::Q6_K: case Type::IQ4_XS: case Type::IQ3_S: case Type::IQ3_XXS:
    case Type::IQ2_S: case Type::IQ2_XS: case Type::IQ2_XXS: case Type::IQ1_M:
      return ActFmt::Q8_K;
    default: fail("ref: no activation format for tensor type %s", gguf::type_name(t));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// integer dot products (the *_generic functions of ggml-cpu/quants.c)
// ---------------------------------------------------------------------------------------------------------------
#pragma pack(push, 1)
struct BQ4K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BQ5K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BQ6K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct BIQ4XS { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct BIQ3S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct BIQ3XXS { uint16_t d; uint8_t qs[96]; };
struct BIQ2S { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct BIQ2XS { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct BIQ2XXS { uint16_t d; uint16_t qs[32]; };
struct BIQ1M { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; };
#pragma pack(pop)

static float dot_q8_0(const uint8_t* vx, const BlockQ8_0* y, size_t n) {
  const size_t nb = n / 32;
  const BlockQ8_0* x = reinterpret_cast<const BlockQ8_0*>(vx);
  float sumf = 0;
  for (size_t ib = 0; ib < nb; ++ib) {
    int sumi = 0;
    for (int j = 0; j < 32; j++) sumi += x[ib].qs[j] * y[ib].qs[j];
    sumf += sumi * (f16_to_f32(x[ib].d) * f16_to_f32(y[ib].d));
  }
  return sumf;
}

static void unpack_scales_k(const uint8_t* sc12, uint32_t utmp[4]) {
  static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
  std::memcpy(utmp, sc12, 12);
  utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
  const uint32_t uaux = utmp[1] & kmask1;
  utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
  utmp[2] = uaux;
  utmp[0] &= kmask1;
}

static float dot_q4_K(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BQ4K* x = reinterpret_cast<const BQ4K*>(vx);
  const size_t nb = n / 256;
  uint32_t utmp[4];
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
  const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);
  int8_t aux8[256];
  int16_t aux16[8];
  float sums[8];
  int32_t aux32[8];
  std::memset(sums, 0, sizeof(sums));
  float sumf = 0;
  for (size_t i = 0; i < nb; ++i) {
    const uint8_t* q4 = x[i].qs;
    const int8_t* q8 = y[i].qs;
    std::memset(aux32, 0, sizeof(aux32));
    int8_t* a = aux8;
    for (int j = 0; j < 4; ++j) {
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] & 0xF);
      a += 32;
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] >> 4);
      a += 32;
      q4 += 32;
    }
    unpack_scales_k(x[i].scales, utmp);
    int sumi = 0;
    for (int j = 0; j < 16; ++j) sumi += y[i].bsums[j] * mins[j / 2];
    a = aux8;
    int is = 0;
    for (int j = 0; j < 8; ++j) {
      int32_t scale = scales[is++];
      for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
        for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
        q8 += 8;
        a += 8;
      }
    }
    const float d = f16_to_f32(x[i].d) * y[i].d;
    for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    const float dmin = f16_to_f32(x[i].dmin) * y[i].d;
    sumf -= dmin * sumi;
  }
  for (int l = 0; l < 8; ++l) sumf += sums[l];
  return sumf;
}

static float dot_q5_K(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BQ5K* x = reinterpret_cast<const BQ5K*>(vx);
  const size_t nb = n / 256;
  uint32_t utmp[4];
  const uint8_t* scales = reinterpret_cast<const uint8_t*>(&utmp[0]);
  const uint8_t* mins = reinterpret_cast<const uint8_t*>(&utmp[2]);
  int8_t aux8[256];
  int16_t aux16[8];
  float sums[8];
  int32_t aux32[8];
  std::memset(sums, 0, sizeof(sums));
  float sumf = 0;
  for (size_t i = 0; i < nb; ++i) {
    const uint8_t* q4 = x[i].qs;
    const uint8_t* hm = x[i].qh;
    const int8_t* q8 = y[i].qs;
    std::memset(aux32, 0, sizeof(aux32));
    int8_t* a = aux8;
    uint8_t m = 1;
    for (int j = 0; j < 4; ++j) {
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] & 0xF);
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(a[l] + ((hm[l] & m) ? 16 : 0));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(q4[l] >> 4);
      for (int l = 0; l < 32; ++l) a[l] = static_cast<int8_t>(a[l] + ((hm[l] & m) ? 16 : 0));
      a += 32;
      m = static_cast<uint8_t>(m << 1);
      q4 += 32;
    }
    unpack_scales_k(x[i].scales, utmp);
    int sumi = 0;
    for (int j = 0; j < 16; ++j) sumi += y[i].bsums[j] * mins[j / 2];
    a = aux8;
    int is = 0;
    for (int j = 0; j < 8; ++j) {
      int32_t scale = scales[is++];
      for (int r = 0; r < 4; ++r) {
        for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
        for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
        q8 += 8;
        a += 8;
      }
    }
    const float d = f16_to_f32(x[i].d) * y[i].d;
    for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    const float dmin = f16_to_f32(x[i].dmin) * y[i].d;
    sumf -= dmin * sumi;
  }
  for (int l = 0; l < 8; ++l) sumf += sums[l];
  return sumf;
}

static float dot_q6_K(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BQ6K* x = reinterpret_cast<const BQ6K*>(vx);
  const size_t nb = n / 256;
  int8_t aux8[256];
  int16_t aux16[8];
  float sums[8];
  int32_t aux32[8];
  std::memset(sums, 0, sizeof(sums));
  float sumf = 0;
  for (size_t i = 0; i < nb; ++i) {
    const uint8_t* q4 = x[i].ql;
    const uint8_t* qh = x[i].qh;
    const int8_t* q8 = y[i].qs;
    std::memset(aux32, 0, sizeof(aux32));
    int8_t* a = aux8;
    for (int j = 0; j < 256; j += 128) {
      for (int l = 0; l < 32; ++l) {
        a[l + 0] = static_cast<int8_t>(static_cast<int8_t>((q4[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
        a[l + 32] = static_cast<int8_t>(static_cast<int8_t>((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
        a[l + 64] = static_cast<int8_t>(static_cast<int8_t>((q4[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
        a[l + 96] = static_cast<int8_t>(static_cast<int8_t>((q4[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
      }
      a += 128;
      q4 += 64;
      qh += 32;
    }
    a = aux8;
    int is = 0;
    for (int j = 0; j < 16; ++j) {
      int scale = x[i].scales[is++];
      for (int r = 0; r < 2; ++r) {
        for (int l = 0; l < 8; ++l) aux16[l] = static_cast<int16_t>(q8[l] * a[l]);
        for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
        q8 += 8;
        a += 8;
      }
    }
    const float d = f16_to_f32(x[i].d) * y[i].d;
    for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
  }
  for (int l = 0; l < 8; ++l) sumf += sums[l];
  return sumf;
}

static float dot_iq2_xxs(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ2XXS* x = reinterpret_cast<const BIQ2XXS*>(vx);
  const size_t nb = n / 256;
  uint32_t aux32[2];
  const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
  float sumf = 0.f;
  for (size_t i = 0; i < nb; ++i) {
    const float d = f16_to_f32(x[i].d) * y[i].d;
    const uint16_t* q2 = x[i].qs;
    const int8_t* q8 = y[i].qs;
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      std::memcpy(aux32, q2, 2 * sizeof(uint32_t));
      q2 += 4;
      const uint32_t ls = 2 * (aux32[1] >> 28) + 1;
      int32_t sumi = 0;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(tb::iq2xxs_grid + aux8[l]);
        const uint8_t signs = tb::ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) sumi += grid[j] * q8[j] * ((signs & tb::kmask_iq2xs[j]) ? -1 : 1);
        q8 += 8;
      }
      bsum += sumi * static_cast<int32_t>(ls);
    }
    sumf += d * bsum;
  }
  return 0.125f * sumf;
}

static float dot_iq2_xs(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ2XS* x = reinterpret_cast<const BIQ2XS*>(vx);
  const size_t nb = n / 256;
  float sumf = 0.f;
  for (size_t i = 0; i < nb; ++i) {
    const float d = f16_to_f32(x[i].d) * y[i].d;
    const uint16_t* q2 = x[i].qs;
    const uint8_t* sc = x[i].scales;
    const int8_t* q8 = y[i].qs;
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint16_t ls1 = static_cast<uint16_t>(2 * (sc[ib32] & 0xf) + 1);
      const uint16_t ls2 = static_cast<uint16_t>(2 * (sc[ib32] >> 4) + 1);
      int32_t sumi = 0;
      for (int l = 0; l < 2; ++l) {
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(tb::iq2xs_grid + (q2[l] & 511));
        const uint8_t signs = tb::ksigns_iq2xs[q2[l] >> 9];
        for (int j = 0; j < 8; ++j) sumi += grid[j] * q8[j] * ((signs & tb::kmask_iq2xs[j]) ? -1 : 1);
        q8 += 8;
      }
      bsum += sumi * ls1;
      sumi = 0;
      for (int l = 2; l < 4; ++l) {
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(tb::iq2xs_grid + (q2[l] & 511));
        const uint8_t signs = tb::ksigns_iq2xs[q2[l] >> 9];
        for (int j = 0; j < 8; ++j) sumi += grid[j] * q8[j] * ((signs & tb::kmask_iq2xs[j]) ? -1 : 1);
        q8 += 8;
      }
      bsum += sumi * ls2;
      q2 += 4;
    }
    sumf += d * bsum;
  }
  return 0.125f * sumf;
}

static float dot_iq2_s(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ2S* x = reinterpret_cast<const BIQ2S*>(vx);
  const size_t nb = n / 256;
  float sumf = 0;
  for (size_t i = 0; i < nb; i++) {
    const float d = f16_to_f32(x[i].d) * y[i].d;
    const int8_t* q8 = y[i].qs;
    const uint8_t* qs = x[i].qs;
    const uint8_t* qh = x[i].qh;
    const uint8_t* signs = qs + 32;
    int bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      int ls1 = 1 + 2 * (x[i].scales[ib32] & 0xf);
      int ls2 = 1 + 2 * (x[i].scales[ib32] >> 4);
      int sumi1 = 0, sumi2 = 0;
      for (int l = 0; l < 2; ++l) {
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(tb::iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) sumi1 += q8[j] * grid[j] * ((signs[l] & tb::kmask_iq2xs[j]) ? -1 : 1);
        q8 += 8;
      }
      for (int l = 2; l < 4; ++l) {
        const uint8_t* grid = reinterpret_cast<const uint8_t*>(tb::iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
        for (int j = 0; j < 8; ++j) sumi2 += q8[j] * grid[j] * ((signs[l] & tb::kmask_iq2xs[j]) ? -1 : 1);
        q8 += 8;
      }
      bsum += ls1 * sumi1 + ls2 * sumi2;
      qs += 4;
      signs += 4;
    }
    sumf += d * bsum;
  }
  return 0.125f * sumf;
}

static float dot_iq3_xxs(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ3XXS* x = reinterpret_cast<const BIQ3XXS*>(vx);
  const size_t nb = n / 256;
  uint32_t aux32;
  float sumf = 0.f;
  for (size_t i = 0; i < nb; ++i) {
    const float d = f16_to_f32(x[i].d) * y[i].d;
    const uint8_t* q3 = x[i].qs;
    const uint8_t* gas = x[i].qs + 64;
    const int8_t* q8 = y[i].qs;
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      std::memcpy(&aux32, gas, sizeof(uint32_t));
      gas += sizeof(uint32_t);
      const uint32_t ls = 2 * (aux32 >> 28) + 1;
      int32_t sumi = 0;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(tb::iq3xxs_grid + q3[2 * l + 0]);
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(tb::iq3xxs_grid + q3[2 * l + 1]);
        const uint8_t signs = tb::ksigns_iq2xs[(aux32 >> 7 * l) & 127];
        for (int j = 0; j < 4; ++j) {
          sumi += grid1[j] * q8[j + 0] * ((signs & tb::kmask_iq2xs[j + 0]) ? -1 : 1);
          sumi += grid2[j] * q8[j + 4] * ((signs & tb::kmask_iq2xs[j + 4]) ? -1 : 1);
        }
        q8 += 8;
      }
      q3 += 8;
      bsum += sumi * static_cast<int32_t>(ls);
    }
    sumf += d * bsum;
  }
  return 0.25f * sumf;
}

static float dot_iq3_s(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ3S* x = reinterpret_cast<const BIQ3S*>(vx);
  const size_t nb = n / 256;
  float sumf = 0.f;
  for (size_t i = 0; i < nb; ++i) {
    const float d = f16_to_f32(x[i].d) * y[i].d;
    const uint8_t* qs = x[i].qs;
    const uint8_t* qh = x[i].qh;
    const uint8_t* signs = x[i].signs;
    const int8_t* q8 = y[i].qs;
    int32_t bsum = 0;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
      const uint32_t ls1 = 2 * (x[i].scales[ib32 / 2] & 0xf) + 1;
      const uint32_t ls2 = 2 * (x[i].scales[ib32 / 2] >> 4) + 1;
      int32_t sumi = 0;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(tb::iq3s_grid + (qs[2 * l + 0] | ((qh[ib32 + 0] << (8 - 2 * l)) & 256)));
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(tb::iq3s_grid + (qs[2 * l + 1] | ((qh[ib32 + 0] << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
          sumi += grid1[j] * q8[j + 0] * ((signs[l] & tb::kmask_iq2xs[j + 0]) ? -1 : 1);
          sumi += grid2[j] * q8[j + 4] * ((signs[l] & tb::kmask_iq2xs[j + 4]) ? -1 : 1);
        }
        q8 += 8;
      }
      qs += 8;
      signs += 4;
      bsum += sumi * static_cast<int32_t>(ls1);
      sumi = 0;
      for (int l = 0; l < 4; ++l) {
        const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(tb::iq3s_grid + (qs[2 * l + 0] | ((qh[ib32 + 1] << (8 - 2 * l)) & 256)));
        const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(tb::iq3s_grid + (qs[2 * l + 1] | ((qh[ib32 + 1] << (7 - 2 * l)) & 256)));
        for (int j = 0; j < 4; ++j) {
          sumi += grid1[j] * q8[j + 0] * ((signs[l] & tb::kmask_iq2xs[j + 0]) ? -1 : 1);
          sumi += grid2[j] * q8[j + 4] * ((signs[l] & tb::kmask_iq2xs[j + 4]) ? -1 : 1);
        }
        q8 += 8;
      }
      qs += 8;
      signs += 4;
      bsum += sumi * static_cast<int32_t>(ls2);
    }
    sumf += d * bsum;
  }
  return sumf;
}

static float dot_iq1_m(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ1M* x = reinterpret_cast<const BIQ1M*>(vx);
  const size_t nb = n / 256;
  int sum1[2], sum2[2], delta[4];
  float sumf = 0;
  for (size_t i = 0; i < nb; i++) {
    const int8_t* q8 = y[i].qs;
    const uint8_t* qs = x[i].qs;
    const uint8_t* qh = x[i].qh;
    uint16_t sc[4];
    std::memcpy(sc, x[i].scales, 8);
    const uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    int sumi1 = 0, sumi2 = 0;
    for (int ib = 0; ib < 8; ++ib) {
      delta[0] = qh[0] & 0x08 ? -1 : 1;
      delta[1] = qh[0] & 0x80 ? -1 : 1;
      delta[2] = qh[1] & 0x08 ? -1 : 1;
      delta[3] = qh[1] & 0x80 ? -1 : 1;
      sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
      for (int l = 0; l < 4; ++l) {
        const int8_t* grid = reinterpret_cast<const int8_t*>(tb::iq1s_grid + (qs[l] | (((uint16_t)qh[l / 2] << (8 - 4 * (l % 2))) & 0x700)));
        int lsum1 = 0, lsum2 = 0;
        for (int j = 0; j < 8; ++j) {
          lsum1 += q8[j] * grid[j];
          lsum2 += q8[j];
        }
        q8 += 8;
        sum1[l / 2] += lsum1;
        sum2[l / 2] += lsum2 * delta[l];
      }
      const int ls1 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1;
      const int ls2 = 2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1;
      sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
      sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
      qs += 4;
      qh += 2;
    }
    sumf += f16_to_f32(scale_u16) * y[i].d * (static_cast<float>(sumi1) + tb::kIq1Delta * static_cast<float>(sumi2));
  }
  return sumf;
}

static float dot_iq4_xs(const uint8_t* vx, const BlockQ8_K* y, size_t n) {
  const BIQ4XS* x = reinterpret_cast<const BIQ4XS*>(vx);
  const size_t nb = n / 256;
  float sumf = 0;
  for (size_t ibl = 0; ibl < nb; ++ibl) {
    const float d4d8 = f16_to_f32(x[ibl].d) * y[ibl].d;
    uint16_t h = x[ibl].scales_h;
    const uint8_t* qs = x[ibl].qs;
    const int8_t* q8 = y[ibl].qs;
    for (int ib = 0; ib < 8; ib += 2) {
      const uint8_t ls1 = static_cast<uint8_t>((x[ibl].scales_l[ib / 2] & 0xf) | ((h << 4) & 0x30));
      const uint8_t ls2 = static_cast<uint8_t>((x[ibl].scales_l[ib / 2] >> 4) | ((h << 2) & 0x30));
      h = static_cast<uint16_t>(h >> 4);
      const float d1 = d4d8 * static_cast<float>(ls1 - 32);
      const float d2 = d4d8 * static_cast<float>(ls2 - 32);
      int sumi1 = 0, sumi2 = 0;
      for (int j = 0; j < 16; ++j) {
        sumi1 += q8[j + 0] * tb::kvalues_iq4nl[qs[j] & 0xf];
        sumi2 += q8[j + 16] * tb::kvalues_iq4nl[qs[j] >> 4];
      }
      sumf += d1 * static_cast<float>(sumi1 + sumi2);
      qs += 16;
      q8 += 32;
      sumi1 = sumi2 = 0;
      for (int j = 0; j < 16; ++j) {
        sumi1 += q8[j + 0] * tb::kvalues_iq4nl[qs[j] & 0xf];
        sumi2 += q8[j + 16] * tb::kvalues_iq4nl[qs[j] >> 4];
      }
      sumf += d2 * static_cast<float>(sumi1 + sumi2);
      qs += 16;
      q8 += 32;
    }
  }
  return sumf;
}

// F32 x F32 and BF16 x BF16: ggml_vec_dot_f32 / ggml_vec_dot_bf16 lane structure of the AVX512 builds
static inline float reduce16(const float* v) {   // _mm512_reduce_add_ps
  float r8[8], r4[4];
  for (int l = 0; l < 8; ++l) r8[l] = v[l] + v[l + 8];
  for (int l = 0; l < 4; ++l) r4[l] = r8[l] + r8[l + 4];
  const float a = r4[0] + r4[2], b = r4[1] + r4[3];
  return a + b;
}

float dot_f32(const float* x, const float* y, size_t n) {
  float acc[4][16];
  std::memset(acc, 0, sizeof(acc));
  size_t i = 0;
  const size_t np = n & ~static_cast<size_t>(63);
  for (; i < np; i += 64)
    for (int j = 0; j < 4; ++j)
      for (int l = 0; l < 16; ++l) acc[j][l] = std::fmaf(x[i + j * 16 + l], y[i + j * 16 + l], acc[j][l]);
  for (int l = 0; l < 16; ++l) {   // GGML_F32_VEC_REDUCE
    acc[0][l] = acc[0][l] + acc[2][l];
    acc[1][l] = acc[1][l] + acc[3][l];
    acc[0][l] = acc[0][l] + acc[1][l];
  }
  double sumf = static_cast<double>(reduce16(acc[0]));
  for (; i < n; ++i) sumf += static_cast<double>(x[i] * y[i]);
  return static_cast<float>(sumf);
}

float dot_f16_f32(const float* x, const float* y, size_t n) {
  float acc[4][16];
  std::memset(acc, 0, sizeof(acc));
  size_t i = 0;
  for (; i + 64 <= n; i += 64)
    for (int j = 0; j < 4; ++j)
      for (int l = 0; l < 16; ++l) acc[j][l] = std::fmaf(x[i + j * 16 + l], y[i + j * 16 + l], acc[j][l]);
  for (; i + 16 <= n; i += 16)
    for (int l = 0; l < 16; ++l) acc[0][l] = std::fmaf(x[i + l], y[i + l], acc[0][l]);
  float t[16];
  for (int l = 0; l < 16; ++l) t[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
  double sumf = static_cast<double>(reduce16(t));
  for (; i < n; ++i) sumf += static_cast<double>(x[i] * y[i]);
  return static_cast<float>(sumf);
}

static float dot_bf16(const uint8_t* wb, const uint16_t* y, size_t n) {
  const uint16_t* x = reinterpret_cast<const uint16_t*>(wb);
  float c[2][16];
  std::memset(c, 0, sizeof(c));
  size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    for (int a = 0; a < 2; ++a)
      for (int l = 0; l < 16; ++l) {
        const size_t k = i + a * 32 + 2 * l;
        // vdpbf16ps: acc += a[2l+1]*b[2l+1], then acc += a[2l]*b[2l] (exact products, fused adds)
        c[a][l] = std::fmaf(bf16_to_f32(x[k + 1]), bf16_to_f32(y[k + 1]), c[a][l]);
        c[a][l] = std::fmaf(bf16_to_f32(x[k]), bf16_to_f32(y[k]), c[a][l]);
      }
  }
  double sumf = 0;
  sumf += static_cast<double>(reduce16(c[0]));
  sumf += static_cast<double>(reduce16(c[1]));
  for (; i < n; ++i) sumf += static_cast<double>(bf16_to_f32(x[i]) * bf16_to_f32(y[i]));
  return static_cast<float>(sumf);
}

float dot_f32_clean(const float* w, const float* x, size_t n) {
  double total = 0;
  size_t i = 0;
  for (; i + 256 <= n; i += 256) {
    float acc[16] = {0};
    for (int k = 0; k < 256; k += 16)
      for (int l = 0; l < 16; ++l) acc[l] = std::fmaf(w[i + k + l], x[i + k + l], acc[l]);
    total += static_cast<double>(reduce16(acc));
  }
  float s = 0;
  for (; i < n; ++i) s = std::fmaf(w[i], x[i], s);
  return static_cast<float>(total + static_cast<double>(s));
}

float vec_dot(Type t, const uint8_t* w, const ActBufs& a, size_t n) {
  switch (t) {
    case Type::F32: return dot_f32(reinterpret_cast<const float*>(w), a.x, n);
    case Type::BF16: return dot_bf16(w, a.bf16, n);
    case Type::Q8_0: return dot_q8_0(w, a.q8_0, n);
    case Type::Q4_K: return dot_q4_K(w, a.q8_k, n);
    case Type::Q5_K: return dot_q5_K(w, a.q8_k, n);
    case Type::Q6_K: return dot_q6_K(w, a.q8_k, n);
    case Type::IQ4_XS: return dot_iq4_xs(w, a.q8_k, n);
    case Type::IQ3_S: return dot_iq3_s(w, a.q8_k, n);
    case Type::IQ3_XXS: return dot_iq3_xxs(w, a.q8_k, n);
    case Type::IQ2_S: return dot_iq2_s(w, a.q8_k, n);
    case Type::IQ2_XS: return dot_iq2_xs(w, a.q8_k, n);
    case Type::IQ2_XXS: return dot_iq2_xxs(w, a.q8_k, n);
    case Type::IQ1_M: return dot_iq1_m(w, a.q8_k, n);
    default: fail("ref: vec_dot: unsupported weight type %s", gguf::type_name(t));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// transcendentals and small kernels
// ---------------------------------------------------------------------------------------------------------------
// v_expf: one lane of ggml's AVX-512 ggml_v_expf (llama.cpp b344b48, MIT, Copyright (c) 2023-2026 The ggml authors), whose polynomial is adapted from
// Arm Optimized Routines (Copyright (c) 1999-2022, Arm Limited, MIT); see NOTICE.md.
float v_expf(float x) {   // ggml_v_expf, one lane of the AVX512 version
  const float r = 0x1.8p23f;
  const float z = std::fmaf(x, 0x1.715476p+0f, r);
  const float n = z - r;
  const float b = std::fmaf(-n, 0x1.7f7d1cp-20f, std::fmaf(-n, 0x1.62e4p-1f, x));
  const bool d = std::fabs(n) > 192.f;
  const float u = b * b;
  const float j = std::fmaf(
      std::fmaf(std::fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, std::fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u,
      std::fmaf(0x1.ffffecp-1f, b, 1.0f));
  if (d) return n <= 0.f ? 0.f : INFINITY;
  return std::ldexp(j, static_cast<int>(n));
}
float silu_v(float x) {
  const float neg_x = 0.0f - x;
  return x / (1.0f + v_expf(neg_x));
}
float sigmoid_s(float x) { return 1.f / (1.f + std::exp(-x)); }
float softplus_s(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

void silu_vec(const float* x, float* y, size_t n) {
  size_t i = 0;
  for (; i + 15 < n; i += 16)
    for (int l = 0; l < 16; ++l) y[i + l] = silu_v(x[i + l]);
  for (; i < n; ++i) y[i] = x[i] / (1.0f + std::exp(-x[i]));
}
void swiglu_vec(const float* g, const float* u, float* y, size_t n) {
  size_t i = 0;
  for (; i + 15 < n; i += 16)
    for (int l = 0; l < 16; ++l) y[i + l] = silu_v(g[i + l]) * u[i + l];
  for (; i < n; ++i) y[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
}

void softmax_row(const float* x, float* y, size_t n) {
  float max = -INFINITY;
  for (size_t i = 0; i < n; ++i) max = std::max(max, x[i]);
  double sum = 0;
  size_t i = 0;
  for (; i + 15 < n; i += 16) {
    float v[16];
    for (int l = 0; l < 16; ++l) {
      v[l] = v_expf(x[i + l] - max);
      y[i + l] = v[l];
    }
    sum += static_cast<double>(reduce16(v));
  }
  for (; i < n; ++i) {
    const float val = std::exp(x[i] - max);
    sum += static_cast<double>(val);
    y[i] = val;
  }
  const float inv = static_cast<float>(1.0 / sum);
  for (size_t k = 0; k < n; ++k) y[k] = y[k] * inv;
}

void rms_norm(const float* x, float* y, size_t n, float eps, const float* gamma) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += static_cast<double>(x[i] * x[i]);
  const float mean = static_cast<float>(sum / static_cast<double>(n));
  const float scale = 1.0f / std::sqrt(mean + eps);
  if (gamma)
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale * gamma[i];
  else
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * scale;
}

}  // namespace rue::ref::gm
