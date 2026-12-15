// mv_host.hpp: host-side helpers shared by the dense mat-vec registrations (defs/mv_k.cpp, defs/mv_f.cpp).
// CPU emulation of the exact float arithmetic of glsl/include/dec_k.glsl and dec_f.glsl, data generators, push-constant mirrors.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "quant/ltl.hpp"
#include "quant/ltl_k.hpp"
#include "quant/quant.hpp"

namespace rue::kernels::mvh {

// ---- table / push constants ------------------------------------------------------------------------------------------
struct MatDesc {
  uint64_t w, y;
  uint32_t row_begin, rows;
};
struct PcK {   // mirrors `PC` of mv_k.comp
  uint64_t xq, xd, xs;
  uint32_t nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs;
  MatDesc m[8];
};
struct PcF {   // mirrors `PC` of mv_f.comp
  uint64_t x;
  uint32_t nunits, row_bytes, pos, ring_len, ystride, x_cs, pad;
  MatDesc m[8];
};
static_assert(sizeof(PcK) == 248 && sizeof(PcF) == 232, "push constant mirrors");

inline uint32_t round_up(uint32_t a, uint32_t b) { return (a + b - 1) / b * b; }

// f16 helpers
inline uint16_t f16_bits(float f) { return f32_to_f16(f); }
inline float f16_val(uint16_t h) { return quant::f16_to_f32(h); }
inline uint16_t rd16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// a "sane" half scale 2^-6 .. 2^1 (always normal)
inline uint16_t sane_half(Rng& r, bool allow_neg) {
  uint32_t sign = allow_neg ? (r.u32() & 1u) : 0u, e = 9u + r.below(7), m = r.u32() & 0x3FFu;   // exponent 9..15 -> 2^-6 .. 2^0
  return static_cast<uint16_t>((sign << 15) | (e << 10) | m);
}

// ---- activations -------------------------------------------------------------------------------------------------------
// kinds: "random" (normal with outliers, through act32_quantize), "adversarial" (extreme q, huge and tiny scales), "exact" (small ints, d = 1)
inline Act32 make_act(const std::string& kind, uint32_t K, Rng& rng) {
  Act32 a;
  if (kind == "random" || kind == "real") {
    std::vector<float> v(K);
    for (uint32_t i = 0; i < K; ++i) {
      double x = rng.normal();
      if ((rng.u32() & 63u) == 0) x *= 20.0;
      v[i] = static_cast<float>(x * 0.7);
    }
    return act32_quantize(v.data(), K);
  }
  a.q.resize(K);
  a.d.resize(K / 32);
  a.s.assign(K / 16, 0);
  for (uint32_t b = 0; b < K / 32; ++b) {
    if (kind == "exact") {
      a.d[b] = 1.0f;
      for (int i = 0; i < 32; ++i) a.q[32 * b + i] = static_cast<int8_t>(static_cast<int>(rng.below(5)) - 2);
    } else {   // adversarial
      static const float scales[] = {64.0f, 1e-20f, 0.0f, 3.0f, -2.5f, 1.17549435e-38f, 0.001f};
      a.d[b] = scales[(b + rng.below(7)) % 7];
      const uint32_t mode = rng.below(4);
      for (int i = 0; i < 32; ++i) {
        int q = mode == 0 ? 127 : mode == 1 ? -127 : mode == 2 ? (i % 2 ? -127 : 127) : static_cast<int>(rng.below(255)) - 127;
        a.q[32 * b + i] = static_cast<int8_t>(q);
      }
    }
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += a.q[32 * b + i];
    a.s[2 * b] = s0;
    a.s[2 * b + 1] = s1;
  }
  return a;
}

// ---- weights (GGUF layout) ---------------------------------------------------------------------------------------------
enum Ty : int { kQ8 = 0, kQ4K = 1, kQ5K = 2, kQ6K = 3 };

inline gguf::Type gguf_type(int ty) {
  return ty == kQ8 ? gguf::Type::Q8_0 : ty == kQ4K ? gguf::Type::Q4_K : ty == kQ5K ? gguf::Type::Q5_K : gguf::Type::Q6_K;
}
inline uint32_t block_bytes(int ty) { return ty == kQ8 ? 34 : ty == kQ4K ? 144 : ty == kQ5K ? 176 : 210; }
inline uint32_t block_elems(int ty) { return ty == kQ8 ? 32 : 256; }
inline uint32_t unit_weights(int ty) { return ty == kQ6K ? 128 : 64; }
inline uint32_t row_bytes_of(int ty, uint32_t K) { return K / block_elems(ty) * block_bytes(ty); }

// Random blocks. "random": valid typical data; "adversarial": extreme quants and scales; "exact": d = dmin = 1, small scales
// (the float result is then an exact integer, independent of any summation order).
inline std::vector<uint8_t> gen_blocks(int ty, const std::string& kind, uint64_t rows, uint32_t K, Rng& rng) {
  const size_t rb = row_bytes_of(ty, K);
  std::vector<uint8_t> w(static_cast<size_t>(rows) * rb);
  const bool adv = kind == "adversarial", ex = kind == "exact";
  const uint32_t nb = K / block_elems(ty);
  for (uint64_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < nb; ++b) {
      uint8_t* blk = w.data() + r * rb + static_cast<size_t>(b) * block_bytes(ty);
      const uint32_t bb = block_bytes(ty);
      static const uint16_t kAdvD[6] = {0x4400, 0x0001, 0x0000, 0xC400, 0x0400, 0x3C00};
      static const uint16_t kAdvM[6] = {0x4000, 0x0000, 0x0001, 0x4400, 0xBC00, 0x3C00};
      uint16_t d = ex ? 0x3C00 : adv ? kAdvD[(r + b) % 6] : sane_half(rng, ty == kQ8 || ty == kQ6K);
      uint16_t dmin = ex ? 0x3C00 : adv ? kAdvM[(r + 2 * b) % 6] : sane_half(rng, false);
      for (uint32_t i = 0; i < bb; ++i) blk[i] = static_cast<uint8_t>(rng.u32() >> 24);
      if (adv) {
        const uint32_t mode = static_cast<uint32_t>((r + b) % 4);
        for (uint32_t i = 0; i < bb; ++i) blk[i] = mode == 0 ? 0xFF : mode == 1 ? 0x00 : mode == 2 ? (i % 2 ? 0x0F : 0xF0) : blk[i];
      }
      if (ty == kQ8) {
        std::memcpy(blk, &d, 2);
        if (ex)
          for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(static_cast<int>(rng.below(5)) - 2);
        if (adv)
          for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(((r + b) % 3 == 0) ? 0x80 : ((r + b) % 3 == 1) ? 0x7F : rng.u32() >> 24);
      } else if (ty == kQ4K || ty == kQ5K) {
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        if (ex)
          for (int i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>(rng.below(8));
        if (adv)
          for (int i = 0; i < 12; ++i) blk[4 + i] = (r + b + i) % 3 == 0 ? 0xFF : (r + b + i) % 3 == 1 ? 0x00 : static_cast<uint8_t>(rng.u32() >> 24);
      } else {   // Q6_K: d at the end, int8 scales at 192
        std::memcpy(blk + 208, &d, 2);
        if (ex)
          for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(static_cast<int>(rng.below(7)) - 3);
        if (adv)
          for (int i = 0; i < 16; ++i) blk[192 + i] = (r + b + i) % 3 == 0 ? 0x80 : (r + b + i) % 3 == 1 ? 0x7F : static_cast<uint8_t>(rng.u32() >> 24);
      }
    }
  return w;
}

// GGUF bytes -> bytes the GPU reads for LTL-K (layout 1); layout 0 is the identity
inline std::vector<uint8_t> to_gpu_layout(int ty, int layout, const std::vector<uint8_t>& gguf_bytes) {
  if (layout == 0) return gguf_bytes;
  const quant::LtlCodec* c = quant::ltl_k_codec_any(gguf_type(ty));
  if (!c) fail("no LTL codec for type %d", ty);
  std::vector<uint8_t> out(gguf_bytes.size());
  c->repack(gguf_bytes.data(), out.data(), gguf_bytes.size() / c->tile_bytes);
  return out;
}

// ---- exact emulation of dk_dot_* (one row, one column) -------------------------------------------------------------------------
inline void scmin(const uint8_t* s, int j, int& sc, int& m) {   // get_scale_min_k4
  if (j < 4) {
    sc = s[j] & 63;
    m = s[j + 4] & 63;
  } else {
    sc = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
    m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  }
}

inline float emul_unit(int ty, const uint8_t* row, uint32_t u, const Act32& a, float acc) {
  if (ty == kQ8) {
    for (int h = 0; h < 2; ++h) {
      const uint32_t b = 2 * u + h;
      const uint8_t* blk = row + static_cast<size_t>(b) * 34;
      float d = f16_val(rd16(blk));
      int32_t I = 0;
      for (int i = 0; i < 32; ++i) I += static_cast<int8_t>(blk[2 + i]) * static_cast<int32_t>(a.q[32 * b + i]);
      acc = std::fma(d * a.d[b], static_cast<float>(I), acc);
    }
    return acc;
  }
  if (ty == kQ4K || ty == kQ5K) {
    const uint32_t sb = u / 4, p = u % 4;
    const uint32_t bb = ty == kQ4K ? 144 : 176;
    const uint8_t* blk = row + static_cast<size_t>(sb) * bb;
    const float d = f16_val(rd16(blk)), dmin = f16_val(rd16(blk + 2));
    const uint8_t* qs = blk + (ty == kQ4K ? 16 : 48) + 32 * p;
    const uint8_t* qh = blk + 16;
    for (int h = 0; h < 2; ++h) {
      int sc, m;
      scmin(blk + 4, 2 * p + h, sc, m);
      int32_t I = 0;
      const uint32_t b = 2 * u + h;
      for (int l = 0; l < 32; ++l) {
        int q = h == 0 ? (qs[l] & 15) : (qs[l] >> 4);
        if (ty == kQ5K) q += ((qh[l] >> (2 * p + h)) & 1) * 16;
        I += q * static_cast<int32_t>(a.q[32 * b + l]);
      }
      const int32_t xs = a.s[2 * b] + a.s[2 * b + 1];
      float t = std::fma(d, static_cast<float>(sc * I), -(dmin * static_cast<float>(m * xs)));
      acc = std::fma(a.d[b], t, acc);
    }
    return acc;
  }
  // Q6_K: unit u = half n of super-block sb
  const uint32_t sb = u / 2, n = u % 2;
  const uint8_t* blk = row + static_cast<size_t>(sb) * 210;
  const uint8_t* ql = blk + 64 * n;
  const uint8_t* qh = blk + 128 + 32 * n;
  const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * n);
  const float d = f16_val(rd16(blk + 208));
  for (int g = 0; g < 4; ++g) {
    int32_t Iu[2] = {0, 0};
    const uint32_t b = 4 * u + g;
    for (int l = 0; l < 32; ++l) {
      const int lo = (g & 1) ? ql[l + 32] : ql[l];
      const int nib = g < 2 ? (lo & 15) : (lo >> 4);
      const int q6 = nib | (((qh[l] >> (2 * g)) & 3) << 4);
      Iu[l / 16] += q6 * static_cast<int32_t>(a.q[32 * b + l]);
    }
    const int32_t A = sc[2 * g] * (Iu[0] - 32 * a.s[2 * b]) + sc[2 * g + 1] * (Iu[1] - 32 * a.s[2 * b + 1]);
    acc = std::fma(d * a.d[b], static_cast<float>(A), acc);
  }
  return acc;
}

// Row dot product with the kernel's order: LPR lanes, lane l visits units l, l+LPR, ...; butterfly reduction (xor, LPR/2 .. 1).
inline float emul_row(int ty, const uint8_t* row, uint32_t K, const Act32& a, uint32_t lpr) {
  const uint32_t nunits = K / unit_weights(ty);
  std::vector<float> v(lpr, 0.0f), w(lpr);
  for (uint32_t l = 0; l < lpr; ++l)
    for (uint32_t u = l; u < nunits; u += lpr) v[l] = emul_unit(ty, row, u, a, v[l]);
  for (uint32_t o = lpr / 2; o > 0; o >>= 1) {
    for (uint32_t l = 0; l < lpr; ++l) w[l] = v[l] + v[l ^ o];
    v = w;
  }
  return v[0];
}

// Reference with the CPU decoders (double): sum of dequantised weight * dequantised activation, and the sum of |terms|.
inline double ref_row(int ty, const uint8_t* row, uint32_t K, const std::vector<float>& xdeq, double& abs_sum) {
  std::vector<float> y(K);
  quant::dequantize(gguf_type(ty), row, y.data(), K);
  double s = 0;
  abs_sum = 0;
  for (uint32_t k = 0; k < K; ++k) {
    double t = static_cast<double>(y[k]) * static_cast<double>(xdeq[k]);
    s += t;
    abs_sum += std::fabs(t);
  }
  return s;
}

}  // namespace rue::kernels::mvh
