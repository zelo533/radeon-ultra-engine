// nc_hostmoe_avx512: the AVX-512 form of the host expert kernels (nc_hostmoe.hpp). Compiled with -mavx512f/bw/vl/dq/vnni
// and -ffp-contract=off; only called after nc::hostmoe::avx512_available() said yes.
//
// Integer part (exact, so any order): a "pair" = two 32-weight blocks = 64 bytes of weights in natural order. Weight =
// magnitude (u8) and a sign bit; the up rows apply the sign to the latent byte (mask_sub) and take vpdpbusd(magnitude,
// signed latent); the down rows apply it to the weight and take vpdpbusd(hidden (0..127, unsigned), signed weight). Four
// pairs give four vectors of 16 dword partials; hsum4 turns them into the 16 half-block sums (16 weights each), the IQ
// half-block multipliers (1 + 2 n) are applied, the two halves added: 8 block sums. MXFP4: one 64-byte load = 4 blocks of
// nibbles; low and high nibbles are interleaved into natural order and looked up in a 16-entry table (vpshufb). IQ types:
// grid magnitudes gathered from the ggml grids (quant/tables.hpp), sign bits loaded as a 64-bit mask (IQ2_XXS: built from
// the 7-bit fields with pdep + parity, which is what ksigns_iq2xs holds).
// Float part: exactly the ops of nc_host.hpp, one IEEE operation per step (fma = vfmadd, ldexp = vscalefps, then flush).
#include <immintrin.h>

#include <cstring>

#include "nc/nc_hostmoe.hpp"
#include "quant/tables.hpp"

namespace rue::nc::hostmoe::detail {

namespace {

namespace qt = rue::quant::tables;

constexpr float kFltMin = 1.17549435e-38f;

inline __m512 flush(__m512 x) {   // nc_host ftz(): |x| < FLT_MIN -> signed zero
  const __mmask16 tiny = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(kFltMin), _CMP_LT_OQ);
  return _mm512_mask_and_ps(x, tiny, x, _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000u))));
}

// R[4 L + k] = sum of the four dwords of 128-bit lane L of p_k
inline __m512i hsum4(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
  const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
  const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
  return _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
}

inline uint64_t ld64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }

// ---- per-type tile decoders (LTL layouts: src/quant/ltl_iq.cpp, dec_iq.glsl; MX tile: nc_mxfp4.glsl) ----------------------
// pair(tile, p): magnitudes (64 bytes, natural order) and sign mask of blocks 2p, 2p+1
// mults(tile, m): m[2 b + h] = integer multiplier of half h (16 weights) of block b
// dscale(tile): the 4 super-block float scales (one per 8 lanes)
template <int T>
struct Dec;

template <>
struct Dec<1> {   // IQ3_S, tile 440: qs 0:256 (8 B/lane), signs 256:128 (u32/lane), d 384:8, qh 392:32, scales 424:16
  static constexpr uint32_t kTile = 440, kD = 384;
  static constexpr float kFactor = 1.0f;
  static inline void pair(const uint8_t* tile, int p, __m512i& mag, __mmask64& neg) {
    const int l = 2 * p;
    __m512i idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 8 * l)));
    const __mmask16 hb = static_cast<__mmask16>(ld16(tile + 392 + l));   // bit e: qh bit of index e (lane l, then l + 1)
    idx = _mm512_mask_or_epi32(idx, hb, idx, _mm512_set1_epi32(256));
    mag = _mm512_i32gather_epi32(idx, qt::iq3s_grid, 4);   // 16 dwords: the gather beats scalar loads here (Zen 5)
    neg = static_cast<__mmask64>(ld64(tile + 256 + 4 * l));
  }
  // M[g] dword j = multiplier of half (j & 1) of block 8 g + j / 2; block b's 4-bit scale = nibble (b & 1) of byte 424 + b / 2
  static inline void mults(const uint8_t* tile, __m512i* M) {
    const __m512i sh = _mm512_setr_epi32(0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
    for (int g = 0; g < 4; ++g) {
      const __m512i n = _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(ld32(tile + 424 + 4 * g))), sh), _mm512_set1_epi32(15));
      M[g] = _mm512_add_epi32(_mm512_add_epi32(n, n), _mm512_set1_epi32(1));
    }
  }
};

template <>
struct Dec<2> {   // IQ2_S, tile 328: qs 0:128 (4 B/lane), sg 128:128 (4 B/lane), qh 256:32, scales 288:32, d 320:8
  static constexpr uint32_t kTile = 328, kD = 320;
  static constexpr float kFactor = 0.125f;
  static inline void pair(const uint8_t* tile, int p, __m512i& mag, __mmask64& neg) {
    const int l = 2 * p;
    // grid entries by scalar loads (8 x 64-bit; faster than vpgatherdq on Zen 5); index e: qs byte e | bits 2e, 2e+1 of qh << 8
    const uint8_t* qs = tile + 4 * l;
    const uint32_t qh = ld16(tile + 256 + l);
    const auto G = [&](int e) { return static_cast<long long>(qt::iq2s_grid[qs[e] | ((qh >> (2 * e)) & 3u) << 8]); };
    mag = _mm512_set_epi64(G(7), G(6), G(5), G(4), G(3), G(2), G(1), G(0));
    neg = static_cast<__mmask64>(ld64(tile + 128 + 4 * l));
  }
  // half 0 of block b: low nibble of byte 288 + b, half 1: high nibble
  static inline void mults(const uint8_t* tile, __m512i* M) {
    const __m512i dup = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    const __m512i sh = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
    for (int g = 0; g < 4; ++g) {
      const __m512i b = _mm512_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tile + 288 + 8 * g)));
      const __m512i n = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(dup, b), sh), _mm512_set1_epi32(15));
      M[g] = _mm512_add_epi32(_mm512_add_epi32(n, n), _mm512_set1_epi32(1));
    }
  }
};

template <>
struct Dec<3> {   // IQ2_XXS, tile 264: 8 B/lane (4 grid bytes, u32 = 4 x 7-bit signs + 4-bit scale) 0:256, d 256:8
  static constexpr uint32_t kTile = 264, kD = 256;
  static constexpr float kFactor = 0.125f;
  // ksigns_iq2xs[i] = i | parity(i) << 7, for the four 7-bit fields of a at once (the IQ2_XXS kernel test meets all 128 fields)
  static inline uint32_t signs(uint32_t a) {
    const uint32_t s = _pdep_u32(a, 0x7F7F7F7Fu);
    uint32_t p = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | (p & 0x01010101u) << 7;
  }
  static inline void pair(const uint8_t* tile, int p, __m512i& mag, __mmask64& neg) {
    const int l = 2 * p;
    const uint64_t r0 = ld64(tile + 8 * l), r1 = ld64(tile + 8 * l + 8);
    const uint64_t i8 = (r0 & 0xFFFFFFFFull) | (r1 << 32);
    const auto G = [&](int e) { return static_cast<long long>(qt::iq2xxs_grid[(i8 >> (8 * e)) & 255u]); };
    mag = _mm512_set_epi64(G(7), G(6), G(5), G(4), G(3), G(2), G(1), G(0));
    neg = static_cast<__mmask64>(static_cast<uint64_t>(signs(static_cast<uint32_t>(r0 >> 32))) |
                                 static_cast<uint64_t>(signs(static_cast<uint32_t>(r1 >> 32))) << 32);
  }
  // block b's scale = top 4 bits of the u32 at 8 b + 4
  static inline void mults(const uint8_t* tile, __m512i* M) {
    const __m512i hi = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
    for (int g = 0; g < 4; ++g) {
      const __m512i n = _mm512_srli_epi32(_mm512_permutexvar_epi32(hi, _mm512_loadu_si512(tile + 64 * g)), 28);
      M[g] = _mm512_add_epi32(_mm512_add_epi32(n, n), _mm512_set1_epi32(1));
    }
  }
};

// Block sums and block scales of one tile (32 blocks): is0/is1 = float(isum) of blocks 0..15 / 16..31, f0/f1 their scales.
// act: the 32 act32 blocks the tile's blocks meet (block l at act + 32 l); actd: their d.
template <int T, bool UP>
inline void tile_dots(const uint8_t* tile, const int8_t* act, const float* actd, __m512& is0, __m512& is1, __m512& f0, __m512& f1) {
  const __m512i zero = _mm512_setzero_si512();
  const __m512i idx_c = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 16, 24, 17, 25, 18, 26, 19, 27);
  __m512i mult[4];
  if constexpr (T != 0) Dec<T>::mults(tile, mult);
  __m512i s_prev = zero;
  for (int g = 0; g < 4; ++g) {
    __m512i P[4];
    if constexpr (T == 0) {
      const __m512i m0f = _mm512_set1_epi8(0x0F);
      const __m512i ia = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), ib = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
      for (int zz = 0; zz < 2; ++zz) {
        const int z = 2 * g + zz;   // blocks 4 z .. 4 z + 3 = pairs 2 z, 2 z + 1
        const __m512i raw = _mm512_loadu_si512(tile + 64 * z);
        const __m512i lo = _mm512_and_si512(raw, m0f), hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m0f);
        const __m512i n[2] = {_mm512_permutex2var_epi64(lo, ia, hi), _mm512_permutex2var_epi64(lo, ib, hi)};
        for (int h = 0; h < 2; ++h) {
          const __m512i a = _mm512_loadu_si512(act + 64 * (2 * z + h));
          if constexpr (UP) {
            const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12));
            const __m512i mag = _mm512_shuffle_epi8(lut, n[h]);
            const __mmask64 neg = _mm512_test_epi8_mask(n[h], _mm512_set1_epi8(0x08));
            P[2 * zz + h] = _mm512_dpbusd_epi32(zero, mag, _mm512_mask_sub_epi8(a, neg, zero, a));
          } else {
            const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
            P[2 * zz + h] = _mm512_dpbusd_epi32(zero, a, _mm512_shuffle_epi8(lut, n[h]));
          }
        }
      }
    } else {
      for (int k = 0; k < 4; ++k) {
        const int p = 4 * g + k;
        __m512i mag;
        __mmask64 neg;
        Dec<T>::pair(tile, p, mag, neg);
        const __m512i a = _mm512_loadu_si512(act + 64 * p);
        if constexpr (UP) P[k] = _mm512_dpbusd_epi32(zero, mag, _mm512_mask_sub_epi8(a, neg, zero, a));
        else P[k] = _mm512_dpbusd_epi32(zero, a, _mm512_mask_sub_epi8(mag, neg, zero, mag));
      }
    }
    __m512i R = hsum4(P[0], P[1], P[2], P[3]);   // R[4 L + k] = half (L & 1) of block 8 g + 2 k + (L >> 1)
    if constexpr (T != 0) {
      const __m512i idx_t = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);   // natural 4 k + L
      R = _mm512_mullo_epi32(R, _mm512_permutexvar_epi32(idx_t, mult[g]));
    }
    const __m512i S = _mm512_add_epi32(R, _mm512_shuffle_i32x4(R, R, 0xB1));   // lane 0 elem k: block 2k, lane 2: block 2k+1
    if (g & 1) {
      const __m512 v = _mm512_cvtepi32_ps(_mm512_permutex2var_epi32(s_prev, idx_c, S));
      if (g == 1) is0 = v;
      else is1 = v;
    } else {
      s_prev = S;
    }
  }
  if constexpr (T == 0) {
    const __m512i e0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 512)));
    const __m512i e1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile + 528)));
    const __m512i b128 = _mm512_set1_epi32(128);
    f0 = flush(_mm512_scalef_ps(_mm512_loadu_ps(actd), _mm512_cvtepi32_ps(_mm512_sub_epi32(e0, b128))));
    f1 = flush(_mm512_scalef_ps(_mm512_loadu_ps(actd + 16), _mm512_cvtepi32_ps(_mm512_sub_epi32(e1, b128))));
  } else {
    const __m128 d4 = _mm_mul_ps(_mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tile + Dec<T>::kD))), _mm_set1_ps(Dec<T>::kFactor));
    const __m512 d16 = _mm512_castps128_ps512(d4);
    const __m512 ds0 = _mm512_permutexvar_ps(_mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), d16);
    const __m512 ds1 = _mm512_permutexvar_ps(_mm512_setr_epi32(2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3), d16);
    f0 = flush(_mm512_mul_ps(ds0, _mm512_loadu_ps(actd)));
    f1 = flush(_mm512_mul_ps(ds1, _mm512_loadu_ps(actd + 16)));
  }
}

// ---- float twins of nc_host.hpp (nc_exp, nc_tanh_pos, nc_relu2) ------------------------------------------------------------
inline __m512 v_exp(__m512 t) {
  t = _mm512_min_ps(_mm512_max_ps(t, _mm512_set1_ps(-110.0f)), _mm512_set1_ps(100.0f));
  const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(t, _mm512_set1_ps(1.44269502f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693145751953125f), t);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.42860677e-06f), r);
  __m512 p = _mm512_set1_ps(1.98412701e-04f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.38888892e-03f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.33333377e-03f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.16666679e-02f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.66666672e-01f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  return flush(_mm512_scalef_ps(p, k));
}

inline __m512 v_tanh_pos(__m512 u) {
  const __m512 one = _mm512_set1_ps(1.0f);
  const __m512 d = _mm512_add_ps(v_exp(_mm512_add_ps(u, u)), one);
  const __m512 big = _mm512_sub_ps(one, _mm512_mul_ps(_mm512_set1_ps(2.0f), flush(_mm512_div_ps(one, d))));
  const __m512 z = _mm512_mul_ps(u, u);
  __m512 p = _mm512_set1_ps(5.90027426e-04f);
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-1.45583437e-03f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(3.59212793e-03f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-8.86323582e-03f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(2.18694881e-02f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-5.39682545e-02f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.33333340e-01f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(-3.33333343e-01f));
  const __m512 small = _mm512_fmadd_ps(u, _mm512_mul_ps(z, p), u);
  __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(u, _mm512_set1_ps(0.55f), _CMP_GE_OQ), small, big);
  return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(u, _mm512_set1_ps(9.0f), _CMP_GT_OQ), r, one);
}

inline __m512 v_relu2(__m512 x) {
  const __m512 zero = _mm512_setzero_ps();
  const __mmask16 pos = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
  const __m512 u = flush(_mm512_mul_ps(x, _mm512_set1_ps(0.0625f)));
  const __mmask16 nz = _mm512_cmp_ps_mask(u, zero, _CMP_NEQ_OQ);
  const __m512 t = _mm512_mul_ps(v_tanh_pos(u), _mm512_set1_ps(16.0f));
  return _mm512_maskz_mov_ps(pos & nz, flush(_mm512_mul_ps(t, t)));
}

// act32 of 32 values (ref::a32::quantize / act32_block): q [32], *d
inline void quant32(const float* h, int8_t* q, float* d) {
  const __m512 x0 = _mm512_loadu_ps(h), x1 = _mm512_loadu_ps(h + 16);
  const __mmask16 o0 = _mm512_cmp_ps_mask(x0, x0, _CMP_ORD_Q), o1 = _mm512_cmp_ps_mask(x1, x1, _CMP_ORD_Q);
  const __m512 c0 = _mm512_maskz_mov_ps(o0, x0), c1 = _mm512_maskz_mov_ps(o1, x1);   // NaN lanes -> 0
  const float m = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(c0), _mm512_abs_ps(c1)));
  if (!(m >= 0x1p-118f) || m > 3.40282347e+38f) {
    std::memset(q, 0, 32);
    *d = 0.0f;
    return;
  }
  const __m512 inv = _mm512_set1_ps(127.0f / m);
  *d = m / 127.0f;
  const __m512 lo = _mm512_set1_ps(-127.0f), hi = _mm512_set1_ps(127.0f);
  const __m512 r0 = _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(c0, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), lo), hi);
  const __m512 r1 = _mm512_min_ps(_mm512_max_ps(_mm512_roundscale_ps(_mm512_mul_ps(c1, inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC), lo), hi);
  _mm_storeu_si128(reinterpret_cast<__m128i*>(q), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(r0)));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(q + 16), _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(r1)));
}

template <int T>
constexpr uint32_t kTileBytes = T == 0 ? 544u : T == 1 ? 440u : T == 2 ? 328u : 264u;

// 32 up rows (unit u = rows 32 u .. 32 u + 31 = tiles 24 u .. 24 u + 23) -> hidden block u
template <int T>
void up_unit(const uint8_t* up, const LatentPrep& lp, uint32_t u, Hidden& hid) {
  alignas(64) float isf[768], fsc[768], hv[32];
  for (uint32_t tt = 0; tt < 24; ++tt) {
    const uint8_t* tile = up + static_cast<size_t>(24u * u + tt) * kTileBytes<T>;
    const uint32_t ph = tt % 3;
    __m512 is0 = _mm512_setzero_ps(), is1 = is0, f0 = is0, f1 = is0;
    tile_dots<T, true>(tile, lp.q[ph], lp.d[ph], is0, is1, f0, f1);
    _mm512_store_ps(isf + 32 * tt, is0);
    _mm512_store_ps(isf + 32 * tt + 16, is1);
    _mm512_store_ps(fsc + 32 * tt, f0);
    _mm512_store_ps(fsc + 32 * tt + 16, f1);
  }
  // per row: acc = fma(isum, f, acc) over kb 0..23 in order. 8 rows at a time as independent scalar chains (the 16-row
  // gather form is slower on Zen 5: 96 gathers per unit)
  for (int r0 = 0; r0 < 32; r0 += 8) {
    __m128 acc[8];
    for (int i = 0; i < 8; ++i) acc[i] = _mm_setzero_ps();
    for (int kb = 0; kb < 24; ++kb)
      for (int i = 0; i < 8; ++i) {
        const int ix = 24 * (r0 + i) + kb;
        acc[i] = _mm_fmadd_ss(_mm_load_ss(isf + ix), _mm_load_ss(fsc + ix), acc[i]);
      }
    for (int i = 0; i < 8; ++i) hv[r0 + i] = _mm_cvtss_f32(acc[i]);
  }
  _mm512_store_ps(hv, v_relu2(_mm512_load_ps(hv)));
  _mm512_store_ps(hv + 16, v_relu2(_mm512_load_ps(hv + 16)));
  quant32(hv, hid.q + 32 * u, hid.d + u);
}

template <int T>
inline float down_row(const uint8_t* down, const Hidden& hid, uint32_t r) {
  __m512 vlo = _mm512_setzero_ps(), vhi = _mm512_setzero_ps();
  for (uint32_t t = 0; t < 4; ++t) {
    const uint8_t* tile = down + static_cast<size_t>(4u * r + t) * kTileBytes<T>;
    __m512 is0 = _mm512_setzero_ps(), is1 = is0, f0 = is0, f1 = is0;
    tile_dots<T, false>(tile, hid.q + 1024 * t, hid.d + 32 * t, is0, is1, f0, f1);
    vlo = _mm512_fmadd_ps(is0, f0, vlo);
    vhi = _mm512_fmadd_ps(is1, f1, vhi);
  }
  const __m512 s16 = _mm512_add_ps(vlo, vhi);                                                   // lanes l + (l ^ 16)
  const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(s16), _mm512_extractf32x8_ps(s16, 1));   // ^ 8
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));         // ^ 4
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));                                       // ^ 2
  const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));                                   // ^ 1
  return _mm_cvtss_f32(s1);
}

template <int T>
void up_rows_t(const uint8_t* up, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid) {
  for (uint32_t u = r0 / 32; u < r1 / 32; ++u) up_unit<T>(up, lp, u, hid);
}
template <int T>
void down_rows_t(const uint8_t* down, const Hidden& hid, uint32_t r0, uint32_t r1, float* y) {
  for (uint32_t r = r0; r < r1; ++r) y[r - r0] = down_row<T>(down, hid, r);
}

}  // namespace

void up_rows_avx512(int t, const uint8_t* up, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid) {
  switch (t) {
    case 0: up_rows_t<0>(up, lp, r0, r1, hid); break;
    case 1: up_rows_t<1>(up, lp, r0, r1, hid); break;
    case 2: up_rows_t<2>(up, lp, r0, r1, hid); break;
    default: up_rows_t<3>(up, lp, r0, r1, hid); break;
  }
}

void down_rows_avx512(int t, const uint8_t* down, const Hidden& hid, uint32_t r0, uint32_t r1, float* y) {
  switch (t) {
    case 0: down_rows_t<0>(down, hid, r0, r1, y); break;
    case 1: down_rows_t<1>(down, hid, r0, r1, y); break;
    case 2: down_rows_t<2>(down, hid, r0, r1, y); break;
    default: down_rows_t<3>(down, hid, r0, r1, y); break;
  }
}

}  // namespace rue::nc::hostmoe::detail
