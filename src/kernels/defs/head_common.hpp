// head_common.hpp: host side of the output head kernels. Header only, shared by defs/head_*.cpp.
//
//  * the split weight layout of output.weight (Q6_K, 248,320 rows x 2,048) the head kernels read: "pre" + "low" (+ "b3"), built from
//    GGUF Q6_K rows by split_q6k();
//  * CPU references that reproduce the arithmetic of glsl/include/head_q6.glsl step by step (lane model, fma order, butterfly order);
//  * list / merge / guard / sampler references (the exact rule of the sampler is documented in glsl/head_final.comp and implemented
//    here with the same operations, so GPU and CPU agree bit for bit);
//  * data helpers: random Q6_K rows, the real rows of the model, real x_final vectors from the oracle dumps.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/head_gumbel.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"

namespace rue::kernels::head {

constexpr uint32_t kK = 2048, kSb = 8, kWgRows = 1024, kList = 20, kNoId = 0xFFFFFFFFu;
constexpr uint32_t kPreRow = 656, kLowRow = 1024, kB3Row = 256, kQ6Row = 1680, kVocab = 248320;
inline float neg_inf() { return -INFINITY; }

// ---- weights ------------------------------------------------------------------------------------------------------
struct Split {
  uint32_t rows = 0;
  std::vector<uint8_t> pre, low, b3;
  const uint8_t* qh(uint32_t r, uint32_t sb) const { return &pre[size_t(r) * kPreRow + sb * 64]; }
  const int8_t* sc(uint32_t r, uint32_t sb) const { return reinterpret_cast<const int8_t*>(&pre[size_t(r) * kPreRow + 512 + sb * 16]); }
  uint16_t dh(uint32_t r, uint32_t sb) const { uint16_t d; std::memcpy(&d, &pre[size_t(r) * kPreRow + 640 + sb * 2], 2); return d; }
  const uint8_t* ql(uint32_t r, uint32_t sb) const { return &low[size_t(r) * kLowRow + sb * 128]; }
};

// rows of GGUF Q6_K (1680 bytes each) -> the split layout
inline Split split_q6k(const uint8_t* q6, uint32_t rows) {
  Split s;
  s.rows = rows;
  s.pre.assign(size_t(rows) * kPreRow, 0);
  s.low.assign(size_t(rows) * kLowRow, 0);
  s.b3.assign(size_t(rows) * kB3Row, 0);
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t sb = 0; sb < kSb; ++sb) {
      const uint8_t* blk = q6 + size_t(r) * kQ6Row + sb * 210;
      std::memcpy(&s.low[size_t(r) * kLowRow + sb * 128], blk, 128);
      std::memcpy(&s.pre[size_t(r) * kPreRow + sb * 64], blk + 128, 64);
      std::memcpy(&s.pre[size_t(r) * kPreRow + 512 + sb * 16], blk + 192, 16);
      std::memcpy(&s.pre[size_t(r) * kPreRow + 640 + sb * 2], blk + 208, 2);
    }
    for (uint32_t lane = 0; lane < 32; ++lane) {
      uint32_t sb = lane >> 2, j = lane & 3, h = j >> 1, lh = j & 1;
      const uint8_t* ql = &s.low[size_t(r) * kLowRow + sb * 128];
      uint32_t w[2] = {0, 0};
      for (uint32_t k = 0; k < 4; ++k)
        for (uint32_t i = 0; i < 4; ++i) {
          uint32_t nib = 0;
          for (uint32_t p = 0; p < 4; ++p) {
            uint32_t b = ql[64 * h + ((k & 1) ? 32 : 0) + 16 * lh + 4 * i + p];
            nib |= ((b >> (k >= 2 ? 7 : 3)) & 1u) << p;
          }
          w[k >> 1] |= nib << (16 * (k & 1) + 4 * i);
        }
      std::memcpy(&s.b3[size_t(r) * kB3Row + lane * 8], w, 8);
    }
  }
  return s;
}

// ---- CPU references of the lane arithmetic --------------------------------------------------------------------------
inline float h2f(uint16_t h) { return f16_to_f32(h); }

// the 32 lane partials of one row and one column; mode 0 = exact, 2 / 3 = preselector with 2 / 3 high bits
inline float row_sum_butterfly(float* v) {
  for (int o = 16; o >= 1; o >>= 1) {
    float nv[32];
    for (int i = 0; i < 32; ++i) nv[i] = v[i] + v[i ^ o];
    std::memcpy(v, nv, sizeof nv);
  }
  return v[0];
}

inline float row_score(const Split& w, uint32_t r, const Act32& x, int mode) {
  float lane_v[32];
  for (uint32_t lane = 0; lane < 32; ++lane) {
    const uint32_t sb = lane >> 2, j = lane & 3, h = j >> 1, lh = j & 1;
    const uint8_t* qh = w.qh(r, sb);
    const uint8_t* ql = w.ql(r, sb);
    const int8_t* sc = w.sc(r, sb);
    uint32_t b3w[2];
    std::memcpy(b3w, &w.b3[size_t(r) * kB3Row + lane * 8], 8);
    float acc = 0.0f;
    for (uint32_t k = 0; k < 4; ++k) {
      int isum = 0;
      for (uint32_t i = 0; i < 4; ++i)
        for (uint32_t p = 0; p < 4; ++p) {
          uint32_t l = 16 * lh + 4 * i + p;
          uint32_t hi = (qh[32 * h + l] >> (2 * k)) & 3u;
          int xv = x.q[sb * 256 + 128 * h + 32 * k + 16 * lh + 4 * i + p];
          if (mode == 0) {
            uint32_t b = ql[64 * h + ((k & 1) ? 32 : 0) + l];
            uint32_t nib = (k >> 1) ? (b >> 4) : (b & 15u);
            isum += int(nib | (hi << 4)) * xv;
          } else if (mode == 2) {
            isum += int(hi) * xv;
          } else {
            uint32_t nib = (b3w[k >> 1] >> (16 * (k & 1) + 4 * i)) & 0xFu;
            uint32_t b3 = (nib >> p) & 1u;
            isum += int((hi << 1) | b3) * xv;
          }
        }
      int s = sc[8 * h + lh + 2 * k];
      int sx = x.s[16 * sb + 8 * h + 2 * k + lh];
      int v = mode == 0 ? s * (isum - 32 * sx) : mode == 2 ? s * (32 * isum - 49 * sx) : s * (16 * isum - 57 * sx);
      acc = std::fmaf(float(v), x.d[8 * sb + 4 * h + k], acc);
    }
    float dsb = h2f(w.dh(r, sb));
    float res = dsb * acc;
    if (mode != 0) res = res * 0.5f;
    lane_v[lane] = res;
  }
  return row_sum_butterfly(lane_v);
}

// ---- lists ---------------------------------------------------------------------------------------------------------
struct Ent {
  float v;
  uint32_t id;
};
inline float clean(float v) { return std::isnan(v) ? neg_inf() : (v == 0.0f ? 0.0f : v); }
// order: larger value first, ties: lower id first (NaN already replaced by -inf; invalid entries have id kNoId and sort last)
inline bool ent_before(const Ent& a, const Ent& b) { return a.v != b.v ? a.v > b.v : a.id < b.id; }

// top-n of entries (valid ones only), padded with (-inf, kNoId) to `pad` entries
inline std::vector<Ent> top_list(std::vector<Ent> e, uint32_t n, uint32_t pad) {
  e.erase(std::remove_if(e.begin(), e.end(), [](const Ent& x) { return x.id == kNoId; }), e.end());
  std::sort(e.begin(), e.end(), ent_before);
  std::vector<Ent> out(pad, Ent{neg_inf(), kNoId});
  for (uint32_t i = 0; i < n && i < e.size() && i < pad; ++i) out[i] = e[i];
  // an entry whose value is -inf is a "no entry" (the GPU reports id kNoId for it)
  for (auto& x : out) if (x.v == neg_inf()) x.id = kNoId;
  return out;
}

// ---- data generators -------------------------------------------------------------------------------------------------
inline uint16_t sane_d(Rng& r) {   // fp16 around 2^-9 .. 2^-6: realistic magnitude of the head (|w| < ~0.5)
  uint32_t sign = r.u32() & 1u, e = 6u + r.below(4), m = r.u32() & 0x3FFu;
  return uint16_t((sign << 15) | (e << 10) | m);
}
// random Q6_K rows; adversarial: extreme quants and scales (|d| large, all-ones planes, scales -128 / 127)
inline std::vector<uint8_t> random_q6k(Rng& rng, uint32_t rows, bool adversarial) {
  std::vector<uint8_t> out(size_t(rows) * kQ6Row);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t sb = 0; sb < kSb; ++sb) {
      uint8_t* blk = &out[size_t(r) * kQ6Row + sb * 210];
      if (!adversarial) {
        rng.fill(blk, 208);
        uint16_t d = sane_d(rng);
        std::memcpy(blk + 208, &d, 2);
      } else {
        static const uint16_t ds[] = {0x3C00, 0x0001, 0x7BFF, 0xFBFF, 0x0000, 0x2400};
        static const uint16_t bad_ds[] = {0x7E00, 0x7C00, 0xFC00};   // NaN, +inf, -inf scales: NaN policy (such a row scores NaN and never wins)
        uint32_t mode = (r + sb) % 4;
        for (int i = 0; i < 128; ++i) blk[i] = mode == 0 ? 0xFF : mode == 1 ? 0x00 : mode == 2 ? (i & 1 ? 0xF0 : 0x0F) : uint8_t(rng.u32() >> 24);
        for (int i = 0; i < 64; ++i) blk[128 + i] = mode == 0 ? 0xFF : mode == 1 ? 0x00 : mode == 2 ? 0xAA : uint8_t(rng.u32() >> 24);
        for (int i = 0; i < 16; ++i) blk[192 + i] = uint8_t(mode == 0 ? 127 : mode == 1 ? 0x80 : mode == 2 ? (i & 1 ? 0x80 : 127) : (rng.u32() >> 24));
        uint16_t d = ds[(r * 3 + sb) % 6];
        if (r % 13 == 5 && sb == 2) d = bad_ds[(r / 13) % 3];
        std::memcpy(blk + 208, &d, 2);
      }
    }
  return out;
}

// act32 of x scaled to a plausible head input (|x| up to ~90, heavy tails)
inline Act32 random_act(Rng& rng, bool adversarial, uint32_t n = kK) {
  std::vector<float> v(n);
  for (uint32_t i = 0; i < n; ++i) {
    double g = rng.normal();
    v[i] = adversarial ? float((i % 7 == 0) ? 90.0 * (rng.u32() & 1 ? 1 : -1) : (i % 5 == 0 ? 0.0 : g * 0.01)) : float(g * (rng.u32() % 16 == 0 ? 12.0 : 1.5));
  }
  return act32_quantize(v.data(), n);
}

// the three act32 buffers of `ncols` columns (column c: q at c*2048, d at c*256, s at c*512 bytes)
inline void pack_act_columns(const std::vector<Act32>& x, uint32_t ncols, BufferSpec& xq, BufferSpec& xd, BufferSpec& xs) {
  xq.name = "xq"; xq.role = Role::Input; xq.bytes = size_t(ncols) * kK; xq.init.clear();
  xd.name = "xd"; xd.role = Role::Input; xd.bytes = size_t(ncols) * kK / 32 * 4; xd.init.clear();
  xs.name = "xs"; xs.role = Role::Input; xs.bytes = size_t(ncols) * kK / 16 * 4; xs.init.clear();
  for (uint32_t col = 0; col < ncols; ++col) {
    const Act32& a = x[col % x.size()];
    xq.init.insert(xq.init.end(), reinterpret_cast<const uint8_t*>(a.q.data()), reinterpret_cast<const uint8_t*>(a.q.data()) + kK);
    xd.init.insert(xd.init.end(), reinterpret_cast<const uint8_t*>(a.d.data()), reinterpret_cast<const uint8_t*>(a.d.data()) + kK / 8);
    xs.init.insert(xs.init.end(), reinterpret_cast<const uint8_t*>(a.s.data()), reinterpret_cast<const uint8_t*>(a.s.data()) + kK / 4);
  }
}

// ---- the sampler (rule: glsl/head_final.comp) ----------------------------------------------------------------------------
struct SampleParams {
  uint32_t flags = 0;       // bit0 sample (else greedy), bit1 increment count[token]
  uint32_t top_k = 20;
  float inv_temp = 0, top_p = 1, rep = 1, inv_rep = 1, freq = 0, pres = 0;
  uint32_t rnd = 0;
  void pack(uint32_t* w) const {   // 16 words
    std::memset(w, 0, 64);
    w[0] = flags; w[1] = top_k;
    std::memcpy(&w[2], &inv_temp, 4); std::memcpy(&w[3], &top_p, 4); std::memcpy(&w[4], &rep, 4); std::memcpy(&w[5], &inv_rep, 4);
    std::memcpy(&w[6], &freq, 4); std::memcpy(&w[7], &pres, 4);
    w[8] = rnd;
  }
};
struct SampleResult {
  uint32_t token = 0, flags = 0, n_unsafe = 0, n_keep = 0, sidx = 0;
  float logit = 0;
  uint32_t ids[20];
  float vals[20];
  void pack(uint32_t* w) const {   // 48 words
    std::memset(w, 0, 192);
    w[0] = token; std::memcpy(&w[1], &logit, 4); w[2] = flags; w[3] = n_unsafe; w[4] = n_keep; w[5] = sidx;
    for (int j = 0; j < 20; ++j) { w[8 + j] = ids[j]; std::memcpy(&w[28 + j], &vals[j], 4); }
  }
};
inline float rue_exp(float x) {
  if (x < -87.0f) return 0.0f;
  float t = std::fmaf(x, 1.44269502e+00f, 0.5f);
  float n = std::floor(t);
  float r = std::fmaf(-n, 0.693145752f, x);
  r = std::fmaf(-n, 1.42860677e-06f, r);
  float p = 1.98412701e-04f;
  p = std::fmaf(p, r, 1.38888891e-03f);
  p = std::fmaf(p, r, 8.33333377e-03f);
  p = std::fmaf(p, r, 4.16666679e-02f);
  p = std::fmaf(p, r, 1.66666672e-01f);
  p = std::fmaf(p, r, 5.00000000e-01f);
  p = std::fmaf(p, r, 1.0f);
  p = std::fmaf(p, r, 1.0f);
  uint32_t eb = uint32_t(int(n) + 127) << 23;
  float sc;
  std::memcpy(&sc, &eb, 4);
  return p * sc;
}
// `merged` = the exact top entries of the column (best first, entries with id kNoId absent), counts[id] = u16 count table (may be null)
inline SampleResult sample_ref(const std::vector<Ent>& merged, const SampleParams& sp, const uint16_t* counts, uint32_t n_unsafe) {
  SampleResult res;
  for (int j = 0; j < 20; ++j) { res.ids[j] = kNoId; res.vals[j] = neg_inf(); }
  uint32_t n = 0;
  for (; n < 20 && n < merged.size() && merged[n].id != kNoId; ++n) { res.ids[n] = merged[n].id; res.vals[n] = merged[n].v; }
  res.n_unsafe = n_unsafe;
  if (n_unsafe) res.flags |= 2;
  if (n == 0) { res.flags |= 1; return res; }
  float sv[20]; uint32_t si[20], so[20];
  for (uint32_t j = 0; j < n; ++j) {
    float l = res.vals[j];
    if (counts) {
      uint32_t cnt = counts[res.ids[j]];
      if (cnt > 0) {
        float lr = (l <= 0.0f) ? l * sp.rep : l * sp.inv_rep;
        float t = float(cnt) * sp.freq;
        t = t + sp.pres;
        l = lr - t;
      }
    }
    uint32_t pos = j;
    while (pos > 0 && (sv[pos - 1] < l || (sv[pos - 1] == l && si[pos - 1] > res.ids[j]))) { sv[pos] = sv[pos - 1]; si[pos] = si[pos - 1]; so[pos] = so[pos - 1]; --pos; }
    sv[pos] = l; si[pos] = res.ids[j]; so[pos] = j;
  }
  if ((sp.flags & 1u) == 0 || sp.inv_temp == 0.0f) { res.token = si[0]; res.logit = res.vals[so[0]]; res.n_keep = 1; return res; }
  uint32_t k = std::min(std::max(sp.top_k, 1u), n);
  float cum[20];
  float acc = 0.0f;
  for (uint32_t j = 0; j < k; ++j) {
    float sj = sv[j] * sp.inv_temp, s0 = sv[0] * sp.inv_temp;
    float d = sj - s0;
    acc = acc + rue_exp(d);
    cum[j] = acc;
  }
  uint32_t nkeep = k;
  if (sp.top_p < 1.0f) {
    float thr_p = sp.top_p * cum[k - 1];
    for (uint32_t j = 0; j < k; ++j) if (cum[j] >= thr_p) { nkeep = j + 1; break; }
  }
  float u = float(sp.rnd >> 8) * 5.96046448e-08f;
  float thr = u * cum[nkeep - 1];
  uint32_t sidx = nkeep - 1;
  for (uint32_t j = 0; j < nkeep; ++j) if (cum[j] > thr) { sidx = j; break; }
  res.token = si[sidx]; res.logit = res.vals[so[sidx]]; res.n_keep = nkeep; res.sidx = sidx;
  return res;
}

// The Gumbel rule of head_final (truncated sampling on the card; documented in glsl/head_final.comp): `merged` = the exact top entries of the column
// (logits z, best first); top_k 0 = all entries; top_p < 1: nucleus of the kept entries on softmax(z) at temperature 1; token = argmax of
// q_j = fma(z_j, inv_t, g(seed, pos, id_j)) over the nucleus (ties: lowest id).
// whole-vocabulary denominator of top-p (head_final bit 2): Z = tree sum over the workgroups of S_wg * rue_exp(M_wg - z_0) (256-entry tree, strides 128 .. 1)
inline float lse_total_ref(const float* lse, uint32_t nwg, float z0, bool valid0) {
  float zp[256] = {};
  for (uint32_t t = 0; t < nwg && t < 256; ++t) {
    float M = lse[2 * t], S = lse[2 * t + 1], e = 0.0f;
    if (valid0 && M != neg_inf()) e = S * rue_exp(M - z0);
    zp[t] = e;
  }
  for (uint32_t st = 128; st > 0; st >>= 1) for (uint32_t t = 0; t < st; ++t) zp[t] = zp[t] + zp[t + st];
  return zp[0];
}
// whole_total = true: the nucleus is measured against top_p * Ztot (bit 2 rule); when the list does not reach it the result has flags bit 2 and n_keep 1
inline SampleResult gumbel_final_ref(const std::vector<Ent>& merged, uint32_t top_k, float top_p, float inv_t, uint64_t seed, uint32_t pos, uint32_t n_unsafe, bool whole_total = false, float Ztot = 0.0f) {
  SampleResult res;
  for (int j = 0; j < 20; ++j) { res.ids[j] = kNoId; res.vals[j] = neg_inf(); }
  uint32_t n = 0;
  for (; n < 20 && n < merged.size() && merged[n].id != kNoId; ++n) { res.ids[n] = merged[n].id; res.vals[n] = merged[n].v; }
  res.n_unsafe = n_unsafe;
  if (n_unsafe) res.flags |= 2;
  if (n == 0) { res.flags |= 1; return res; }
  uint32_t k = top_k == 0 ? n : std::min(std::max(top_k, 1u), n);
  uint32_t nkeep = k;
  if (whole_total) {
    float cum[20];
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) { float d = res.vals[j] - res.vals[0]; acc = acc + rue_exp(d); cum[j] = acc; }
    float thr_p = top_p * Ztot;
    nkeep = 0;
    for (uint32_t j = 0; j < k; ++j) if (cum[j] >= thr_p) { nkeep = j + 1; break; }
    if (nkeep == 0) { res.flags |= 4; nkeep = 1; }
  } else if (top_p < 1.0f) {
    float cum[20];
    float acc = 0.0f;
    for (uint32_t j = 0; j < k; ++j) { float d = res.vals[j] - res.vals[0]; acc = acc + rue_exp(d); cum[j] = acc; }
    float thr_p = top_p * cum[k - 1];
    for (uint32_t j = 0; j < k; ++j) if (cum[j] >= thr_p) { nkeep = j + 1; break; }
  }
  float bq = neg_inf();
  uint32_t bj = 0;
  for (uint32_t j = 0; j < nkeep; ++j) {
    float q = rue::gumbel::perturbed(res.vals[j], inv_t, rue::gumbel::gumbel(seed, pos, res.ids[j]));
    if (q > bq || (q == bq && res.ids[j] < res.ids[bj])) { bq = q; bj = j; }
  }
  res.token = res.ids[bj]; res.logit = res.vals[bj]; res.n_keep = nkeep; res.sidx = bj;
  return res;
}

// ---- tolerance of a score: 2e-5 of the sum of absolute terms (|d| * |sc| * |q-32| * |x| summed) -------------------------------
inline double row_abs_terms(const Split& w, uint32_t r, const Act32& x) {
  double t = 0;
  for (uint32_t sb = 0; sb < kSb; ++sb) {
    double d = std::fabs(double(h2f(w.dh(r, sb))));
    for (uint32_t blk = 0; blk < 8; ++blk)
      for (uint32_t half = 0; half < 2; ++half) {
        int sc = std::abs(int(w.sc(r, sb)[blk * 2 + half]));
        double dx = std::fabs(double(x.d[sb * 8 + blk]));
        long long sxa = 0;
        for (uint32_t t2 = 0; t2 < 16; ++t2) sxa += std::abs(int(x.q[sb * 256 + blk * 32 + half * 16 + t2]));
        t += d * sc * 32.0 * dx * double(sxa);   // |q - 32| <= 32
      }
  }
  return t;
}

}  // namespace rue::kernels::head
