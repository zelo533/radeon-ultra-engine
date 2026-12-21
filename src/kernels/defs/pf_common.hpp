// Shared helpers of the prefill attention kernel definitions (pf_attn*, pf_idx*, pf_kv*). Header only, not a kernel.
// Everything here is CPU-side: fast data generators, the "sticky" selection model (successive rows pick nearly the same blocks, as the
// real indexer does: AMD measured 93 - 95 % overlap between successive queries), the row-tile union builder (the CPU twin of pf_idx_union)
// and the double-precision attention row reference (the maths of the decode kernels attn_part + attn_merge, MODEL.md 4.7).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "kernels/defs/attn_common.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"

namespace rue::kernels::pf {
using namespace rue::kernels::seq;

constexpr uint32_t kDenseMaxPos = 2050;   // rows with p <= 2050 see at most 2051 cells: QSA == dense
constexpr uint32_t kUCap = 8320;          // capacity of one row-tile union (16 rows x 513 blocks = 8208 at most)

inline uint64_t splitmix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// standard normal from a 64-bit key (Box-Muller on two hashes)
inline double hnormal(uint64_t key) {
  const uint64_t a = splitmix(key), b = splitmix(key ^ 0xD1B54A32D192ED03ull);
  const double u1 = (static_cast<double>(a >> 11) + 0.5) * (1.0 / 9007199254740992.0), u2 = static_cast<double>(b >> 11) * (1.0 / 9007199254740992.0);
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// f16 bits of n values with roughly normal distribution (sum of four uniforms) and standard deviation `sd`; fast enough for 10^8 values.
inline void fast_f16(std::vector<uint16_t>& out, size_t off, size_t n, uint64_t seed, double sd) {
  uint64_t s = splitmix(seed);
  const double k = sd * 3.4641016151377544;   // u has variance 1/12: scale by 2 sqrt(3) so the sd is `sd`
  for (size_t i = 0; i < n; ++i) {
    s = splitmix(s);
    const double u = (static_cast<double>(s & 0xFFFF) + static_cast<double>((s >> 16) & 0xFFFF) + static_cast<double>((s >> 32) & 0xFFFF) + static_cast<double>(s >> 48)) / 65535.0 * 0.5 - 1.0;
    out[off + i] = f32_to_f16(static_cast<float>(u * k));
  }
}

// ---- the sticky selection model --------------------------------------------------------------------------------------------------
// score_b(p) = a_b + sd * z_b(p): a_b fixed per block (what the block is "about"), z_b(p) a slowly varying noise (linear interpolation of
// independent normals every `period` rows). The top 512 blocks of the nv = (p+1)/4 complete ones are the selection. period and sd set the overlap of
// successive rows (calibrated by sel_overlap()).
struct Sticky {
  uint64_t seed = 1;
  double sd = 0.5;
  uint32_t period = 24;
};
inline void sticky_scores(const Sticky& m, uint32_t p, uint32_t nv, std::vector<float>& sc) {
  sc.resize(nv);
  const uint32_t seg = p / m.period;
  const double f = static_cast<double>(p % m.period) / m.period;
  for (uint32_t b = 0; b < nv; ++b) {
    const uint64_t k = m.seed ^ (static_cast<uint64_t>(b) << 20);
    const double a = hnormal(k), z0 = hnormal(k ^ (static_cast<uint64_t>(seg) * 0x9E37ull + 1)), z1 = hnormal(k ^ (static_cast<uint64_t>(seg + 1) * 0x9E37ull + 1));
    sc[b] = static_cast<float>(a + m.sd * ((1.0 - f) * z0 + f * z1));
  }
}
// block ids of one row's selection, ascending; n <= 512: all blocks, then 0xFFFFFFFF padding (the idx_select format)
inline void select_row(const std::vector<float>& sc, uint32_t* out512) {
  const uint32_t nv = static_cast<uint32_t>(sc.size());
  std::vector<uint32_t> idx(nv);
  for (uint32_t i = 0; i < nv; ++i) idx[i] = i;
  if (nv > 512) {
    std::nth_element(idx.begin(), idx.begin() + 512, idx.end(), [&](uint32_t a, uint32_t b) { return sc[a] > sc[b] || (sc[a] == sc[b] && a < b); });
    idx.resize(512);
    std::sort(idx.begin(), idx.end());
  }
  for (uint32_t i = 0; i < 512; ++i) out512[i] = i < idx.size() ? idx[i] : 0xFFFFFFFFu;
}
inline std::vector<uint32_t> sticky_selection(const Sticky& m, uint32_t pos0, uint32_t T) {
  std::vector<uint32_t> sel(static_cast<size_t>(T) * 512);
  std::vector<float> sc;
  for (uint32_t t = 0; t < T; ++t) {
    const uint32_t p = pos0 + t, nv = (p + 1) / 4;
    sticky_scores(m, p, nv, sc);
    select_row(sc, &sel[static_cast<size_t>(t) * 512]);
  }
  return sel;
}

// ---- row-tile unions (CPU twin of pf_idx_union) -------------------------------------------------------------------------------------
struct Union {
  std::vector<uint32_t> blk, mask, count;   // [ntile][kUCap], [ntile][kUCap], [ntile]
  uint64_t total = 0, rows = 0;             // sums for statistics: union sizes and rows in the sparse domain
};
inline Union build_union(const uint32_t* sel, uint32_t pos0, uint32_t T) {
  const uint32_t ntile = (T + 15) / 16;
  Union u;
  u.blk.assign(static_cast<size_t>(ntile) * kUCap, 0xFFFFFFFFu);
  u.mask.assign(static_cast<size_t>(ntile) * kUCap, 0);
  u.count.assign(ntile, 0);
  for (uint32_t tl = 0; tl < ntile; ++tl) {
    std::map<uint32_t, uint32_t> mk;
    for (uint32_t r = 0; r < 16 && tl * 16 + r < T; ++r) {
      const uint32_t t = tl * 16 + r, p = pos0 + t;
      if (p <= kDenseMaxPos) continue;
      u.rows++;
      const uint32_t nv = (p + 1) / 4;
      for (uint32_t k = 0; k < 512; ++k) mk[sel[static_cast<size_t>(t) * 512 + k]] |= 1u << r;
      if (((p + 1) & 3) != 0) mk[nv] |= 1u << r;
    }
    uint32_t n = 0;
    for (auto& kv : mk) {
      if (n >= kUCap) fail("union of tile %u exceeds the capacity", tl);
      u.blk[static_cast<size_t>(tl) * kUCap + n] = kv.first;
      u.mask[static_cast<size_t>(tl) * kUCap + n] = kv.second;
      ++n;
    }
    u.count[tl] = n;
    u.total += n;
  }
  return u;
}

// fraction of the 512 selected blocks that row t shares with row t-1 (mean over the rows of a selection array), and the mean union size per 16-row tile
inline double sel_overlap(const std::vector<uint32_t>& sel, uint32_t T) {
  double s = 0;
  uint32_t n = 0;
  for (uint32_t t = 1; t < T; ++t) {
    std::vector<uint32_t> a(sel.begin() + static_cast<size_t>(t - 1) * 512, sel.begin() + static_cast<size_t>(t) * 512), b(sel.begin() + static_cast<size_t>(t) * 512, sel.begin() + static_cast<size_t>(t + 1) * 512), c;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(c));
    s += static_cast<double>(c.size()) / 512.0;
    ++n;
  }
  return n ? s / n : 0;
}

// mean union size / 512 of tiles of RT consecutive rows (RT = 1: one row, selection + tail), over the rows of the sparse domain
inline double union_ratio(const std::vector<uint32_t>& sel, uint32_t pos0, uint32_t T, uint32_t RT) {
  double tot = 0;
  uint32_t n = 0;
  for (uint32_t t0 = 0; t0 + RT <= T; t0 += RT) {
    std::set<uint32_t> u;
    bool ok = true;
    for (uint32_t r = 0; r < RT; ++r) {
      const uint32_t p = pos0 + t0 + r;
      if (p <= kDenseMaxPos) { ok = false; break; }
      for (uint32_t k = 0; k < 512; ++k) u.insert(sel[static_cast<size_t>(t0 + r) * 512 + k]);
      if (((p + 1) & 3) != 0) u.insert((p + 1) / 4);
    }
    if (!ok) continue;
    tot += static_cast<double>(u.size()) / 512.0;
    ++n;
  }
  return n ? tot / n : 0;
}

// ---- attention row reference (double) -----------------------------------------------------------------------------------------------
struct RowRef {
  std::vector<double> u, mag;   // u[4096]: (o / l) * sigmoid(gate); mag[4096]: tolerance scale (sum |p v| / l * sigmoid * (error model))
};
// qn: f16 bits [16][256] of the row; kc, vc: f16 cache [cell][2][256]; gate: pointer to the row's raw projection [16][512] (gate at +256);
// cells: the attended cells of the row (all kv heads share them).
// p_underflow (the 8-bit cache's tests): add the contribution the kernel's f16 probabilities cannot carry to the tolerance: a weight below 2^-25 (relative to the row maximum) rounds to zero in
// P, so the cells that are not the maximum can lose up to n x 3.1e-8 x max|v| / l of the output. With the f16 cache the dominant cell's V is never zero, so this never matters there; the 8-bit cache
// turns every value below half a step of its group into exactly 0, and a row whose dominant cell has V = 0 in a dim is then made of exactly these small weights (outputs of 1e-7 in a row of 785).
inline RowRef attn_row_ref(const uint16_t* qn, const uint16_t* kc, const uint16_t* vc, const float* gate, const std::vector<uint32_t>& cells, bool p_underflow = false) {
  RowRef r;
  r.u.assign(4096, 0.0);
  r.mag.assign(4096, 0.0);
  std::vector<double> s(cells.size());
  for (uint32_t h = 0; h < 16; ++h) {
    const uint32_t g = h / 8;
    double sabs = 0;
    std::vector<double> q(256);
    for (int d = 0; d < 256; ++d) q[d] = f16_to_f32(qn[h * 256 + d]);
    for (size_t i = 0; i < cells.size(); ++i) {
      const uint16_t* k = kc + (static_cast<size_t>(cells[i]) * 2 + g) * 256;
      double a = 0, aa = 0;
      for (int d = 0; d < 256; ++d) {
        const double t = q[d] * f16_to_f32(k[d]);
        a += t;
        aa += std::fabs(t);
      }
      s[i] = a / 16.0;
      sabs = std::max(sabs, aa / 16.0);
    }
    const double m = *std::max_element(s.begin(), s.end());
    double l = 0;
    std::vector<double> o(256, 0.0), oa(256, 0.0), vmax(256, 0.0);
    for (size_t i = 0; i < cells.size(); ++i) {
      const double pe = std::exp(s[i] - m);
      l += pe;
      const uint16_t* v = vc + (static_cast<size_t>(cells[i]) * 2 + g) * 256;
      for (int d = 0; d < 256; ++d) {
        const double x = pe * f16_to_f32(v[d]);
        o[d] += x;
        oa[d] += std::fabs(x);
        vmax[d] = std::max(vmax[d], static_cast<double>(std::fabs(f16_to_f32(v[d]))));
      }
    }
    const double es = 4e-7 * sabs;
    for (int d = 0; d < 256; ++d) {
      const double sg = sigmoid_d(gate[h * 512 + 256 + d]);
      r.u[h * 256 + d] = o[d] / l * sg;
      r.mag[h * 256 + d] = (6e-4 + 3.0 * es) * (oa[d] / l) * sg + 1e-7 + (p_underflow ? static_cast<double>(cells.size()) * 3.1e-8 * vmax[d] / l * sg : 0.0);
    }
  }
  return r;
}

inline std::vector<uint32_t> dense_cells(uint32_t p) {
  std::vector<uint32_t> c(p + 1);
  for (uint32_t i = 0; i <= p; ++i) c[i] = i;
  return c;
}
inline std::vector<uint32_t> sparse_cells(uint32_t p, const uint32_t* sel512) {
  std::vector<uint32_t> c;
  const uint32_t nv = (p + 1) / 4;
  for (uint32_t k = 0; k < 512; ++k)
    for (uint32_t j = 0; j < 4; ++j) c.push_back(sel512[k] * 4 + j);
  for (uint32_t t = 4 * nv; t <= p; ++t) c.push_back(t);
  return c;
}

}  // namespace rue::kernels::pf
