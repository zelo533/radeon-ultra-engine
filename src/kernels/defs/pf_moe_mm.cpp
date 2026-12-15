// pf_moe_gu / pf_moe_down: the grouped routed-expert GEMMs of prompt reading (glsl/pf_moe_gu.comp, glsl/pf_moe_down.comp, include/pf_moe_core.glsl).
//
// A problem = one layer of one chunk: T tokens, the router logits (CPU), the CPU top-8 + stable sort + work items (pfmoe::sort_cpu, which
// pf_moe_book reproduces bit for bit: it is tested separately), nexp stored experts (synthetic random blocks, or the real rows of a layer),
// the act32 columns. The GPU result is compared with a DOUBLE-precision CPU reference built from the CPU decoder quant::dequantize and the
// dequantised act32 input, for every pair when the chunk is small and for a sample of pairs otherwise (first / last / middle pair of
// random work items, always including the first and the last item), plus a "was written" check of every output word.
//   gu:   hidden vector per sorted pair, act32 validity (same rule as the decode kernel's test: |q d - h| <= d/2 + propagated tolerance)
//   down: the unweighted dot product per (token, slot), |got - ref| <= 2e-5 * sum |terms| + 1e-30
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/pf_moe_host.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

struct GuPC {
  uint64_t w0, w1, items, ctrl, pair, xq, xd, xs, hq, hd, hs;
};
struct DownPC {
  uint64_t w0, items, ctrl, pair, hq, hd, hs, out_pair;
};

constexpr uint32_t kRows = 512, kKgu = 2048, kRowsDown = 2048, kKdown = 512;

struct Case {
  const iq::TypeInfo* ti = nullptr;
  uint32_t T = 0, tn = 0, nexp = 0;
  bool down = false;
  std::vector<uint8_t> w0, w1;            // GGUF bytes of the stored experts (gu: gate, up; down: down in w0)
  iq::ActCols act;                        // gu: [T][2048]; down: [P][512] (sorted pair order)
  std::shared_ptr<pfmoe::Route> route;
  std::shared_ptr<pfmoe::Sorted> sorted;
  std::vector<uint32_t> inv;              // token * 8 + slot -> sorted pair index
  std::vector<uint32_t> sample;           // sorted pair indices to verify
  std::string label;
};

double silu(double g) { return g / (1.0 + std::exp(-g)); }

// the pairs to verify
std::vector<uint32_t> pick_sample(const pfmoe::Sorted& s, Rng& rng) {
  std::set<uint32_t> out;
  if (s.P <= 256) {
    for (uint32_t p = 0; p < s.P; ++p) out.insert(p);
    return {out.begin(), out.end()};
  }
  auto add_item = [&](uint32_t i) {
    const uint32_t p0 = s.items[i * 4 + 1], n = s.items[i * 4 + 2];
    out.insert(p0);
    out.insert(p0 + n - 1);
    out.insert(p0 + n / 2);
  };
  add_item(0);
  add_item(s.n_items - 1);
  for (int k = 0; k < 12; ++k) add_item(rng.below(s.n_items));
  for (int k = 0; k < 8; ++k) out.insert(rng.below(s.P));
  return {out.begin(), out.end()};
}

std::shared_ptr<Case> make_case(const GenCtx& c, bool down, int ft) {
  auto cs = std::make_shared<Case>();
  const int tid = static_cast<int>(c.variant.get("t"));
  cs->ti = &iq::info(tid);
  cs->T = c.shape.u32("T");
  cs->tn = c.variant.u32("tn");
  cs->down = down;
  const int layer = static_cast<int>(c.shape.get("layer", -1));
  const bool adv = c.kind == "adversarial";
  uint32_t nexp = c.shape.u32("nexp");
  const bool oracle = c.shape.get("oracle", 0) == 1;   // real recorded activations and router logits (llama.cpp oracle dump acts/short24)
  std::vector<float> logits;
  std::vector<float> xin;
  std::vector<int> uni;                                // oracle: the distinct real experts the 6 recorded positions select, stored as experts 0..U-1
  std::vector<float> oracle_swiglu;                    // oracle: [6][8][512] hidden activations in the oracle's slot order (down test input)
  const iq::TypeInfo& ti = *cs->ti;
  const size_t blocks_per_expert = size_t(kRows) * kKgu / 256;   // = 4096 blocks for both gate/up and down (2048 x 512 = 512 x 2048 weights)
  std::string wlabel;
  if (layer < 0) {
    wlabel = "synthetic weights";
    cs->nexp = nexp;
    cs->w0.resize(blocks_per_expert * nexp * ti.block_bytes);
    iq::random_blocks(ti, c.rng, cs->w0.data(), blocks_per_expert * nexp, adv);
    if (!down) {
      cs->w1.resize(cs->w0.size());
      iq::random_blocks(ti, c.rng, cs->w1.data(), blocks_per_expert * nexp, adv);
    }
  } else {
    if (!have_model()) fail("pf_moe: real-data case needs RUE_MODEL");
    const std::string n0 = strf(down ? "blk.%d.ffn_down_exps.weight" : "blk.%d.ffn_gate_exps.weight", layer);
    const gguf::Tensor& t0 = model_file().get(n0);
    if (t0.type != ti.type) fail("pf_moe: %s has type %s, the variant is %s", n0.c_str(), gguf::type_name(t0.type), ti.name);
    const uint64_t rows = down ? kRowsDown : kRows;
    if (oracle) {
      if (oracle_root().empty()) fail("pf_moe: oracle case needs RUE_ORACLE");
      OracleSet set(oracle_root() + "/acts/short24");
      const int pos6[6] = {0, 1, 2, 3, 7, 23};
      logits.assign(size_t(6) * 256, -1000.0f);
      xin.assign(size_t(6) * kKgu, 0.0f);
      oracle_swiglu.assign(size_t(6) * 8 * 512, 0.0f);
      for (int cc = 0; cc < 6; ++cc) {
        std::vector<float> m = set.load_f32(set.get(pos6[cc], strf("hc_mixed-%d", layer), 1));
        std::copy(m.begin(), m.end(), xin.begin() + size_t(cc) * kKgu);
        std::vector<float> lg = set.load_f32(set.get(pos6[cc], strf("ffn_moe_logits-%d", layer)));
        std::vector<int32_t> top = set.load_i32(set.get(pos6[cc], strf("ffn_moe_topk-%d", layer)));
        std::vector<float> sw = set.load_f32(set.get(pos6[cc], strf("ffn_moe_swiglu-%d", layer)));
        for (int j = 0; j < 8; ++j) {
          auto it = std::find(uni.begin(), uni.end(), top[j]);
          const size_t slot = it == uni.end() ? (uni.push_back(top[j]), uni.size() - 1) : size_t(it - uni.begin());
          logits[size_t(cc) * 256 + slot] = lg[top[j]];
        }
        std::copy(sw.begin(), sw.end(), oracle_swiglu.begin() + size_t(cc) * 8 * 512);
      }
      nexp = static_cast<uint32_t>(uni.size());
      cs->T = 6;
      for (int u : uni) {
        auto g = iq::real_rows(n0, uint64_t(u) * rows, rows);
        cs->w0.insert(cs->w0.end(), g.begin(), g.end());
        if (!down) {
          auto up = iq::real_rows(strf("blk.%d.ffn_up_exps.weight", layer), uint64_t(u) * rows, rows);
          cs->w1.insert(cs->w1.end(), up.begin(), up.end());
        }
      }
      wlabel = strf("real layer %d weights of %u experts + recorded activations of 6 positions", layer, nexp);
    } else {
      wlabel = strf("real layer %d weights", layer);
      cs->w0 = iq::real_rows(n0, 0, rows * nexp);
      if (!down) cs->w1 = iq::real_rows(strf("blk.%d.ffn_up_exps.weight", layer), 0, rows * nexp);
    }
    cs->nexp = nexp;
  }
  // routing: the experts 0..nexp-1 only; skew (hot experts) as in a real prompt, or uniform when sigma = 0
  const double sigma = static_cast<double>(c.shape.get("skew", 9)) / 10.0;
  const uint32_t T = cs->T;
  if (!oracle) logits = pfmoe::skew_logits(c.rng, T, sigma, 777 + T, nexp);
  if (c.kind == "hot" && !oracle)   // all tokens on the same experts
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t e = 0; e < 256; ++e) logits[size_t(t) * 256 + e] = e < nexp ? static_cast<float>((e * 37 + 11) % 256) * 0.01f + static_cast<float>(c.rng.normal() * 1e-3) : -1000.0f;
  cs->route = std::make_shared<pfmoe::Route>(pfmoe::route_all(logits.data(), T));
  cs->sorted = std::make_shared<pfmoe::Sorted>(pfmoe::sort_cpu(*cs->route, T, cs->tn));
  const pfmoe::Sorted& s = *cs->sorted;
  cs->inv.assign(size_t(T) * 8, 0);
  for (uint32_t p = 0; p < s.P; ++p) cs->inv[s.pair[p]] = p;
  const size_t ncols = down ? s.P : T;
  const size_t K = down ? kKdown : kKgu;
  if (oracle && down) {   // the hidden activation of pair (token, slot) = the oracle's SwiGLU output of that position and slot
    xin.assign(ncols * K, 0.0f);
    for (uint32_t p = 0; p < s.P; ++p) {
      const uint32_t t = s.pair[p] >> 3, sl = s.pair[p] & 7;
      std::copy(oracle_swiglu.begin() + (size_t(t) * 8 + sl) * 512, oracle_swiglu.begin() + (size_t(t) * 8 + sl + 1) * 512, xin.begin() + size_t(p) * 512);
    }
  } else if (!oracle) {
    xin.resize(ncols * K);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = static_cast<float>(c.rng.normal() * (adv ? (i % 97 == 0 ? 30.0 : 0.05) : 1.0));
    if (adv)
      for (size_t col = 0; col < ncols; col += 7) std::memset(&xin[col * K + 64], 0, 32 * 4);   // a zero act32 block
  }
  cs->act = iq::pack_cols(xin, K, ncols);
  cs->sample = pick_sample(s, c.rng);
  cs->label = strf("%s (%s), T=%u, %u experts stored, %u pairs, %u items (tn %u)", ft >= 0 ? "real" : "synthetic", wlabel.c_str(), T, nexp, s.P, s.n_items, cs->tn);
  (void)ft;
  return cs;
}

BufferSpec buf(const char* n, Role r, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = n;
  b.role = r;
  b.bytes = bytes;
  b.init = std::move(init);
  return b;
}

// the shared inputs: items, ctrl, pair
void add_book_bufs(Problem& p, const Case& cs) {
  const pfmoe::Sorted& s = *cs.sorted;
  const uint32_t nmax = pfmoe::max_items(cs.T, cs.tn);
  std::vector<uint8_t> items(size_t(nmax) * 16, 0);
  std::memcpy(items.data(), s.items.data(), s.items.size() * 4);
  uint32_t ctrl[4] = {s.n_items, s.P, 0, 0};
  p.bufs.push_back(buf("items", Role::Input, items.size(), items));
  p.bufs.push_back(buf("ctrl", Role::Input, 16, iq::bytes_of(ctrl, 16)));
  p.bufs.push_back(buf("pair", Role::Input, size_t(s.P) * 4, iq::bytes_of(s.pair)));
}

// bytes of weights the experts with at least one pair occupy (per tensor): 1024 tiles per expert
uint64_t used_bytes(const Case& cs) {
  uint32_t used = 0;
  for (uint32_t e = 0; e < 256; ++e) used += cs.sorted->count[e] > 0;
  return uint64_t(used) * 1024 * cs.ti->tile_bytes;
}

std::string pairs_note(const Case& cs) {
  const pfmoe::Sorted& s = *cs.sorted;
  uint32_t mn = ~0u, mx = 0, used = 0;
  for (uint32_t e = 0; e < 256; ++e) {
    if (!s.count[e]) continue;
    mn = std::min(mn, s.count[e]);
    mx = std::max(mx, s.count[e]);
    ++used;
  }
  uint64_t padded = 0;
  for (uint32_t i = 0; i < s.n_items; ++i) padded += (s.items[i * 4 + 2] + 15) / 16 * 16;
  return strf("%u experts used, pairs/expert min %u max %u mean %.1f, %u items, 16-token tile fill %.0f %%", used, mn, mx, used ? double(s.P) / used : 0.0, s.n_items, 100.0 * s.P / double(padded));
}

// ---- gate/up ----------------------------------------------------------------------------------------------------------------------------
Problem build_gu(const GenCtx& c, int ft) {
  auto cs = make_case(c, false, ft);
  const iq::TypeInfo& ti = *cs->ti;
  const pfmoe::Sorted& s = *cs->sorted;
  const uint32_t T = cs->T, tn = cs->tn;
  Problem p;
  const std::vector<uint8_t> g0 = iq::to_gpu(ti, cs->w0.data(), cs->w0.size() / ti.block_bytes);
  const std::vector<uint8_t> g1 = iq::to_gpu(ti, cs->w1.data(), cs->w1.size() / ti.block_bytes);
  p.bufs.push_back(buf("gate", Role::Weights, g0.size(), g0));          // 0
  p.bufs.push_back(buf("up", Role::Weights, g1.size(), g1));            // 1
  add_book_bufs(p, *cs);                                                 // 2 items, 3 ctrl, 4 pair
  p.bufs.push_back(buf("xq", Role::Input, cs->act.q.size(), iq::bytes_of(cs->act.q)));      // 5
  p.bufs.push_back(buf("xd", Role::Input, cs->act.d.size() * 4, iq::bytes_of(cs->act.d)));  // 6
  p.bufs.push_back(buf("xs", Role::Input, cs->act.s.size() * 4, iq::bytes_of(cs->act.s)));  // 7
  p.bufs.push_back(buf("hq", Role::Output, size_t(s.P) * 512));         // 8
  p.bufs.push_back(buf("hd", Role::Output, size_t(s.P) * 16 * 4));      // 9
  p.bufs.push_back(buf("hs", Role::Output, size_t(s.P) * 32 * 4));      // 10
  const uint32_t gy = pfmoe::max_items(T, tn);
  const uint32_t gx = (c.variant.get("v") == 3 || c.variant.get("v") == 6) ? 8 : 16;      // v3: 64 hidden rows per workgroup
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(GuPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10]}, gx, gy)};
  };
  p.weight_bytes = 2 * used_bytes(*cs);
  p.note = cs->label + ", " + pairs_note(*cs) + strf(", %.2f GMAC, %.1f MB of weights", double(s.P) * 1024 * 2048 / 1e9, p.weight_bytes / 1e6);
  p.reference = [](const Blobs&, unsigned, Reference&) {};
  p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
    (void)host;
    const int8_t* hq = reinterpret_cast<const int8_t*>(got[8].data());
    const float* hd = reinterpret_cast<const float*>(got[9].data());
    const int32_t* hs = reinterpret_cast<const int32_t*>(got[10].data());
    const uint32_t* hdw = reinterpret_cast<const uint32_t*>(got[9].data());
    for (size_t i = 0; i < size_t(s.P) * 16; ++i)
      if (hdw[i] == 0xCDCDCDCDu) return strf("hidden block %zu of pair %zu was not written", i % 16, i / 16);
    const uint64_t expert_bytes = uint64_t(kRows) * kKgu / 256 * ti.block_bytes;
    std::map<uint32_t, std::vector<float>> dqg, dqu;
    auto dq_of = [&](std::map<uint32_t, std::vector<float>>& m, const std::vector<uint8_t>& gg, uint32_t e) -> const std::vector<float>& {
      auto it = m.find(e);
      if (it != m.end()) return it->second;
      std::vector<float>& v = m[e];
      v.resize(size_t(kRows) * kKgu);
      quant::dequantize(ti.type, gg.data() + size_t(e) * expert_bytes, v.data(), v.size());
      return v;
    };
    for (uint32_t pi : cs->sample) {
      const uint32_t t = s.pair[pi] >> 3, slot = s.pair[pi] & 7, e = cs->route->id[size_t(t) * 8 + slot];
      const std::vector<float>& G = dq_of(dqg, cs->w0, e);
      const std::vector<float>& U = dq_of(dqu, cs->w1, e);
      std::vector<double> h(kRows), tol(kRows);
      for (uint32_t r = 0; r < kRows; ++r) {
        double gs = 0, us = 0, ga = 0, ua = 0;
        const float* gp = &G[size_t(r) * kKgu];
        const float* up = &U[size_t(r) * kKgu];
        const float* xp = &cs->act.deq[size_t(t) * kKgu];
        for (uint32_t k = 0; k < kKgu; ++k) {
          const double xg = double(gp[k]) * double(xp[k]), xu = double(up[k]) * double(xp[k]);
          gs += xg;
          us += xu;
          ga += std::fabs(xg);
          ua += std::fabs(xu);
        }
        h[r] = silu(gs) * us;
        tol[r] = 1.1 * std::fabs(us) * 2e-5 * ga + std::fabs(silu(gs)) * 2e-5 * ua + 1e-30;
      }
      for (uint32_t b = 0; b < 16; ++b) {
        const size_t fb = size_t(pi) * 16 + b;
        double M = 0, tmax = 0;
        for (int i = 0; i < 32; ++i) {
          M = std::max(M, std::fabs(h[b * 32 + i]));
          tmax = std::max(tmax, tol[b * 32 + i]);
        }
        const double d = hd[fb];
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += hq[fb * 32 + i];
        if (hs[2 * fb] != s0 || hs[2 * fb + 1] != s1) return strf("pair %u (token %u slot %u expert %u) block %u: half sums do not match q", pi, t, slot, e, b);
        if (M < 1e-30) {
          if (d != 0.0 && std::fabs(d) > tmax / 127 + 1e-30) return strf("pair %u block %u: reference block is zero but d = %.9g", pi, b, d);
          continue;
        }
        if (std::fabs(d - M / 127.0) > tmax / 127.0 + 3e-7 * M)
          return strf("pair %u (token %u slot %u expert %u) block %u: d = %.9g, expected %.9g (tol %.3g)", pi, t, slot, e, b, d, M / 127.0, tmax / 127.0);
        for (int i = 0; i < 32; ++i) {
          const double v = double(hq[fb * 32 + i]) * d;
          if (std::fabs(v - h[b * 32 + i]) > 0.5 * d + tol[b * 32 + i] + 1e-6 * std::fabs(h[b * 32 + i]) + 1e-30)
            return strf("pair %u (token %u slot %u expert %u) hidden row %u: dequantised %.9g, reference %.9g (d %.6g, tol %.3g)", pi, t, slot, e, b * 32 + i, v, h[b * 32 + i], d, tol[b * 32 + i]);
        }
      }
    }
    return "";
  };
  return p;
}

// ---- down -------------------------------------------------------------------------------------------------------------------------------
Problem build_down(const GenCtx& c, int ft) {
  auto cs = make_case(c, true, ft);
  const iq::TypeInfo& ti = *cs->ti;
  const pfmoe::Sorted& s = *cs->sorted;
  const uint32_t T = cs->T, tn = cs->tn;
  Problem p;
  const std::vector<uint8_t> g0 = iq::to_gpu(ti, cs->w0.data(), cs->w0.size() / ti.block_bytes);
  p.bufs.push_back(buf("down", Role::Weights, g0.size(), g0));          // 0
  add_book_bufs(p, *cs);                                                 // 1 items, 2 ctrl, 3 pair
  p.bufs.push_back(buf("hq", Role::Input, cs->act.q.size(), iq::bytes_of(cs->act.q)));      // 4
  p.bufs.push_back(buf("hd", Role::Input, cs->act.d.size() * 4, iq::bytes_of(cs->act.d)));  // 5
  p.bufs.push_back(buf("hs", Role::Input, cs->act.s.size() * 4, iq::bytes_of(cs->act.s)));  // 6
  p.bufs.push_back(buf("out_pair", Role::Output, size_t(T) * 8 * 2048 * 4));                // 7
  const uint32_t gy = pfmoe::max_items(T, tn);
  const uint32_t gx = (c.variant.get("v") == 3 || c.variant.get("v") == 6) ? 16 : 32;     // v3: 128 output rows per workgroup
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(DownPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]}, gx, gy)};
  };
  p.weight_bytes = used_bytes(*cs);
  p.note = cs->label + ", " + pairs_note(*cs) + strf(", %.2f GMAC, %.1f MB of weights", double(s.P) * 2048 * 512 / 1e9, p.weight_bytes / 1e6);
  p.reference = [](const Blobs&, unsigned, Reference&) {};
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    const float* out = reinterpret_cast<const float*>(got[7].data());
    const uint32_t* outw = reinterpret_cast<const uint32_t*>(got[7].data());
    for (size_t row = 0; row < size_t(T) * 8; ++row)
      if (outw[row * 2048] == 0xCDCDCDCDu || outw[row * 2048 + 2047] == 0xCDCDCDCDu) return strf("pair row (token %zu, slot %zu) was not written", row / 8, row % 8);
    const uint64_t expert_bytes = uint64_t(kRowsDown) * kKdown / 256 * ti.block_bytes;
    std::map<uint32_t, std::vector<float>> dq;
    for (uint32_t pi : cs->sample) {
      const uint32_t pf = s.pair[pi], e = cs->route->id[pf];
      auto it = dq.find(e);
      if (it == dq.end()) {
        std::vector<float>& v = dq[e];
        v.resize(size_t(kRowsDown) * kKdown);
        quant::dequantize(ti.type, cs->w0.data() + size_t(e) * expert_bytes, v.data(), v.size());
        it = dq.find(e);
      }
      const std::vector<float>& W = it->second;
      for (uint32_t r = 0; r < kRowsDown; ++r) {
        double y = 0, ya = 0;
        for (uint32_t k = 0; k < kKdown; ++k) {
          const double v = double(W[size_t(r) * kKdown + k]) * double(cs->act.deq[size_t(pi) * kKdown + k]);
          y += v;
          ya += std::fabs(v);
        }
        const double got_v = out[size_t(pf) * 2048 + r];
        if (!(std::fabs(got_v - y) <= 2e-5 * ya + 1e-30))
          return strf("pair %u (token %u slot %u expert %u) row %u: got %.9g, reference %.9g (tol %.3g)", pi, pf >> 3, pf & 7, e, r, got_v, y, 2e-5 * ya);
      }
    }
    return "";
  };
  return p;
}

void define_common(KernelDef& k, bool down, int ft) {
  k.spec_axis("wg", 0, {64, 128, 256}, 128);           // = max(64, 2 * tn)
  k.spec_axis("tn", 1, {16, 32, 64, 128, 192, 256}, 64);    // pairs per work item (= grp of pf_moe_book); 192 / 256: v2 only
  k.shader = down ? "pf_moe_down" : "pf_moe_gu";
  k.shader_axis("f", {0, 1, 2, 3, 4, 5, 6}, 1);                // form: 0 packed 8-bit dot products, 1 int8 matrix cores, 2 f16 matrix cores (exact B-form), 3 CONTROL decode + LDS only, 4 CONTROL A: int8 matrix cores without epilogue
  if (ft < 0) k.shader_axis("t", {0, 1, 2, 3, 4, 5, 6}, 0);
  else k.shader_axis("t", {ft}, ft);
  // 1: chunks of 4 sub-blocks (LDS 2x) instead of 2 (experiment; the v1 modules are built for types 0 and 1 only,
  // so a registration fixed to another type must not offer the value)
  // v2: the second generation of form 1 (types 0..5): uniform control flow, unconditional loads, TN = 128 down kernel
  // v2 controls (PF_CTRL = v - 10: masks 0..15 and 16 / 32 / 48 / 31 / 63), types 0 / 1 only
  const std::vector<int64_t> ctl = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 42, 58, 41, 73, 74};
  if (ft > 5) k.shader_axis("v", {0}, 0);
  else if (ft > 1) { std::vector<int64_t> a = {0, 2, 3, 5, 6}; if (ft == 2 || ft == 5) a.push_back(8); if (down) { a.push_back(4); a.push_back(7); } k.shader_axis("v", a, 0); }
  else { std::vector<int64_t> a = {0, 1, 2, 3, 5, 6, 8}; if (down) { a.push_back(4); a.push_back(7); } a.insert(a.end(), ctl.begin(), ctl.end()); k.shader_axis("v", a, 0); }
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "hot"};
  k.valid = [down](const Params& v, const Params& s) {
    const uint32_t tn = v.u32("tn"), wg = v.u32("wg");
    if ((v.get("v") == 4 || v.get("v") == 7) && (tn != 64 || wg != 128)) return false;      // v4 / v7 = v2 / v5 DOWN with vector stores (128 threads, 64 pairs)
    if (v.get("v") == 3 || v.get("v") == 6) {      // v3 / v6 = v2 / v5 with 128 weight rows per workgroup: 256 threads, 64 pairs per item
      if (tn != 64 || wg != 256) return false;
    } else if (v.get("v") >= 2) {      // v2 (and its controls): 64 / 128 threads for 16-32 / 64 pairs per item (larger items measured slower, not built)
      if (tn > 64 || wg != (tn <= 32 ? 64u : 128u)) return false;
    } else {
      if (tn > 128) return false;
      if (wg != std::max(64u, 2 * tn)) return false;
    }
    if (tn == 128 && down && v.get("f") != 0 && v.get("f") != 3 && v.get("v") != 2) return false;     // the v0 matrix-core down kernel needs 4 weight tiles over at most 4 waves
    if ((v.get("f") >= 3) && env_str("RUE_PF_CONTROL") != "1") return false;       // the control computes zeros: bench only
    if (v.get("v") >= 2 && (v.get("f") != 1 || v.get("t") > 5)) return false;                      // v2 = form 1, types 0..5
    if (v.get("v") == 8 && v.get("t") != 0 && v.get("t") != 1 && v.get("t") != 2 && v.get("t") != 5) return false;   // v8: IQ3_S, IQ4_XS, IQ3_XXS, IQ2_XXS
    if (v.get("v") >= 10 && (v.get("t") > 1 || env_str("RUE_PF_CONTROL") != "1")) return false;   // v2 controls: bench only, types 0 / 1
    if (v.get("v") == 1 && (v.get("t") > 1 || v.get("f") == 2 || tn == 128)) return false;   // v1 needs 2x the LDS: with f16 operands it exceeds 64 KB (and crashed the RADV compiler: division by zero in aco::get_addr_regs_from_waves)
    if (v.get("f") == 2 && v.get("t") == 1) return false;                         // IQ4_XS: q * isc needs 12 bits, not exact in f16
    const int layer = static_cast<int>(s.get("layer", -1));
    if (layer < 0) return true;
    return (down ? iq::type_down(layer) : iq::type_gate_up(layer)) == static_cast<int>(v.get("t"));
  };
}
}  // namespace

static void def_gu(KernelDef& k, int ft) {
  k.doc = "prompt reading: routed-expert gate/up + SwiGLU + act32 for grouped work items (i-quants, LTL), packed 8-bit dot products";
  define_common(k, false, ft);
  if (ft < 0)
    k.parity_shapes = {Params{{"T", 1}, {"nexp", 8}, {"layer", -1}}, Params{{"T", 5}, {"nexp", 8}, {"layer", -1}}, Params{{"T", 37}, {"nexp", 16}, {"layer", -1}},
                       Params{{"T", 130}, {"nexp", 24}, {"layer", -1}}, Params{{"T", 70}, {"nexp", 8}, {"layer", -1}}};
  else if (have_model())
    for (int layer : {5, 6, 8, 11, 4, 22, 0, 2, 3, 1})
      if (iq::type_gate_up(layer) == ft) {
        k.parity_shapes.push_back(Params{{"T", 70}, {"nexp", 24}, {"layer", layer}});
        if (!oracle_root().empty()) k.parity_shapes.push_back(Params{{"T", 6}, {"nexp", 0}, {"layer", layer}, {"oracle", 1}});
      }
  if (k.parity_shapes.empty()) k.parity_shapes = {Params{{"T", 5}, {"nexp", 8}, {"layer", -1}}};
  k.bench_shapes = {Params{{"T", 2048}, {"nexp", 256}, {"layer", -1}}, Params{{"T", 512}, {"nexp", 256}, {"layer", -1}}, Params{{"T", 4096}, {"nexp", 256}, {"layer", -1}}};
  k.generate = [ft](const GenCtx& c) { return build_gu(c, ft); };
}
static void def_down(KernelDef& k, int ft) {
  k.doc = "prompt reading: routed-expert down projection for grouped work items (i-quants, LTL), packed 8-bit dot products, unweighted pair rows";
  define_common(k, true, ft);
  if (ft < 0)
    k.parity_shapes = {Params{{"T", 1}, {"nexp", 8}, {"layer", -1}}, Params{{"T", 5}, {"nexp", 8}, {"layer", -1}}, Params{{"T", 37}, {"nexp", 16}, {"layer", -1}},
                       Params{{"T", 130}, {"nexp", 24}, {"layer", -1}}, Params{{"T", 70}, {"nexp", 8}, {"layer", -1}}};
  else if (have_model())
    for (int layer : {8, 20, 33, 5, 0, 35, 2})
      if (iq::type_down(layer) == ft) {
        k.parity_shapes.push_back(Params{{"T", 70}, {"nexp", 24}, {"layer", layer}});
        if (!oracle_root().empty()) k.parity_shapes.push_back(Params{{"T", 6}, {"nexp", 0}, {"layer", layer}, {"oracle", 1}});
      }
  if (k.parity_shapes.empty()) k.parity_shapes = {Params{{"T", 5}, {"nexp", 8}, {"layer", -1}}};
  k.bench_shapes = {Params{{"T", 2048}, {"nexp", 256}, {"layer", -1}}, Params{{"T", 512}, {"nexp", 256}, {"layer", -1}}, Params{{"T", 4096}, {"nexp", 256}, {"layer", -1}}};
  k.generate = [ft](const GenCtx& c) { return build_down(c, ft); };
}

RUE_KERNEL(pf_moe_gu) { def_gu(k, -1); }
RUE_KERNEL(pf_moe_down) { def_down(k, -1); }
template <int T>
static void gu_real(KernelDef& k) { def_gu(k, T); }
template <int T>
static void down_real(KernelDef& k) { def_down(k, T); }
static Registrar r_gu_0("pf_moe_gu_real_iq3s", gu_real<0>), r_gu_2("pf_moe_gu_real_iq3xxs", gu_real<2>), r_gu_3("pf_moe_gu_real_iq2s", gu_real<3>),
    r_gu_4("pf_moe_gu_real_iq2xs", gu_real<4>), r_gu_5("pf_moe_gu_real_iq2xxs", gu_real<5>), r_gu_6("pf_moe_gu_real_iq1m", gu_real<6>);
static Registrar r_dn_0("pf_moe_down_real_iq3s", down_real<0>), r_dn_1("pf_moe_down_real_iq4xs", down_real<1>), r_dn_2("pf_moe_down_real_iq3xxs", down_real<2>),
    r_dn_3("pf_moe_down_real_iq2s", down_real<3>);
