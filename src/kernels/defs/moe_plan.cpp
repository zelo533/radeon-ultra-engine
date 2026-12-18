// moe_plan: the routing of a verification window, computed once per layer (glsl/moe_plan.comp, include/moe_plan.glsl): top-8 of every column's 256 router logits (ties to the lowest index),
// the softmax weights, and the plan that moe_gu (spec PLAN = 1) and moe_down (spec WIN = 3) read: one entry per distinct expert (moe_plan_ref.hpp).
// CPU reference: stable sort of the logits (the same order as the kernel's selection rounds), the weights in double. Every output word is compared: ids and plan exactly, the
// weights within 5e-6 relative (float exp against double).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

#include "kernels/defs/moe_plan_ref.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t logits, ids, wts, plan;
};

void ref_route(const float* lg, uint32_t ids[8], float w[8]) {
  std::vector<uint32_t> idx(256);
  std::iota(idx.begin(), idx.end(), 0u);
  std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
  double e[8], sum = 0;
  for (int j = 0; j < 8; ++j) {
    ids[j] = idx[j];
    e[j] = std::exp(static_cast<double>(lg[idx[j]]) - static_cast<double>(lg[idx[0]]));
    sum += e[j];
  }
  for (int j = 0; j < 8; ++j) w[j] = static_cast<float>(e[j] / sum);
}

std::vector<uint8_t> to_bytes(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  return std::vector<uint8_t>(b, b + n);
}
}  // namespace

RUE_KERNEL(moe_plan) {
  k.doc = "routing of a verification window: top-8 and weights of every column, the first-occurrence plan for moe_gu (PLAN = 1); one workgroup";
  k.spec_axis("wg", 0, {128, 256, 512}, 128);   // waves share the columns
  k.spec_axis("cols", 1, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "special", "rowexact"};   // adversarial: logits with many ties (lowest index wins); rowexact: every column = column 0 (all experts shared)
  k.parity_shapes = {Params{{"seed", 0}}, Params{{"seed", 1}}};
  k.bench_shapes = {Params{{"seed", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols");
    const bool adv = c.kind == "adversarial", same = c.kind == "rowexact";
    std::vector<float> lg(size_t(cols) * 256, 0.0f);   // column stride 1,024 bytes = 256 floats: the layout of the router stage
    for (uint32_t cc = 0; cc < cols; ++cc)
      for (uint32_t e = 0; e < 256; ++e) lg[size_t(cc) * 256 + e] = adv ? static_cast<float>(c.rng.below(4)) : static_cast<float>(c.rng.normal() * 2.0);
    if (c.kind == "special")   // infinities, signed zeros (equal), denormals, negative values only, all equal
      for (uint32_t cc = 0; cc < cols; ++cc)
        for (uint32_t e = 0; e < 256; ++e) {
          const uint32_t q = c.rng.below(16);
          float& v = lg[size_t(cc) * 256 + e];
          const float inf = std::numeric_limits<float>::infinity();
          if (cc % 4 == 0) v = q < 4 ? -inf : q < 8 ? 0.0f : q < 12 ? -0.0f : -v * v;
          else if (cc % 4 == 1) v = -std::fabs(v) - 1.0f;
          else if (cc % 4 == 2) v = -3.25f;
          else v = e % 50 == 7 ? v : -inf;
        }
    if (same)
      for (uint32_t cc = 1; cc < cols; ++cc) std::copy(lg.begin(), lg.begin() + 256, lg.begin() + size_t(cc) * 256);
    else if (!adv && cols > 1 && c.kind != "special")   // overlapping routing like real windows: every column shares some of the experts of its neighbour
      for (uint32_t cc = 1; cc < cols; ++cc)
        for (uint32_t e = 0; e < 256; ++e)
          if (c.rng.below(2) == 0) lg[size_t(cc) * 256 + e] = lg[size_t(cc - 1) * 256 + e] + static_cast<float>(c.rng.normal() * 0.3);
    Problem p;
    p.bufs.push_back(BufferSpec{"logits", Role::Input, lg.size() * 4, to_bytes(lg.data(), lg.size() * 4)});
    p.bufs.push_back(BufferSpec{"ids", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"wts", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"plan", Role::Output, size_t(cols) * 8 * 16, {}});
    p.checks = {Check{1, Elem::U32, 0, 0}, Check{2, Elem::F32, 1e-30, 5e-6}, Check{3, Elem::U32, 0, 0}};
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3]}, 1)}; };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> ids(size_t(cols) * 8);
      std::vector<float> w(size_t(cols) * 8);
      for (uint32_t cc = 0; cc < cols; ++cc) ref_route(&lg[size_t(cc) * 256], &ids[size_t(cc) * 8], &w[size_t(cc) * 8]);
      const std::vector<uint32_t> pl = ref_window_plan(ids, cols);
      out.expected[1] = to_bytes(ids.data(), ids.size() * 4);
      out.expected[2] = to_bytes(w.data(), w.size() * 4);
      out.expected[3] = to_bytes(pl.data(), pl.size() * 4);
    };
    p.note = strf("%u columns", cols);
    return p;
  };
}

// The router stage of a window: mv_f with PLAN = 1, the BF16 router (256 rows) and the shared gate row as one dispatch; the LAST workgroup to finish makes the routing plan from the logits of all
// the others. Checked against the CPU plan of the logits the kernel itself wrote (their arithmetic is the parity test of mv_f), so a workgroup that read another one's rows too early shows.
RUE_KERNEL(router_plan) {
  k.doc = "router product of a verification window whose last workgroup computes the routing plan (mv_f PLAN = 1)";
  k.shader = "mv_f";
  k.spec_axis("wg", 0, {128}, 128);
  k.spec_axis("lpr", 1, {128}, 128);
  k.spec_axis("type", 2, {0}, 0);
  k.spec_axis("cols", 3, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 2);
  k.spec_axis("unr", 4, {1}, 1);
  k.spec_axis("nmat", 6, {2}, 2);
  k.spec_axis("sg", 8, {32}, 32);
  k.spec_axis("plan", 9, {1}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "rowexact"};
  k.parity_shapes = {Params{{"seed", 0}}, Params{{"seed", 1}}, Params{{"seed", 2}}};
  k.bench_shapes = {Params{{"seed", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols"), K = 2048, rows = 257;
    std::vector<uint16_t> w(size_t(rows) * K);
    for (auto& v : w) {
      const float f = static_cast<float>(c.rng.normal() * 0.05);
      uint32_t b;
      std::memcpy(&b, &f, 4);
      v = static_cast<uint16_t>(b >> 16);
    }
    std::vector<float> x(size_t(cols) * K);
    for (auto& v : x) v = static_cast<float>(c.rng.normal());
    if (c.kind == "rowexact")
      for (uint32_t cc = 1; cc < cols; ++cc) std::copy(x.begin(), x.begin() + K, x.begin() + size_t(cc) * K);
    Problem p;
    p.bufs.push_back(BufferSpec{"w", Role::Weights, w.size() * 2, to_bytes(w.data(), w.size() * 2)});
    p.bufs.push_back(BufferSpec{"x", Role::Input, x.size() * 4, to_bytes(x.data(), x.size() * 4)});
    p.bufs.push_back(BufferSpec{"logits", Role::Output, size_t(cols) * 1024, {}});
    p.bufs.push_back(BufferSpec{"sg", Role::Output, size_t(cols) * 1024, {}});
    p.bufs.push_back(BufferSpec{"ids", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"wts", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"plan", Role::Output, size_t(cols) * 8 * 16, {}});
    p.bufs.push_back(BufferSpec{"ctr", Role::Input, 16, std::vector<uint8_t>(16, 0)});   // counts the finished workgroups; the last one resets it
    p.checks = {};
    p.weight_bytes = w.size() * 2;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      mvh::PcF pc{};
      pc.x = a[1];
      pc.nunits = K / 8;
      pc.row_bytes = K * 2;
      pc.ystride = 1024;
      pc.x_cs = K * 4;
      for (auto& m : pc.m) m = mvh::MatDesc{0, 0, ~0u, 0};
      pc.m[0] = mvh::MatDesc{a[0], a[2], 0, 256};
      pc.m[1] = mvh::MatDesc{a[0] + 256ull * K * 2, a[3], 256, 1};
      pc.m[5] = mvh::MatDesc{a[4], a[5], ~0u, 0};
      pc.m[6] = mvh::MatDesc{a[6], a[7], ~0u, 0};
      return std::vector<Launch>{Launch::make(pc, rows)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* lg = reinterpret_cast<const float*>(got[2].data());
      std::vector<uint32_t> ids(size_t(cols) * 8);
      std::vector<float> wv(size_t(cols) * 8);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        double mx = 0;
        for (uint32_t e = 0; e < 256; ++e) {
          double s = 0;
          for (uint32_t i = 0; i < K; ++i) {
            const uint32_t b = uint32_t(w[size_t(e) * K + i]) << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += double(f) * double(x[size_t(cc) * K + i]);
          }
          mx = std::max(mx, std::fabs(s - double(lg[size_t(cc) * 256 + e])));
        }
        if (mx > 1e-4) return strf("column %u: a logit is off by %.3g", cc, mx);
        ref_route(lg + size_t(cc) * 256, &ids[size_t(cc) * 8], &wv[size_t(cc) * 8]);
      }
      const std::vector<uint32_t> pl = ref_window_plan(ids, cols);
      if (std::memcmp(got[4].data(), ids.data(), ids.size() * 4) != 0) return "the expert ids are not the top-8 of the logits";
      if (std::memcmp(got[6].data(), pl.data(), pl.size() * 4) != 0) return "the plan differs from the CPU plan";
      const float* gw = reinterpret_cast<const float*>(got[5].data());
      for (size_t i = 0; i < wv.size(); ++i)
        if (std::fabs(gw[i] - wv[i]) > 5e-6f * wv[i] + 1e-30f) return strf("weight %zu: %.9g, expected %.9g", i, double(gw[i]), double(wv[i]));
      return "";
    };
    p.note = strf("%u columns", cols);
    return p;
  };
}
