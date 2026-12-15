// top8_test: tests glsl/include/top8.glsl (redundant top-8 selection of 256 router logits, ties to the lowest index,
// NaN = -inf, weights = softmax over the 8 selected). One wave32 per column. Pure CPU reference.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t logits, ids, w, vals;
};
constexpr float kInf = std::numeric_limits<float>::infinity();

void make_column(Rng& rng, const std::string& kind, uint32_t col, float* x) {
  for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(rng.normal() * 3.0);
  if (kind != "adversarial") return;
  switch (col % 12) {
    case 0:  // everything equal
      for (int i = 0; i < 256; ++i) x[i] = 0.5f;
      break;
    case 1:  // heavy ties: only 5 distinct values spread over all lanes
      for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(rng.below(5));
      break;
    case 2:  // the best value repeated in 12 places, one per lane for the first lanes (tie across lanes), rest lower
      for (int i = 0; i < 256; ++i) x[i] = -1.0f;
      for (int i = 0; i < 12; ++i) x[(i * 21 + 3) % 256] = 7.0f;
      break;
    case 3:  // ties inside one lane (indices 8l..8l+7 all equal) and across neighbours
      for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(i / 8 % 3);
      break;
    case 4:  // NaNs mixed in (NaN counts as -inf)
      for (int i = 0; i < 256; ++i)
        if (rng.below(4) == 0) x[i] = std::nanf("");
      break;
    case 5:  // all NaN
      for (int i = 0; i < 256; ++i) x[i] = std::nanf("");
      break;
    case 6:  // +inf at two places, -inf at others
      for (int i = 0; i < 256; ++i) x[i] = rng.below(3) == 0 ? -kInf : static_cast<float>(rng.normal());
      x[17] = kInf;
      x[200] = kInf;
      break;
    case 7:  // all -inf
      for (int i = 0; i < 256; ++i) x[i] = -kInf;
      break;
    case 8:  // only 3 finite values, the rest -inf: ranks 3..7 are -inf ties
      for (int i = 0; i < 256; ++i) x[i] = -kInf;
      x[255] = 1.0f;
      x[0] = 2.0f;
      x[128] = 1.0f;
      break;
    case 9:  // huge dynamic range
      for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(rng.normal()) * (i % 2 ? 1e30f : 1e-30f);
      break;
    case 10:  // descending and ascending runs (the max in the last lane)
      for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(i);
      break;
    default:  // near ties: values differing by one ulp
      for (int i = 0; i < 256; ++i) {
        float b = 1.0f;
        uint32_t u;
        std::memcpy(&u, &b, 4);
        u += rng.below(3);
        std::memcpy(&x[i], &u, 4);
      }
  }
}
}  // namespace

RUE_KERNEL(top8_test) {
  k.doc = "top-8 of 256 logits (wave32, ties to lowest index, NaN = -inf) and the softmax over the selected 8";
  k.spec_axis("nr", 0, {8}, 8);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"cols", 1}}, Params{{"cols", 5}}, Params{{"cols", 12}}, Params{{"cols", 24}}};
  k.bench_shapes = {Params{{"cols", 1}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.shape.u32("cols");
    Problem p;
    BufferSpec lg;
    lg.name = "logits";
    lg.role = Role::Input;
    lg.bytes = size_t(cols) * 1024;
    lg.init.resize(lg.bytes);
    std::vector<float> all(size_t(cols) * 256);
    for (uint32_t col = 0; col < cols; ++col) make_column(c.rng, c.kind, col, &all[size_t(col) * 256]);
    std::memcpy(lg.init.data(), all.data(), lg.bytes);
    p.bufs.push_back(std::move(lg));
    for (const char* n : {"ids", "w", "vals"}) {
      BufferSpec b;
      b.name = n;
      b.role = Role::Output;
      b.bytes = size_t(cols) * 32;
      p.bufs.push_back(std::move(b));
    }
    p.checks = {Check{1, Elem::U32, 0, 0}, Check{2, Elem::F32, 1e-30, 5e-6}, Check{3, Elem::F32, 0, 0}};
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3]}, cols)}; };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      for (int b : {1, 2, 3}) out.expected[b].resize(size_t(cols) * 32);
      const float* lgp = reinterpret_cast<const float*>(host[0].data());
      for (uint32_t col = 0; col < cols; ++col) {
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = std::isnan(lgp[col * 256 + i]) ? -kInf : lgp[col * 256 + i];
        std::vector<uint32_t> idx(256);
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return x[a] > x[b]; });   // stable: ties keep the lower index first
        uint32_t* ids = reinterpret_cast<uint32_t*>(out.expected[1].data()) + col * 8;
        float* w = reinterpret_cast<float*>(out.expected[2].data()) + col * 8;
        float* vals = reinterpret_cast<float*>(out.expected[3].data()) + col * 8;
        double e[8], sum = 0;
        for (int j = 0; j < 8; ++j) {
          ids[j] = idx[j];
          vals[j] = x[idx[j]];
          double d = vals[j] == vals[0] ? 0.0 : static_cast<double>(vals[j]) - static_cast<double>(vals[0]);
          e[j] = std::exp(d);
          sum += e[j];
        }
        for (int j = 0; j < 8; ++j) w[j] = static_cast<float>(e[j] / sum);
      }
    };
    return p;
  };
}
