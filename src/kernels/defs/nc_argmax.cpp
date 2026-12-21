// nc_argmax: the greedy token of the Mistral 5 Nano head (GLSL: glsl/nc_argmax.comp): index of the largest logit, the lowest index among
// equal maxima. Checks out[0] (index) and out[1] (the logit's bits) exactly against a scalar scan. Kinds: random logits; ties (many equal
// maxima spread over the array, -0 / +0 included); a NaN-free array whose maximum is in the last element.
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t logits, out;
  uint32_t n, pad;
};
static_assert(sizeof(PC) == 24);
}  // namespace

RUE_KERNEL(nc_argmax) {
  k.shader = "nc_argmax";
  k.doc = "Mistral 5 Nano greedy head: argmax of n float logits (lowest index among equal maxima) -> token, logit";
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "ties", "last"};
  auto S = [](int64_t n) { return Params{{"n", n}}; };
  k.parity_shapes = {S(262144), S(4096), S(1000), S(1)};
  k.bench_shapes = {S(262144)};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n");
    std::vector<float> lg(n);
    for (uint32_t i = 0; i < n; ++i) lg[i] = static_cast<float>(c.rng.normal() * 4.0);
    if (c.kind == "ties") {
      for (uint32_t i = 0; i < n; ++i) lg[i] = static_cast<float>(c.rng.below(8)) - 7.0f;   // max 0 (as +0 / -0), many times
      for (uint32_t i = 0; i < n; i += 3) if (lg[i] == 0.0f) lg[i] = -0.0f;
    } else if (c.kind == "last") {
      lg[n - 1] = 1e30f;
    }
    uint32_t bi = 0;
    for (uint32_t i = 1; i < n; ++i)
      if (lg[i] > lg[bi]) bi = i;
    Problem p;
    std::vector<uint8_t> b(static_cast<size_t>(n) * 4);
    std::memcpy(b.data(), lg.data(), b.size());
    p.bufs.push_back(BufferSpec{"logits", Role::Input, b.size(), b});
    p.bufs.push_back(BufferSpec{"out", Role::Output, 8, {}});
    p.checks = {Check{1, Elem::U32, 0, 0}};
    p.weight_bytes = static_cast<uint64_t>(n) * 4;
    p.note = strf("%s n %u", c.kind.c_str(), n);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], n, 0}, 1)}; };
    const float bv = lg[bi];
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> w(2, 0);
      w[0] = bi;
      std::memcpy(&w[1], &bv, 4);
      out.expected[1].resize(8);
      std::memcpy(out.expected[1].data(), w.data(), 8);
    };
    return p;
  };
}
