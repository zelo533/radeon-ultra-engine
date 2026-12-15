// The worked example of src/kernels/README.md: registration of glsl/example_scale.comp (y = alpha * x).
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {              // mirrors the shader's push_constant block (std430): 8-byte members first
  uint64_t x, y;
  uint32_t n;
  float alpha;
};
}  // namespace

RUE_KERNEL(example_scale) {
  k.doc = "EXAMPLE (see README): y = alpha * x for n floats; copy this file to start a new kernel";
  k.spec_axis("wg", 0, {64, 128, 256}, 256);       // constant_id 0: workgroup size
  k.spec_axis("per", 1, {1, 2, 4}, 1);             // constant_id 1: elements per thread
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params&) { return v.get("wg") % v.get("wave") == 0; };
  k.parity_shapes = {Params{{"n", 1}}, Params{{"n", 1000}}, Params{{"n", 65537}}};   // awkward sizes: 1, not a multiple of anything
  k.bench_shapes = {Params{{"n", 64 << 20}}, Params{{"n", 1 << 20}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n");
    const float alpha = c.kind == "adversarial" ? -3.0f : 0.5f;
    Problem p;
    BufferSpec x;
    x.name = "x";
    x.role = Role::Weights;           // streamed operand: the harness replicates it into a cold pool for `bench`
    x.bytes = n * 4;
    x.init.resize(x.bytes);
    float* xf = reinterpret_cast<float*>(x.init.data());
    for (uint32_t i = 0; i < n; ++i)
      xf[i] = c.kind == "adversarial" ? (i % 2 ? 1e30f : -1e-30f) : static_cast<float>(c.rng.normal());
    p.bufs.push_back(std::move(x));
    BufferSpec y;
    y.name = "y";
    y.role = Role::Output;            // poisoned before the run; a 256-byte guard behind it catches out-of-bounds writes
    y.bytes = n * 4;
    p.bufs.push_back(std::move(y));
    p.checks = {Check{1, Elem::F32, 0.0, 1e-6}};      // |got - expected| <= 1e-6 * |expected|
    p.weight_bytes = n * 4;                            // bytes streamed per call: bench reports GB/s
    const uint32_t wg = c.variant.u32("wg"), per = c.variant.u32("per");
    const uint32_t groups = (n + wg * per - 1) / (wg * per);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {   // a[i] = device address of buffer i
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], n, alpha}, groups)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {   // the CPU oracle
      const float* xf = reinterpret_cast<const float*>(host[0].data());
      out.expected[1].resize(n * 4);
      float* yf = reinterpret_cast<float*>(out.expected[1].data());
      for (uint32_t i = 0; i < n; ++i) yf[i] = xf[i] * alpha;
    };
    return p;
  };
}
