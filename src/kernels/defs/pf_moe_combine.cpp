// pf_moe_combine: y = sum_s w_s * pair_s (slot order, fma) + shared * sigmoid(gate), then R += y * 2 sigmoid(lo/4) on the four streams.
// CPU reference: float arithmetic with fmaf in the same order (the only difference is exp()).
#include <cmath>
#include <cstring>

#include "kernels/defs/pf_moe_host.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t pair, sel_w, shared_out, sgate, R, lo;
  uint32_t T, lo_stride;
};
float sigm(float x) { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x)))); }
}  // namespace

RUE_KERNEL(pf_moe_combine) {
  k.doc = "prompt reading: slot-ordered combine of the routed pair outputs + gated shared expert + residual write-back (hc_write)";
  k.spec_axis("wg", 0, {128}, 128);
  k.spec_axis("shg", 1, {0, 1, 2}, 1);   // 1: shared * sigmoid(gate logit); 0: shared already gated; 2: no shared expert
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial"};
  k.parity_shapes = {Params{{"T", 1}}, Params{{"T", 7}}, Params{{"T", 33}}};
  k.bench_shapes = {Params{{"T", 2048}}, Params{{"T", 512}}, Params{{"T", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), shg = c.variant.u32("shg"), lo_stride = 264;
    const bool adv = c.kind == "adversarial";
    auto gen = [&](size_t n, double s) {
      std::vector<float> v(n);
      for (auto& x : v) x = static_cast<float>(c.rng.normal() * s * (adv && c.rng.below(50) == 0 ? 1e3 : 1.0));
      return v;
    };
    std::vector<float> pair = gen(size_t(T) * 8 * 2048, 1.0), selw(size_t(T) * 8), sh = gen(size_t(T) * 2048, 0.5), sg = gen(T, 2.0), R = gen(size_t(T) * 4 * 2048, 3.0), lo = gen(size_t(T) * lo_stride, 2.0);
    for (uint32_t i = 0; i < T * 8; ++i) selw[i] = static_cast<float>(c.rng.uniform());
    auto bytes = [](const std::vector<float>& v) { std::vector<uint8_t> b(v.size() * 4); std::memcpy(b.data(), v.data(), b.size()); return b; };
    auto buf = [](const char* n, Role r, size_t nb, std::vector<uint8_t> init) { BufferSpec b; b.name = n; b.role = r; b.bytes = nb; b.init = std::move(init); return b; };
    Problem p;
    p.bufs.push_back(buf("pair", Role::Input, pair.size() * 4, bytes(pair)));
    p.bufs.push_back(buf("sel_w", Role::Input, selw.size() * 4, bytes(selw)));
    p.bufs.push_back(buf("shared", Role::Input, sh.size() * 4, bytes(sh)));
    p.bufs.push_back(buf("sgate", Role::Input, sg.size() * 4, bytes(sg)));
    p.bufs.push_back(buf("R", Role::Output, R.size() * 4, bytes(R)));     // in place: initialised (an Output with init is allowed to be read first)
    p.bufs.push_back(buf("lo", Role::Input, lo.size() * 4, bytes(lo)));
    p.barrier_between_launches = false;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], T, lo_stride}, 4, T)}; };
    p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
    p.parity_calls = 1;
    p.reference = [=](const Blobs& host, unsigned calls, Reference& out) {
      const float* pr = reinterpret_cast<const float*>(host[0].data());
      const float* w = reinterpret_cast<const float*>(host[1].data());
      const float* s = reinterpret_cast<const float*>(host[2].data());
      const float* g = reinterpret_cast<const float*>(host[3].data());
      const float* Rin = reinterpret_cast<const float*>(host[4].data());
      const float* l = reinterpret_cast<const float*>(host[5].data());
      out.expected[4].resize(size_t(T) * 4 * 2048 * 4);
      float* Ro = reinterpret_cast<float*>(out.expected[4].data());
      out.tol.assign(out.expected.size(), {});
      out.tol[4].assign(size_t(T) * 4 * 2048, 0.0);
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t i = 0; i < 2048; ++i) {
          float acc = 0;
          for (int sl = 0; sl < 8; ++sl) acc = std::fmaf(w[t * 8 + sl], pr[(size_t(t) * 8 + sl) * 2048 + i], acc);
          if (shg == 1) acc += s[size_t(t) * 2048 + i] * sigm(g[t]);
          else if (shg == 0) acc += s[size_t(t) * 2048 + i];
          for (int s4 = 0; s4 < 4; ++s4) {
            const float iw = 2.0f * sigm(l[size_t(t) * lo_stride + 256 + s4] * 0.25f);
            const size_t o = (size_t(t) * 4 + s4) * 2048 + i;
            float r = Rin[o];
            for (unsigned k = 0; k < calls; ++k) r = std::fmaf(acc, iw, r);       // the kernel is in place: a chain of `calls` calls adds y * w that many times
            Ro[o] = r;
            out.tol[4][o] = 4e-6 * calls * (std::fabs(double(acc) * iw) + std::fabs(double(Rin[o])) + std::fabs(double(acc)));
          }
        }
    };
    p.weight_bytes = 0;
    p.note = strf("T=%u, traffic per token: pair 64 KB + shared 8 KB + R 32 KB read, R 32 KB written = 136 KB", T);
    return p;
  };
}
