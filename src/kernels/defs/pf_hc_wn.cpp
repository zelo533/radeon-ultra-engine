// pf_hc_wn: residual write-back fused with the stream norm of the next hyper-connection read (GLSL: glsl/pf_hc_wn.comp).
// Checks: R' against the CPU (float arithmetic in the kernel's order, tolerance for the GPU's exp); rinv and the act32 of xn against the CPU norm of the R' the GPU itself wrote.
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC { uint64_t pair, sel_w, shared_out, sgate, R, lo, gamma, rinv, xq, xd, xs; uint32_t T, lo_stride; };
static_assert(sizeof(PC) == 96, "push block");
float sigf(float x) { return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x)))); }
}  // namespace

RUE_KERNEL(pf_hc_wn) {
  k.doc = "prefill chunk: R += y * 2 sigmoid(lo/4) and the RMS norm + act32 of the new R in one pass (y = combine of the routed pair rows and the shared expert)";
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial"};
  k.parity_shapes = {Params{{"T", 1}}, Params{{"T", 3}}, Params{{"T", 17}}, Params{{"T", 70}}};
  k.bench_shapes = {Params{{"T", 4096}}, Params{{"T", 512}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), ls = 260;
    const bool adv = c.kind == "adversarial";
    auto gen = [&](size_t n, double s) {
      std::vector<float> v(n);
      for (auto& x : v) x = static_cast<float>(c.rng.normal() * s * (adv && c.rng.below(50) == 0 ? 1e3 : 1.0));
      return v;
    };
    const size_t t1 = T;
    std::vector<float> pair = gen(t1 * 8 * 2048, 1.0), selw(t1 * 8), sh = gen(t1 * 2048, 0.5), sg = gen(T, 2.0), R = gen(t1 * 8192, 3.0), lo = gen(t1 * ls, 2.0), gamma(8192);
    for (auto& v : selw) v = static_cast<float>(c.rng.uniform());
    for (auto& g : gamma) g = static_cast<float>(c.rng.uniform(adv ? -3.0 : 0.2, 3.0));
    Problem p;
    auto in = [&](const char* n, const std::vector<float>& v) { p.bufs.push_back(BufferSpec{n, Role::Input, v.size() * 4, bytes_of(v)}); };
    in("pair", pair); in("sel_w", selw); in("shared", sh); in("sgate", sg);
    p.bufs.push_back(BufferSpec{"R", Role::Output, R.size() * 4, bytes_of(R)});   // in place
    in("lo", lo); in("gamma", gamma);
    p.bufs.push_back(BufferSpec{"rinv", Role::Output, t1 * 16, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, t1 * 8192, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, t1 * 1024, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, t1 * 2048, {}});
    p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
    p.note = strf("T %u", T);
    p.weight_bytes = uint64_t(T) * (65536 + 8192 + 11264 + 65536);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], T, ls}, T)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      auto f = [&](size_t b) { return reinterpret_cast<const float*>(host[b].data()); };
      const float *pr = f(0), *w = f(1), *s = f(2), *g = f(3), *Ri = f(4), *l = f(5);
      out.expected[4].resize(t1 * 8192 * 4);
      out.tol.assign(out.expected.size(), {});
      out.tol[4].assign(t1 * 8192, 0.0);
      float* Ro = reinterpret_cast<float*>(out.expected[4].data());
      for (size_t t = 0; t < t1; ++t)
        for (size_t i = 0; i < 2048; ++i) {
          float acc = 0;
          double as = 0;
          for (size_t sl = 0; sl < 8; ++sl) { const float v = pr[(t * 8 + sl) * 2048 + i]; acc = std::fmaf(w[t * 8 + sl], v, acc); as += std::fabs(double(v)); }
          acc += s[t * 2048 + i] * sigf(g[t]);
          as += std::fabs(double(s[t * 2048 + i]));
          for (size_t s4 = 0; s4 < 4; ++s4) {
            const float iw = 2.0f * sigf(l[t * ls + 256 + s4] * 0.25f);
            const size_t o = (t * 4 + s4) * 2048 + i;
            Ro[o] = std::fmaf(acc, iw, Ri[o]);
            out.tol[4][o] = 2e-6 * (as * iw + std::fabs(double(Ri[o])));
          }
        }
    };
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      const float* gm = reinterpret_cast<const float*>(host[6].data());
      const float* Rg = reinterpret_cast<const float*>(got[4].data());
      const float* rg = reinterpret_cast<const float*>(got[7].data());
      for (size_t t = 0; t < t1; ++t)
        for (size_t s = 0; s < 4; ++s) {
          std::vector<float> xn(2048);
          const float r = norm_stream(Rg + (t * 4 + s) * 2048, gm + s * 2048, xn.data());
          if (std::fabs(double(rg[t * 4 + s]) - r) > 2e-6 * std::fabs(double(r))) return strf("token %zu stream %zu: rinv %.9g, expected %.9g", t, s, double(rg[t * 4 + s]), double(r));
          for (size_t b = 0; b < 64; ++b) {
            const size_t fb = (t * 4 + s) * 64 + b;
            const int8_t* q = reinterpret_cast<const int8_t*>(got[8].data()) + fb * 32;
            const float d = reinterpret_cast<const float*>(got[9].data())[fb];
            const int32_t* su = reinterpret_cast<const int32_t*>(got[10].data()) + fb * 2;
            float m = 0;
            int32_t s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) { m = std::fmax(m, std::fabs(xn[b * 32 + i])); (i < 16 ? s0 : s1) += q[i]; }
            if (su[0] != s0 || su[1] != s1) return strf("token %zu stream %zu block %zu: half sums do not match q", t, s, b);
            if (std::fabs(d - m / 127.0) > 2e-6 * (m / 127.0)) return strf("token %zu stream %zu block %zu: d %.9g, expected %.9g", t, s, b, double(d), m / 127.0);
            for (int i = 0; i < 32; ++i)
              if (m > 0 && std::fabs(q[i] - double(xn[b * 32 + i]) * 127.0 / m) > 0.5 + 2e-3) return strf("token %zu stream %zu block %zu element %d: q = %d", t, s, b, i, q[i]);
          }
        }
      return "";
    };
    return p;
  };
}
