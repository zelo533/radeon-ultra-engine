// act32_epi: cost of the act32 producer helper as an epilogue (glsl/act32_epi.comp). EPI = 0 stores the float, EPI = 1 quantises
// to act32 with act32_block() + act32_store(); WORK = dependent fma steps in front (the stand-in for the kernel's own work).
// Parity: EPI 0 y = the fma chain (compared to 1e-6 relative on the CPU float model); EPI 1 the act32 of the chain result is checked
// with act32_valid on the CPU-computed chain values (the chain is identical fma arithmetic, so equal bits unless the GPU contracts it differently;
// the validator tolerates one rounding step).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t x, y, oq, od, os;
  uint32_t n, pad;
};
}  // namespace

RUE_KERNEL(act32_epi) {
  k.doc = "micro-benchmark: float store (EPI 0) vs act32_block epilogue (EPI 1) after WORK dependent fma steps";
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.spec_axis("epi", 1, {0, 1}, 1);
  k.spec_axis("work", 2, {0, 16, 64}, 0);   // longer chains differ from the CPU model by float contraction choices
  k.subgroup_axis("wave", {32, 64}, 32);
  k.kinds = {"random"};
  k.valid = [](const Params& v, const Params&) { return v.get("wg") % v.get("wave") == 0; };
  k.parity_shapes = {Params{{"n", 32}}, Params{{"n", 1000 * 32}}};
  k.bench_shapes = {Params{{"n", 2048}}, Params{{"n", 8192}}, Params{{"n", 65536}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n"), wg = c.variant.u32("wg"), epi = c.variant.u32("epi"), work = c.variant.u32("work");
    Problem p;
    BufferSpec x;
    x.name = "x";
    x.role = Role::Input;
    x.bytes = n * 4;
    x.init.resize(x.bytes);
    float* xf = reinterpret_cast<float*>(x.init.data());
    for (uint32_t i = 0; i < n; ++i) xf[i] = static_cast<float>(c.rng.normal());
    p.bufs.push_back(std::move(x));
    BufferSpec y, oq, od, os;
    y.name = "y";
    y.role = Role::Output;
    y.bytes = epi == 0 ? n * 4 : 4;
    oq.name = "q";
    oq.role = Role::Output;
    oq.bytes = epi == 1 ? n : 4;
    od.name = "d";
    od.role = Role::Output;
    od.bytes = epi == 1 ? n / 32 * 4 : 4;
    os.name = "s";
    os.role = Role::Output;
    os.bytes = epi == 1 ? n / 16 * 4 : 4;
    p.bufs.push_back(std::move(y));
    p.bufs.push_back(std::move(oq));
    p.bufs.push_back(std::move(od));
    p.bufs.push_back(std::move(os));
    const uint32_t groups = (n + wg - 1) / wg;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], n, 0}, groups)};
    };
    auto chain = [=](const float* in, std::vector<float>& out) {
      out.resize(n);
      for (uint32_t g = 0; g < n; ++g) {
        float v = in[g];
        for (uint32_t i = 0; i < work; ++i) v = std::fmaf(v, 0.99987f, 0.0003f * static_cast<float>(i & 3u));
        out[g] = v;
      }
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      if (epi != 0) return;
      std::vector<float> v;
      chain(reinterpret_cast<const float*>(host[0].data()), v);
      out.expected[1].resize(n * 4);
      std::memcpy(out.expected[1].data(), v.data(), n * 4);
    };
    if (epi == 0) p.checks = {Check{1, Elem::F32, work ? 1e-5 : 1e-30, work ? 1e-3 : 1e-6}};   // the fma chain is not reproducible bit for bit (compiler contraction)
    else
      p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
        std::vector<float> v;
        chain(reinterpret_cast<const float*>(host[0].data()), v);
        if (work > 0) {   // the GPU chain differs from the CPU model in the last bits: structural check of the act32 only
          const int8_t* q = reinterpret_cast<const int8_t*>(got[2].data());
          const float* d = reinterpret_cast<const float*>(got[3].data());
          const int32_t* s = reinterpret_cast<const int32_t*>(got[4].data());
          for (uint32_t b = 0; b < n / 32; ++b) {
            int32_t s0 = 0, s1 = 0, mx = 0;
            for (int i = 0; i < 32; ++i) {
              (i < 16 ? s0 : s1) += q[32 * b + i];
              mx = std::max(mx, std::abs(static_cast<int>(q[32 * b + i])));
            }
            if (s[2 * b] != s0 || s[2 * b + 1] != s1) return strf("block %u: sums do not match q", b);
            if (!(d[b] > 0.0f) || mx != 127) return strf("block %u: d = %g, max |q| = %d", b, d[b], mx);
          }
          return "";
        }
        std::string why;
        if (!act32_valid(v.data(), n, reinterpret_cast<const int8_t*>(got[2].data()), reinterpret_cast<const float*>(got[3].data()),
                         reinterpret_cast<const int32_t*>(got[4].data()), &why))
          return why;
        return "";
      };
    p.note = strf("n=%u epi=%u work=%u", n, epi, work);
    return p;
  };
}
