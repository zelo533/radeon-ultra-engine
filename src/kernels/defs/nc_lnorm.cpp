// nc_lnorm: Mistral 5 Nano indexer query LayerNorm (GLSL: glsl/nc_lnorm.comp): y = layer_norm(x) * gamma + beta per column, f32 + act32.
// Checks: the float rows against ref::nc::layer_norm (ggml norm in double) within 4 ulp of each element's magnitude scale
// (|x - mean| * scale * |gamma| + |beta|; the GPU's division and square root are within an ulp, not correctly rounded); the act32 words
// are exactly act32_quantize of the GPU's own float rows; a repeated column gives the same words.
#ifdef RUE_KERNELS_WITH_REF
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t x, gamma, beta, y, xq, xd, xs;
  float eps;
  uint32_t n;
};
static_assert(sizeof(PC) == 64);

constexpr float kEps = 1e-6f;

std::vector<uint8_t> fbytes(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
}  // namespace

RUE_KERNEL(nc_lnorm) {
  k.shader = "nc_lnorm";
  k.doc = "Mistral 5 Nano indexer query LayerNorm: y = layer_norm(x) * gamma + beta (double-float sums), f32 + act32 out, one workgroup per column";
  k.spec_axis("wg", 0, {256, 1024}, 1024);
  k.spec_axis("ept", 1, {3, 12}, 3);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial"};
  k.valid = [](const Params& v, const Params& s) { return v.get("wg") * v.get("ept") == 3072 && s.get("n") <= 3072; };
  auto S = [](int64_t n, int64_t cols) { return Params{{"n", n}, {"cols", cols}}; };
  k.parity_shapes = {S(3072, 1), S(3072, 6), S(64, 2), S(1088, 3)};
  k.bench_shapes = {S(3072, 1)};
  k.generate = [](const GenCtx& c) {
    const uint32_t N = c.shape.u32("n"), cols = c.shape.u32("cols");
    const bool adv = c.kind == "adversarial";
    std::vector<float> x(static_cast<size_t>(cols) * N), gamma(N), beta(N);
    for (uint32_t e = 0; e < N; ++e) {
      gamma[e] = static_cast<float>(c.rng.uniform(adv ? -3.0 : 0.2, 3.0));
      beta[e] = static_cast<float>(c.rng.uniform(-0.5, 0.5));
    }
    for (uint32_t col = 0; col < cols; ++col)
      for (uint32_t e = 0; e < N; ++e) {
        double v = c.rng.normal() + (adv ? 50.0 : 0.3);   // an offset: the mean matters
        if (adv) v *= std::pow(10.0, c.rng.uniform(-3.0, 3.0));
        x[static_cast<size_t>(col) * N + e] = static_cast<float>(v);
      }
    if (cols > 4) std::memcpy(x.data() + static_cast<size_t>(4) * N, x.data(), static_cast<size_t>(N) * 4);
    Problem p;
    p.bufs.push_back(BufferSpec{"x", Role::Input, x.size() * 4, fbytes(x)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, static_cast<size_t>(N) * 4, fbytes(gamma)});
    p.bufs.push_back(BufferSpec{"beta", Role::Input, static_cast<size_t>(N) * 4, fbytes(beta)});
    p.bufs.push_back(BufferSpec{"y", Role::Output, static_cast<size_t>(cols) * N * 4, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, static_cast<size_t>(cols) * N, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, static_cast<size_t>(cols) * N / 8, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, static_cast<size_t>(cols) * N / 4, {}});
    p.weight_bytes = static_cast<uint64_t>(cols) * N * 4;
    p.note = strf("%s n %u cols %u", c.kind.c_str(), N, cols);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], kEps, N}, cols)};
    };
    p.reference = [](const Blobs&, unsigned, Reference&) {};   // all checks are in validate (tolerance per element)
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      std::vector<float> want(N);
      for (uint32_t col = 0; col < cols; ++col) {
        const float* xc = x.data() + static_cast<size_t>(col) * N;
        ref::nc::layer_norm(xc, want.data(), N, kEps, gamma.data(), beta.data());
        double mean = 0, var = 0;
        for (uint32_t e = 0; e < N; ++e) mean += xc[e];
        mean /= N;
        for (uint32_t e = 0; e < N; ++e) var += (xc[e] - mean) * (xc[e] - mean);
        const double scale = 1.0 / std::sqrt(var / N + kEps);
        const float* yv = reinterpret_cast<const float*>(got[3].data()) + static_cast<size_t>(col) * N;
        for (uint32_t e = 0; e < N; ++e) {
          const double mag = std::fabs(xc[e] - mean) * scale * std::fabs(gamma[e]) + std::fabs(beta[e]);
          const double tol = 4.0 * std::ldexp(1.0, std::ilogb(mag + 1e-30) - 23) + 1e-30;
          if (!(std::fabs(static_cast<double>(yv[e]) - want[e]) <= tol))
            return strf("column %u element %u: y = %.9g, layer_norm %.9g (tolerance %.3g)", col, e, static_cast<double>(yv[e]), static_cast<double>(want[e]), tol);
        }
        const int8_t* q = reinterpret_cast<const int8_t*>(got[4].data()) + static_cast<size_t>(col) * N;
        const float* d = reinterpret_cast<const float*>(got[5].data()) + static_cast<size_t>(col) * (N / 32);
        const int32_t* s = reinterpret_cast<const int32_t*>(got[6].data()) + static_cast<size_t>(col) * (N / 16);
        Act32 a = act32_quantize(yv, N);
        for (uint32_t i = 0; i < N; ++i)
          if (a.q[i] != q[i]) return strf("column %u: q[%u] = %d, act32_quantize(y) gives %d", col, i, q[i], a.q[i]);
        for (uint32_t i = 0; i < N / 32; ++i)
          if (std::memcmp(&a.d[i], &d[i], 4) != 0) return strf("column %u: d[%u] differs from act32_quantize(y)", col, i);
        for (uint32_t i = 0; i < N / 16; ++i)
          if (a.s[i] != s[i]) return strf("column %u: s[%u] = %d, act32_quantize(y) gives %d", col, i, s[i], a.s[i]);
      }
      if (cols > 4 && std::memcmp(got[3].data(), got[3].data() + static_cast<size_t>(4) * N * 4, static_cast<size_t>(N) * 4) != 0)
        return "row-exact: column 4 (same input as column 0) differs";
      return "";
    };
    return p;
  };
}
#endif  // RUE_KERNELS_WITH_REF
