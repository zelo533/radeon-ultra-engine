// nc_hc_read: hyper-connection read of Mistral 5 Nano in one dispatch (GLSL: glsl/nc_hc_read.comp, arithmetic: glsl/include/nc_hc.glsl).
//   x = RMSnorm(r0 s0 + r1 s1 + r2 s2) * gamma, f32 and/or act32 codes. CPU reference: ref::nc::hc_read (nc_ops, bit-exact with ggml).
// The streams are planar [col * rcs + s * N + e] (the test uses rcs = 3 N + 64: the column stride is a real parameter).
// Checks: x equal bit for bit to nc_ops (the double sum, the corrected sqrt / reciprocal and the unfused multiplies make this hold);
// the act32 words equal act32_quantize(x of the GPU) exactly (q, d, s), the same contract as qwen4's hc_read; columns that hold the same input
// give identical words (row-exactness); the poison bytes behind every output survive (the harness checks the guard bytes).
#include <algorithm>
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t R, rw, gamma, x, xq, xd, xs;
  float eps;
  uint32_t rcs, n, pad;
};
static_assert(sizeof(PC) == 72);

constexpr float kEps = 1e-5f;

uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
std::vector<uint8_t> bytes_of(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
}  // namespace

RUE_KERNEL(nc_hc_read) {
  k.shader = "nc_hc_read";
  k.doc = "Mistral 5 Nano hyper-connection read: 3 planar streams, x = RMSnorm(sum r_s stream_s) * gamma, f32 + act32 out, 1..8 columns";
  k.spec_axis("wg", 0, {128, 256, 512, 1024}, 1024);
  k.spec_axis("ept", 1, {3, 6, 12, 24}, 3);   // elements per thread: WG * EPT = 3072 (the model's stream length); shapes with a shorter stream run on the same variants
  k.spec_axis("out_x", 2, {0, 1}, 1);
  k.spec_axis("out_a32", 3, {0, 1}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial"};
  k.valid = [](const Params& v, const Params& s) {
    return v.get("wg") * v.get("ept") == 3072 && s.get("n") <= 3072 && (v.get("out_x") != 0 || v.get("out_a32") != 0);
  };
  auto S = [](int64_t n, int64_t cols) { return Params{{"n", n}, {"cols", cols}}; };
  k.parity_shapes = {S(3072, 1), S(3072, 8), S(3072, 3), S(64, 2), S(192, 5), S(1088, 4)};
  k.bench_shapes = {S(3072, 1), S(3072, 8)};
  k.generate = [](const GenCtx& c) {
    const uint32_t N = c.shape.u32("n"), cols = c.shape.u32("cols");
    const bool out_x = c.variant.get("out_x") != 0, out_a32 = c.variant.get("out_a32") != 0;
    const bool adv = c.kind == "adversarial";
    const uint32_t rcs = 3 * N + 64;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    float rw[3];
    for (float& r : rw) r = static_cast<float>(wr.uniform(0.05, 0.95));   // sigmoid(read_logit)
    std::vector<float> gamma(N);
    for (float& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
    std::vector<float> R(static_cast<size_t>(cols) * rcs, 0.0f);
    for (uint32_t col = 0; col < cols; ++col) {   // the data of a column does not depend on the column count; column 4 repeats column 0 (row-exactness)
      Rng cr(mix64(base ^ (0x1000u + (col == 4 ? 0u : col))));
      for (uint32_t s = 0; s < 3; ++s)
        for (uint32_t e = 0; e < N; ++e) {
          double v = cr.normal();
          if (adv) v *= std::pow(10.0, cr.uniform(-4.0, 4.0));
          else if ((cr.u32() & 63u) == 0) v *= 12.0;
          R[static_cast<size_t>(col) * rcs + s * N + e] = static_cast<float>(v);
        }
      if (adv && col == 1)   // an all-zero column: mean 0, scale 1 / sqrt(eps), zero act32 blocks
        std::fill(R.begin() + static_cast<size_t>(col) * rcs, R.begin() + static_cast<size_t>(col) * rcs + 3 * N, 0.0f);
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"R", Role::Input, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"rw", Role::Input, 12, std::vector<uint8_t>(reinterpret_cast<uint8_t*>(rw), reinterpret_cast<uint8_t*>(rw) + 12)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, static_cast<size_t>(N) * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"x", Role::Output, out_x ? static_cast<size_t>(cols) * N * 4 : 16, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, out_a32 ? static_cast<size_t>(cols) * N : 16, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, out_a32 ? static_cast<size_t>(cols) * N / 8 : 16, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, out_a32 ? static_cast<size_t>(cols) * N / 4 : 16, {}});
    if (out_x) p.checks = {Check{3, Elem::F32, 0.0, 0.0}};
    p.weight_bytes = static_cast<uint64_t>(cols) * 3 * N * 4;
    p.note = strf("%s n %u cols %u", c.kind.c_str(), N, cols);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], kEps, rcs, N, 0}, cols)};
    };
    auto want = std::make_shared<std::vector<float>>(static_cast<size_t>(cols) * N);
    {
      std::vector<float> inter(static_cast<size_t>(N) * 3);
      for (uint32_t col = 0; col < cols; ++col) {
        for (uint32_t s = 0; s < 3; ++s)
          for (uint32_t e = 0; e < N; ++e) inter[static_cast<size_t>(e) * 3 + s] = R[static_cast<size_t>(col) * rcs + s * N + e];
        ref::nc::hc_read(inter.data(), N, rw, gamma.data(), kEps, want->data() + static_cast<size_t>(col) * N);
      }
    }
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      if (!out_x) return;
      out.expected[3].resize(want->size() * 4);
      std::memcpy(out.expected[3].data(), want->data(), want->size() * 4);
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (!out_a32) return "";
      std::vector<std::vector<uint8_t>> sig(cols);
      for (uint32_t col = 0; col < cols; ++col) {
        // the act32 words are those of the quantiser applied to the GPU's own x; with out_x the GPU's x was just checked equal to the reference
        const float* xv = out_x ? reinterpret_cast<const float*>(got[3].data()) + static_cast<size_t>(col) * N : want->data() + static_cast<size_t>(col) * N;
        const int8_t* q = reinterpret_cast<const int8_t*>(got[4].data()) + static_cast<size_t>(col) * N;
        const float* d = reinterpret_cast<const float*>(got[5].data()) + static_cast<size_t>(col) * (N / 32);
        const int32_t* s = reinterpret_cast<const int32_t*>(got[6].data()) + static_cast<size_t>(col) * (N / 16);
        Act32 a = act32_quantize(xv, N);
        for (uint32_t i = 0; i < N; ++i)
          if (a.q[i] != q[i]) return strf("column %u: q[%u] = %d, act32_quantize(x) gives %d (x = %.9g)", col, i, q[i], a.q[i], static_cast<double>(xv[i]));
        for (uint32_t i = 0; i < N / 32; ++i)
          if (std::memcmp(&a.d[i], &d[i], 4) != 0) return strf("column %u: d[%u] = %.9g, act32_quantize(x) gives %.9g", col, i, static_cast<double>(d[i]), static_cast<double>(a.d[i]));
        for (uint32_t i = 0; i < N / 16; ++i)
          if (a.s[i] != s[i]) return strf("column %u: s[%u] = %d, act32_quantize(x) gives %d", col, i, s[i], a.s[i]);
      }
      if (cols > 4) {   // column 4 holds the data of column 0: every output word must repeat
        const uint8_t* q = got[4].data();
        if (std::memcmp(q, q + static_cast<size_t>(4) * N, N) != 0) return "row-exact: column 4 (same input as column 0) differs in q";
        if (out_x && std::memcmp(got[3].data(), got[3].data() + static_cast<size_t>(4) * N * 4, static_cast<size_t>(N) * 4) != 0) return "row-exact: column 4 differs in x";
      }
      return "";
    };
    return p;
  };
}
