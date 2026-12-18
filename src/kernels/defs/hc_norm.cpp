// hc_norm: the per-stream RMS normalisation of a hyper-connection read as a stand-alone kernel (GLSL: glsl/hc_norm.comp).
// Used as the "separate norm dispatch" of experiment M3 (out_act = 1: act32 of xn + rinv, feeding hc_down act = 1) and as the float
// front of the final mixer (out_xn = 1, rndbf = 1 to emulate llama.cpp's bf16 activation rounding).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t R, gamma, rinv, xq, xd, xs, xn;
  uint32_t pad, pad2;
};
}  // namespace

RUE_KERNEL(hc_norm) {
  k.doc = "per-stream RMS norm of the residual: rinv, act32 of xn (out_act) and/or float xn (out_xn)";
  k.spec_axis("cols", 1, {1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("out_act", 2, {0, 1}, 1);
  k.spec_axis("out_xn", 3, {0, 1}, 0);
  k.spec_axis("rndbf", 4, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return v.get("out_act") + v.get("out_xn") > 0 && (v.get("rndbf") == 0 || v.get("out_xn") == 1); };
  k.parity_shapes = {Params{{"x", 0}}};
  k.bench_shapes = {Params{{"x", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.variant.u32("cols"), OA = c.variant.u32("out_act"), OX = c.variant.u32("out_xn"), RB = c.variant.u32("rndbf");
    const bool adv = c.kind == "adversarial";
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<float> R(static_cast<size_t>(COLS) * 8192), gamma(8192);
    for (auto& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
    for (uint32_t col = 0; col < COLS; ++col) {
      Rng cr(mix64(base ^ (0x1000u + col)));
      for (int s = 0; s < 4; ++s) {
        double scale = adv ? (s == 0 ? 1e-25 : s == 1 ? 0.0 : s == 2 ? 1e12 : 1.0) : 1.0;
        for (int i = 0; i < 2048; ++i) R[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * scale * (adv ? (1.0 + (i % 7)) : 1.0));
      }
    }
    std::vector<float> xnall(static_cast<size_t>(COLS) * 8192), rinv(static_cast<size_t>(COLS) * 4);
    for (uint32_t col = 0; col < COLS; ++col)
      for (int s = 0; s < 4; ++s) rinv[col * 4 + s] = norm_stream(&R[static_cast<size_t>(col) * 8192 + s * 2048], &gamma[s * 2048], &xnall[static_cast<size_t>(col) * 8192 + s * 2048]);
    Problem p;
    p.bufs.push_back(BufferSpec{"R", Role::Input, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, 8192 * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"rinv", Role::Output, static_cast<size_t>(COLS) * 16, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, OA ? static_cast<size_t>(COLS) * 8192 : 16, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, OA ? static_cast<size_t>(COLS) * 1024 : 16, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, OA ? static_cast<size_t>(COLS) * 2048 : 16, {}});
    p.bufs.push_back(BufferSpec{"xn", Role::Output, OX ? static_cast<size_t>(COLS) * 8192 * 4 : 16, {}});
    p.checks = {Check{2, Elem::F32, 0.0, 2e-6}};
    if (OX) p.checks.push_back(Check{6, Elem::F32, 1e-30, RB ? 9e-3 : 2e-6});
    p.note = strf("cols %u out_act %u out_xn %u rndbf %u", COLS, OA, OX, RB);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], 0, 0}, 8, COLS)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[2].resize(static_cast<size_t>(COLS) * 16);
      for (size_t i = 0; i < static_cast<size_t>(COLS) * 4; ++i) put_f(out.expected[2], i, rinv[i]);
      if (OX) {
        out.expected[6].resize(static_cast<size_t>(COLS) * 8192 * 4);
        for (size_t i = 0; i < xnall.size(); ++i) put_f(out.expected[6], i, RB ? round_bf16(xnall[i]) : xnall[i]);
      }
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (!OA) return "";
      for (uint32_t col = 0; col < COLS; ++col) {
        const int8_t* q = reinterpret_cast<const int8_t*>(got[3].data()) + static_cast<size_t>(col) * 8192;
        const float* d = reinterpret_cast<const float*>(got[4].data()) + static_cast<size_t>(col) * 256;
        const int32_t* s = reinterpret_cast<const int32_t*>(got[5].data()) + static_cast<size_t>(col) * 512;
        const float* v = &xnall[static_cast<size_t>(col) * 8192];
        // the GPU's xn differs from the CPU's by a few ulp (1/sqrt, sums in another order): check q, d and the sums against that
        for (size_t b = 0; b < 256; ++b) {
          float m = 0;
          for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(v[32 * b + i]));
          int32_t s0 = 0, s1 = 0;
          for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[32 * b + i];
          if (s[2 * b] != s0 || s[2 * b + 1] != s1) return strf("column %u block %zu: half sums do not match q", col, b);
          if (m == 0.0f) { if (d[b] != 0.0f) return strf("column %u block %zu: zero block with d = %g", col, b, static_cast<double>(d[b])); continue; }
          if (std::fabs(d[b] - m / 127.0) > 2e-6 * (m / 127.0)) return strf("column %u block %zu: d = %.9g, expected %.9g", col, b, static_cast<double>(d[b]), m / 127.0);
          for (int i = 0; i < 32; ++i)
            if (std::fabs(q[32 * b + i] - static_cast<double>(v[32 * b + i]) * 127.0 / m) > 0.5 + 2e-3) return strf("column %u block %zu element %d: q = %d for scaled value %.5f", col, b, i, q[32 * b + i], static_cast<double>(v[32 * b + i]) * 127.0 / m);
        }
      }
      return "";
    };
    return p;
  };
}
