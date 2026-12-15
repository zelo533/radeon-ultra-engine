// mv_f16: single-column mat-vec with fp16 weights and fp32 activations (GLSL: glsl/mv_f16.comp). Ported from spike/bw.
// Reference numbers on the RX 7900 XT (spike, best geometry per shape): 12288x2048 769 GB/s, 512x2048 562 GB/s.
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t w, x, y;
  uint32_t rows, nb, mat_v4;
};
}  // namespace

RUE_KERNEL(mv_f16) {
  k.doc = "fp16 mat-vec y = W x, fp32 activations (one or several matrices per dispatch)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 256);
  k.spec_axis("lpr", 1, {4, 8, 16, 32, 64, 128, 256}, 64);
  k.spec_axis("red", 2, {0, 1, 2}, 1);
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    int64_t wg = v.get("wg"), lpr = v.get("lpr"), red = v.get("red"), wave = v.get("wave");
    if (wg % wave != 0 || lpr > wg) return false;
    if (red == 0 && lpr > wave) return false;
    if (red == 2 && lpr != wave) return false;
    return shape.get("k") % 8 == 0;
  };
  k.parity_shapes = {Params{{"rows", 1}, {"k", 8}, {"nmat", 1}},     Params{{"rows", 9}, {"k", 64}, {"nmat", 1}},
                     Params{{"rows", 33}, {"k", 136}, {"nmat", 1}},  Params{{"rows", 100}, {"k", 2048}, {"nmat", 1}},
                     Params{{"rows", 64}, {"k", 256}, {"nmat", 3}},  Params{{"rows", 260}, {"k", 4104}, {"nmat", 1}}};
  k.bench_shapes = {Params{{"rows", 12288}, {"k", 2048}, {"nmat", 1}}, Params{{"rows", 4096}, {"k", 2048}, {"nmat", 1}},
                    Params{{"rows", 512}, {"k", 2048}, {"nmat", 1}},   Params{{"rows", 2048}, {"k", 512}, {"nmat", 1}},
                    Params{{"rows", 512}, {"k", 2048}, {"nmat", 8}},   Params{{"rows", 260}, {"k", 8192}, {"nmat", 1}},
                    Params{{"rows", 8192}, {"k", 256}, {"nmat", 1}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), K = c.shape.u32("k"), nmat = c.shape.u32("nmat");
    const size_t mat_halves = static_cast<size_t>(rows) * K;
    const bool adv = c.kind == "adversarial";
    Rng& rng = c.rng;
    Problem p;
    BufferSpec w;
    w.name = "w";
    w.role = Role::Weights;
    w.bytes = mat_halves * 2 * nmat;
    w.init.resize(w.bytes);
    uint16_t* wh = reinterpret_cast<uint16_t*>(w.init.data());
    for (size_t i = 0; i < mat_halves * nmat; ++i) {
      if (!adv) {
        wh[i] = f32_to_f16(static_cast<float>(rng.normal() * 0.1));
      } else {   // extremes: +-65504 (largest finite), smallest subnormal, zeros, alternating signs
        static const uint16_t vals[] = {0x7BFF, 0xFBFF, 0x0001, 0x8001, 0x0000, 0x8000, 0x3C00, 0xBC00};
        wh[i] = vals[(i / 3 + i) % 8];
      }
    }
    p.bufs.push_back(std::move(w));
    BufferSpec x;
    x.name = "x";
    x.role = Role::Input;
    x.bytes = static_cast<size_t>(K) * 4;
    x.init.resize(x.bytes);
    float* xf = reinterpret_cast<float*>(x.init.data());
    for (uint32_t i = 0; i < K; ++i) xf[i] = adv ? (i % 2 ? 1000.0f : -0.5f) : static_cast<float>(rng.normal());
    p.bufs.push_back(std::move(x));
    BufferSpec y;
    y.name = "y";
    y.role = Role::Output;
    y.bytes = static_cast<size_t>(rows) * nmat * 4;
    p.bufs.push_back(std::move(y));
    p.checks = {Check{2, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = mat_halves * 2 * nmat;
    p.note = strf("%u matrices of %u x %u fp16, %.2f MB each", nmat, rows, K, mat_halves * 2 / 1e6);
    const uint32_t nb = K / 8, mat_v4 = static_cast<uint32_t>(mat_halves * 2 / 16);
    const uint32_t wg = c.variant.u32("wg"), lpr = c.variant.u32("lpr");
    const uint32_t groups = (rows + (wg / lpr) - 1) / (wg / lpr);
    if (mat_halves * 2 % 16) fail("mv_f16: a matrix must be a multiple of 16 bytes (rows * k %% 8 == 0)");
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], rows, nb, mat_v4}, groups, nmat)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      out.expected[2].resize(static_cast<size_t>(rows) * nmat * 4);
      out.tol[2].assign(static_cast<size_t>(rows) * nmat, 0.0);
      float* yo = reinterpret_cast<float*>(out.expected[2].data());
      const uint16_t* wv = reinterpret_cast<const uint16_t*>(host[0].data());
      const float* xv = reinterpret_cast<const float*>(host[1].data());
      for (uint32_t m = 0; m < nmat; ++m)
        for (uint32_t r = 0; r < rows; ++r) {
          double s = 0, abs_sum = 0;
          const uint16_t* row = wv + m * mat_halves + static_cast<size_t>(r) * K;
          for (uint32_t i = 0; i < K; ++i) {
            double t = static_cast<double>(f16_to_f32(row[i])) * static_cast<double>(xv[i]);
            s += t;
            abs_sum += std::fabs(t);
          }
          yo[m * rows + r] = static_cast<float>(s);
          out.tol[2][m * rows + r] = 2e-5 * abs_sum;
        }
    };
    return p;
  };
}
