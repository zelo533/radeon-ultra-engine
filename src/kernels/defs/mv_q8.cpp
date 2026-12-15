// mv_q8: single-column mat-vec in the GGUF Q8_0 layout with int8 activations (GLSL: glsl/mv_q8.comp). Ported from
// spike/bw (layout 1). Reference numbers on the RX 7900 XT (spike): 12288x2048 778 GB/s, 512x2048 456 GB/s alone and
// about 756 GB/s for 8 matrices in one dispatch (shape nmat=8).
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t w, xq, xd, y;
  uint32_t rows, nb, mat_dw;
};

// fp16 scale with magnitude 0.125 .. 2 (the range the spike used; always a normal finite number)
uint16_t sane_scale(Rng& r) {
  uint32_t sign = r.u32() & 1u, e = 12u + r.below(4), m = r.u32() & 0x3FFu;
  return static_cast<uint16_t>((sign << 15) | (e << 10) | m);
}
}  // namespace

RUE_KERNEL(mv_q8) {
  k.doc = "Q8_0 mat-vec y = W x, int8 activations, packed 8-bit dot (one or several matrices per dispatch)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 128);      // workgroup size
  k.spec_axis("lpr", 1, {4, 8, 16, 32, 64, 128, 256}, 32);   // lanes per row
  k.spec_axis("red", 2, {0, 1, 2}, 0);                 // 0 xor-shuffle butterfly, 1 shared-memory tree, 2 subgroupAdd
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    int64_t wg = v.get("wg"), lpr = v.get("lpr"), red = v.get("red"), wave = v.get("wave");
    if (wg % wave != 0 || lpr > wg) return false;
    if (red == 0 && lpr > wave) return false;           // the butterfly stays inside one subgroup
    if (red == 2 && lpr != wave) return false;
    return shape.get("k") % 64 == 0;
  };
  k.parity_shapes = {Params{{"rows", 1}, {"k", 64}, {"nmat", 1}},      Params{{"rows", 7}, {"k", 64}, {"nmat", 1}},
                     Params{{"rows", 33}, {"k", 128}, {"nmat", 1}},    Params{{"rows", 100}, {"k", 2048}, {"nmat", 1}},
                     Params{{"rows", 64}, {"k", 256}, {"nmat", 3}},    Params{{"rows", 513}, {"k", 1024}, {"nmat", 1}},
                     Params{{"rows", 260}, {"k", 8192}, {"nmat", 1}}};
  k.bench_shapes = {Params{{"rows", 12288}, {"k", 2048}, {"nmat", 1}}, Params{{"rows", 4096}, {"k", 2048}, {"nmat", 1}},
                    Params{{"rows", 512}, {"k", 2048}, {"nmat", 1}},   Params{{"rows", 2048}, {"k", 512}, {"nmat", 1}},
                    Params{{"rows", 512}, {"k", 2048}, {"nmat", 8}},   Params{{"rows", 260}, {"k", 8192}, {"nmat", 1}},
                    Params{{"rows", 8192}, {"k", 256}, {"nmat", 1}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), K = c.shape.u32("k"), nmat = c.shape.u32("nmat");
    const uint32_t nb = K / 32;
    const size_t mat_bytes = static_cast<size_t>(rows) * nb * 34;   // nb is even: a multiple of 4 bytes
    const bool adv = c.kind == "adversarial";
    Problem p;
    BufferSpec w;
    w.name = "w";
    w.role = Role::Weights;
    w.bytes = mat_bytes * nmat;
    w.init.resize(w.bytes);
    Rng& rng = c.rng;
    for (uint32_t m = 0; m < nmat; ++m)
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t b = 0; b < nb; ++b) {
          uint8_t* blk = w.init.data() + m * mat_bytes + (static_cast<size_t>(r) * nb + b) * 34;
          uint16_t d;
          if (!adv) {
            d = sane_scale(rng);
            for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(rng.u32() >> 24);
          } else {   // extremes: largest scales, smallest subnormal, zero, negative; quants at -128 / 127 / alternating
            static const uint16_t scales[] = {0x7BFF, 0x0001, 0x0000, 0xFBFF, 0x0400, 0x3C00};
            d = scales[(r + b + m) % 6];
            for (int i = 0; i < 32; ++i) {
              int mode = static_cast<int>((r + m) % 4);
              int8_t q = mode == 0 ? -128 : mode == 1 ? 127 : mode == 2 ? static_cast<int8_t>(i % 2 ? -128 : 127) : static_cast<int8_t>(rng.u32() >> 24);
              blk[2 + i] = static_cast<uint8_t>(q);
            }
          }
          std::memcpy(blk, &d, 2);
        }
    p.bufs.push_back(std::move(w));
    BufferSpec xq;
    xq.name = "xq";
    xq.role = Role::Input;
    xq.bytes = K;
    xq.init.resize(K);
    for (uint32_t i = 0; i < K; ++i) xq.init[i] = adv ? static_cast<uint8_t>(i % 3 == 0 ? -128 : 127) : static_cast<uint8_t>(rng.u32() >> 24);
    p.bufs.push_back(std::move(xq));
    BufferSpec xd;
    xd.name = "xd";
    xd.role = Role::Input;
    xd.bytes = nb * 4;
    xd.init.resize(xd.bytes);
    for (uint32_t b = 0; b < nb; ++b) {
      float s = adv ? (b % 2 ? 1000.0f : -0.001f) : static_cast<float>(rng.uniform(0.05, 1.5)) * (rng.u32() & 1 ? 1.f : -1.f);
      std::memcpy(xd.init.data() + 4 * b, &s, 4);
    }
    p.bufs.push_back(std::move(xd));
    BufferSpec y;
    y.name = "y";
    y.role = Role::Output;
    y.bytes = static_cast<size_t>(rows) * nmat * 4;
    p.bufs.push_back(std::move(y));
    p.checks = {Check{3, Elem::F32, 1e-30, 0.0}};   // the tolerance comes from the reference (2e-5 of the sum of |terms|)
    p.weight_bytes = mat_bytes * nmat;
    p.note = strf("%u matrices of %u x %u, %.2f MB each", nmat, rows, K, mat_bytes / 1e6);
    const uint32_t mat_dw = static_cast<uint32_t>(mat_bytes / 4);
    const uint32_t wg = c.variant.u32("wg"), lpr = c.variant.u32("lpr");
    const uint32_t groups = (rows + (wg / lpr) - 1) / (wg / lpr);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], rows, nb, mat_dw}, groups, nmat)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      out.expected[3].resize(static_cast<size_t>(rows) * nmat * 4);
      out.tol[3].assign(static_cast<size_t>(rows) * nmat, 0.0);
      float* yo = reinterpret_cast<float*>(out.expected[3].data());
      const uint8_t* wb = host[0].data();
      const int8_t* xqv = reinterpret_cast<const int8_t*>(host[1].data());
      const float* xdv = reinterpret_cast<const float*>(host[2].data());
      for (uint32_t m = 0; m < nmat; ++m)
        for (uint32_t r = 0; r < rows; ++r) {
          double s = 0, abs_sum = 0;
          for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = wb + m * mat_bytes + (static_cast<size_t>(r) * nb + b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            long long dot = 0, adot = 0;
            for (int i = 0; i < 32; ++i) {
              long long t = static_cast<long long>(static_cast<int8_t>(blk[2 + i])) * xqv[b * 32 + i];
              dot += t;
              adot += t < 0 ? -t : t;
            }
            double scale = static_cast<double>(f16_to_f32(dh)) * static_cast<double>(xdv[b]);
            s += scale * static_cast<double>(dot);
            abs_sum += std::fabs(scale) * static_cast<double>(adot);
          }
          yo[m * rows + r] = static_cast<float>(s);
          out.tol[3][m * rows + r] = 2e-5 * abs_sum;
        }
    };
    return p;
  };
}
