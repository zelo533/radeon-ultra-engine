// moe_shd: the shared expert's SwiGLU + act32 quantiser (prologue, per workgroup, shared memory) + Q8_0 down projection (glsl/moe_shd.comp).
// CPU reference: hidden vector h = sigmoid(sg) * silu(g) * u in float, act32 by the CPU quantiser (bit-identical to the GPU one except at the
// float rounding of exp / division, which can flip a q at an exact tie), then y by the exact emulation of mv_k's Q8_0 arithmetic (mvh::emul_row,
// LPR 8). Check: dbg = 1 runs read back the kernel's own act32 (validated against h with act32_valid), and y must equal the emulation on THAT act32
// bit for bit; dbg = 0 runs compare y with the emulation on the CPU act32 within 1e-4 of the sum of |terms|. Row-exactness: kinds rowexact (every
// column = column 0, all columns bit-identical) and rowmix (column 0 fixed, golden_compare across COLS / wg).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

namespace {
struct PC {
  uint64_t g, u, sg, w, y, dbg, ctr;
};
constexpr uint32_t kRows = 2048, kK = 512, kRowBytes = kK / 32 * 34;
}  // namespace

RUE_KERNEL(moe_shd) {
  k.doc = "shared expert: SwiGLU + act32 quantiser in the prologue of every workgroup + Q8_0 down projection (2048 x 512), COLS 1..8";
  k.spec_axis("wg", 0, {64, 128, 256, 512, 1024}, 128);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("dbg", 2, {0, 1}, 0);
  k.spec_axis("sgs", 4, {1, 256}, 1);   // floats between the gate logits of consecutive columns (the engine's window plan: 256, the router stage's column stride)
  k.spec_axis("sync", 3, {0, 1, 2}, 0);   // 1: signal the end of every workgroup (counter 2) to a consumer in the same stage
  k.spec_axis("batch", 6, {1, 2, 4, 8}, 1);   // prologue: blocks whose inputs a wave loads before it quantises the first (sync = 0 only)
  k.spec_axis("nop", 5, {0, 1}, 0);           // TIMING CONTROL: the kernel returns at once (wrong numbers; needs RUE_IQ_CONTROL=1)
  k.valid = [](const Params& v, const Params&) {
    if (v.get("nop") == 1 && env_str("RUE_IQ_CONTROL") != "1") return false;
    if (v.get("batch") != 1 && v.get("sync") != 0) return false;
    return true;
  };
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "rowexact", "rowmix"};
  k.parity_shapes = {Params{{"seed", 0}}, Params{{"seed", 1}}};
  k.bench_shapes = {Params{{"seed", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols"), wg = c.variant.u32("wg");
    const bool dbg = c.variant.get("dbg") != 0, adv = c.kind == "adversarial";
    const std::vector<uint8_t> w = gen_blocks(kQ8, adv ? "adversarial" : "random", kRows, kK, c.rng);   // first: the same for every COLS
    std::vector<float> g(size_t(cols) * 512), u(size_t(cols) * 512), sg(cols);
    for (auto& v : g) v = static_cast<float>(c.rng.normal() * (adv ? (c.rng.below(9) == 0 ? 30.0 : 0.01) : 2.0));
    for (auto& v : u) v = static_cast<float>(c.rng.normal() * (adv ? (c.rng.below(11) == 0 ? 20.0 : 0.02) : 1.0));
    for (auto& v : sg) v = static_cast<float>(c.rng.normal() * (adv ? 12.0 : 1.5));
    if (adv)
      for (size_t b = 0; b < g.size() / 32; b += 5) std::fill(&g[b * 32], &g[b * 32] + 32, 0.0f);   // a zero act32 block
    if (c.kind == "rowexact" || c.kind == "rowmix") {   // column 0 is a function of nothing but the seed
      Rng r0(9100);
      for (uint32_t i = 0; i < 512; ++i) { g[i] = static_cast<float>(r0.normal() * 2.0); u[i] = static_cast<float>(r0.normal()); }
      sg[0] = static_cast<float>(r0.normal());
      for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) {
        std::copy(g.begin(), g.begin() + 512, g.begin() + size_t(cc) * 512);
        std::copy(u.begin(), u.begin() + 512, u.begin() + size_t(cc) * 512);
        sg[cc] = sg[0];
      }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"g", Role::Input, g.size() * 4, iq::bytes_of(g)});
    p.bufs.push_back(BufferSpec{"u", Role::Input, u.size() * 4, iq::bytes_of(u)});
    const uint32_t sgs = c.variant.u32("sgs");
    std::vector<float> sgbuf(size_t(cols - 1) * sgs + 1, 0.0f);   // column cc's logit at cc * sgs (the words between are filled with a value the kernel must not read)
    for (size_t i = 0; i < sgbuf.size(); ++i) sgbuf[i] = 777.0f;
    for (uint32_t cc = 0; cc < cols; ++cc) sgbuf[size_t(cc) * sgs] = sg[cc];
    p.bufs.push_back(BufferSpec{"sg", Role::Input, sgbuf.size() * 4, iq::bytes_of(sgbuf)});
    p.bufs.push_back(BufferSpec{"w", Role::Weights, w.size(), w});
    p.bufs.push_back(BufferSpec{"y", Role::Output, size_t(cols) * kRows * 4, {}});
    p.bufs.push_back(BufferSpec{"dbg", Role::Output, dbg ? size_t(cols) * 176 * 4 : 16, {}});
    p.bufs.push_back(BufferSpec{"ctr", Role::Output, 64, {}});   // poisoned (0xCDCDCDCD) before the run

    p.weight_bytes = w.size();
    p.note = strf("%u columns, Q8_0 2048 x 512, %.2f MB", cols, w.size() / 1e6);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6]}, kRows / (wg / 8))};
    };
    // CPU hidden vectors (float) of every column
    auto hidden = std::make_shared<std::vector<float>>(size_t(cols) * 512);
    for (uint32_t cc = 0; cc < cols; ++cc) {
      const float sgate = 1.0f / (1.0f + std::exp(-sg[cc]));
      for (uint32_t i = 0; i < 512; ++i) {
        const float gv = g[size_t(cc) * 512 + i];
        const float silu = gv / (1.0f + std::exp(-gv));
        (*hidden)[size_t(cc) * 512 + i] = sgate * silu * u[size_t(cc) * 512 + i];
      }
    }
    auto row_of = [w](uint32_t r) { return w.data() + size_t(r) * kRowBytes; };
    p.reference = [](const Blobs&, unsigned, Reference&) {};   // the check is `validate` (the expected y depends on the kernel's own act32 in dbg runs)
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (c.variant.get("sync") != 0) {
        const uint32_t* ct = reinterpret_cast<const uint32_t*>(got[6].data());
        const uint32_t want = kRows / (wg / 8);
        if (ct[2] != 0xCDCDCDCDu + want) return strf("sync: counter 2 advanced by %u, expected %u", ct[2] - 0xCDCDCDCDu, want);
      }
      const float* y = reinterpret_cast<const float*>(got[4].data());
      for (uint32_t cc = 0; cc < cols; ++cc) {
        Act32 a;
        if (dbg) {
          const uint32_t* d = reinterpret_cast<const uint32_t*>(got[5].data()) + size_t(cc) * 0;
          // layout: [cols * 128 q words][cols * 16 d][cols * 32 s]
          a.q.resize(512);
          std::memcpy(a.q.data(), d + size_t(cc) * 128, 512);
          a.d.resize(16);
          std::memcpy(a.d.data(), d + size_t(cols) * 128 + size_t(cc) * 16, 64);
          a.s.resize(32);
          std::memcpy(a.s.data(), d + size_t(cols) * 144 + size_t(cc) * 32, 128);
          // the hidden vector on the CPU differs from the GPU's by the rounding of exp / division (a few ulps): validate q, d, s against the CPU vector with that slack
          const float* hv = hidden->data() + size_t(cc) * 512;
          for (uint32_t b = 0; b < 16; ++b) {
            double m = 0;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(double(hv[b * 32 + i])));
            const double slack = 1e-5 * m;
            if (m < 1e-30) continue;   // near the zero-block floor: any encoding the quantiser picks is acceptable
            const double dd = a.d[b];
            if (!(std::fabs(dd - m / 127.0) <= 1e-5 * m / 127.0 + 1e-37)) return strf("column %u block %u: d = %.9g, expected %.9g", cc, b, dd, m / 127.0);
            int32_t s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) {
              const int q = a.q[b * 32 + i];
              (i < 16 ? s0 : s1) += q;
              if (std::fabs(double(q) * dd - double(hv[b * 32 + i])) > 0.5 * dd + slack + 1e-37) return strf("column %u block %u element %d: q = %d, h = %.9g, d = %.9g", cc, b, i, q, double(hv[b * 32 + i]), dd);
            }
            if (a.s[2 * b] != s0 || a.s[2 * b + 1] != s1) return strf("column %u block %u: the sums s of the kernel's act32 do not match its q", cc, b);
          }
        } else {
          a = act32_quantize(hidden->data() + size_t(cc) * 512, 512);
        }
        std::vector<float> xdeq(512);
        act32_dequantize(a, xdeq.data());
        for (uint32_t r = 0; r < kRows; ++r) {
          const float want = emul_row(kQ8, row_of(r), kK, a, 8);
          const float have = y[size_t(cc) * kRows + r];
          if (dbg) {
            if (std::memcmp(&want, &have, 4) != 0 && !(std::isnan(want) && std::isnan(have)))
              return strf("column %u row %u: y = %.9g, emulation of the kernel's arithmetic %.9g", cc, r, double(have), double(want));
          } else {
            double ab;
            const double ref = ref_row(kQ8, row_of(r), kK, xdeq, ab);
            if (!(std::fabs(double(have) - ref) <= 1e-4 * ab + 1e-30)) return strf("column %u row %u: y = %.9g, reference %.9g (tol %.3g)", cc, r, double(have), ref, 1e-4 * ab);
          }
        }
      }
      if (c.kind == "rowexact" || c.kind == "rowmix") {
        const uint8_t* yb = got[4].data();
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc)
            if (std::memcmp(yb + size_t(cc) * kRows * 4, yb, kRows * 4) != 0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
        std::string r = iq::golden_compare(strf("moe_shd/%s", c.kind.c_str()), std::vector<uint8_t>(yb, yb + kRows * 4));
        if (!r.empty()) return r + strf(" (cols %u)", cols);
      }
      return "";
    };
    return p;
  };
}
