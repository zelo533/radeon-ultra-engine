// hc_head_down: down projection of the final mixer (output_hc_down, BF16 256 x 8192) with float activations
// (GLSL: glsl/hc_head_down.comp). Real data: kind "real", pidx = oracle position index; the input xn is the CPU's xn of
// the real residual (rounded to bf16 when rndbf = 1, as llama.cpp does for a BF16 matmul); expected = the oracle's MUL_MAT output.
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t w, xn, lo;
  uint32_t rows, pad;
};
}  // namespace

RUE_KERNEL(hc_head_down) {
  k.doc = "final-mixer down projection: BF16 256 x 8192, float activations (from hc_norm out_xn)";
  k.spec_axis("wg", 0, {32, 64, 128, 256}, 128);
  k.spec_axis("cols", 1, {1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.info_axis("rndbf", {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) return v.get("wg") == 128 && (v.get("cols") == 1 || v.get("cols") == 3);
    return v.get("rndbf") == 0;
  };
  k.parity_shapes = {Params{{"rows", 256}, {"real", 0}}, Params{{"rows", 5}, {"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int p = 0; p < 6; ++p) k.parity_shapes.push_back(Params{{"rows", 256}, {"real", 2}, {"pidx", p}});
  }
  k.bench_shapes = {Params{{"rows", 256}, {"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), COLS = c.variant.u32("cols"), RB = c.variant.u32("rndbf");
    const bool adv = c.kind == "adversarial";
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<uint8_t> W;
    std::vector<float> xn(static_cast<size_t>(COLS) * 8192);
    std::vector<std::vector<float>> oracle(COLS);
    if (real) {
      const gguf::Tensor& t = model_file().get("output_hc_down.weight");
      W.assign(t.data, t.data + t.nbytes);
      for (uint32_t col = 0; col < COLS; ++col) {
        RealHead h = real_head(short24_pos(static_cast<int>(c.shape.get("pidx")) + static_cast<int>(col)));
        for (int s = 0; s < 4; ++s) norm_stream(&h.R[s * 2048], &h.gamma[s * 2048], &xn[static_cast<size_t>(col) * 8192 + s * 2048]);
        oracle[col] = h.lo_raw;
      }
    } else {
      W = random_bf16(wr, static_cast<size_t>(rows) * 8192, adv ? 5.0 : 0.02);
      for (uint32_t col = 0; col < COLS; ++col) {
        Rng cr(mix64(base ^ (0x1000u + col)));
        for (int i = 0; i < 8192; ++i) xn[static_cast<size_t>(col) * 8192 + i] = static_cast<float>(cr.normal() * (adv ? (i % 5 == 0 ? 1e3 : 1e-3) : 1.0));
      }
    }
    if (RB || real) {
      if (RB)
        for (auto& v : xn) v = round_bf16(v);
    }
    std::vector<std::vector<double>> want(COLS), tol(COLS);
    for (uint32_t col = 0; col < COLS; ++col) {
      want[col].resize(rows);
      tol[col].resize(rows);
      for (uint32_t r = 0; r < rows; ++r) {
        double s = 0, as = 0;
        for (int i = 0; i < 8192; ++i) {
          uint16_t h;
          std::memcpy(&h, W.data() + (static_cast<size_t>(r) * 8192 + i) * 2, 2);
          const double t = static_cast<double>(bf16_to_f(h)) * xn[static_cast<size_t>(col) * 8192 + i];
          s += t;
          as += std::fabs(t);
        }
        want[col][r] = real ? static_cast<double>(oracle[col][r]) : s;
        tol[col][r] = 2e-5 * as + (real ? (RB ? 1e-4 : 5e-4) * as : 0.0) + 1e-30;
      }
    }
    Problem p;
    BufferSpec w;
    w.name = "w"; w.role = Role::Weights; w.bytes = W.size(); w.init = W;
    p.bufs.push_back(std::move(w));
    p.bufs.push_back(BufferSpec{"xn", Role::Input, xn.size() * 4, bytes_of(xn)});
    p.bufs.push_back(BufferSpec{"lo", Role::Output, static_cast<size_t>(COLS) * rows * 4, {}});
    p.checks = {Check{2, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = W.size();
    p.note = strf("%s rows %u cols %u rndbf %u", real ? "real" : "synthetic", rows, COLS, RB);
    const uint32_t wg = c.variant.u32("wg");
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], rows, 0}, (rows + wg / 32 - 1) / (wg / 32))};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[2].resize(static_cast<size_t>(COLS) * rows * 4);
      out.tol[2].assign(static_cast<size_t>(COLS) * rows, 0.0);
      for (uint32_t col = 0; col < COLS; ++col)
        for (uint32_t r = 0; r < rows; ++r) {
          put_f(out.expected[2], static_cast<size_t>(col) * rows + r, static_cast<float>(want[col][r]));
          out.tol[2][static_cast<size_t>(col) * rows + r] = tol[col][r];
        }
    };
    const std::string key = strf("hc_head_down %s %s rb%u wg%u", c.shape.str().c_str(), c.kind.c_str(), RB, wg);
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0, mr = 0;
        for (uint32_t col = 0; col < COLS; ++col)
          for (uint32_t r = 0; r < rows; ++r) {
            const double g = get_f(got[2], static_cast<size_t>(col) * rows + r), e = want[col][r];
            me = std::max(me, std::fabs(g - e)); mv = std::max(mv, std::fabs(e)); mr = std::max(mr, std::fabs(g - e) / (tol[col][r] / ((RB ? 1.2e-4 : 5.2e-4))));
          }
        report_oracle("hc_head_down", strf("rndbf%u %s", RB, c.shape.str().c_str()), me, mv, mr);
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) cols[col].assign(got[2].begin() + static_cast<size_t>(col) * rows * 4, got[2].begin() + static_cast<size_t>(col + 1) * rows * 4);
      return cross_cols_check(key, cols);
    };
    return p;
  };
}
