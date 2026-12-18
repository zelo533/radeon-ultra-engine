// hc_write: R'[c][s][i] = R[c][s][i] + y[c][i] * 2 * sigmoid(lo_raw[c][256 + s] / 4)   (GLSL: glsl/hc_write.comp, include/hc_write.glsl)
// Real data: R = the residual before the block, y = the block output, expected = hc_combine-L (attention side) / l_last-L (ffn side).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t rin, y, lo, rout;
  uint32_t lo_stride, pad;
};
}  // namespace

RUE_KERNEL(hc_write) {
  k.doc = "hyper-connection write: R += y * 2 sigmoid(inject / 4) for the 4 streams (stand-alone form of the producers' epilogue)";
  k.spec_axis("wg", 0, {64, 128, 256}, 256);
  k.spec_axis("cols", 1, {1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) return v.get("wg") == 256 && (v.get("cols") == 1 || v.get("cols") == 4);
    return true;
  };
  k.parity_shapes = {Params{{"stride", 260}, {"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int layer = 0; layer < 40; ++layer)
      for (int side = 0; side < 2; ++side) k.parity_shapes.push_back(Params{{"stride", 260}, {"real", 1}, {"layer", layer}, {"side", side}, {"pidx", (layer + 2 * side) % 6}});
  }
  k.bench_shapes = {Params{{"stride", 260}, {"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t stride = c.shape.u32("stride"), COLS = c.variant.u32("cols");
    const bool adv = c.kind == "adversarial";
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    const uint64_t base = c.rng.u64();
    std::vector<float> R(static_cast<size_t>(COLS) * 8192), y(static_cast<size_t>(COLS) * 2048), lo(static_cast<size_t>(COLS) * stride), want(R.size());
    for (uint32_t col = 0; col < COLS; ++col) {
      Rng cr(mix64(base ^ (0x1000u + col)));
      if (real) {
        const int layer = static_cast<int>(c.shape.get("layer")), side = static_cast<int>(c.shape.get("side"));
        const int pos = short24_pos(static_cast<int>(c.shape.get("pidx")) + static_cast<int>(col));
        const OracleSet& o = short24();
        const std::string L = std::to_string(layer);
        std::vector<float> Rin = real_R(layer, side, pos), yy, outp;
        if (side == 1) {
          yy = node_f32(o, pos, "ffn_out-" + L);
          outp = node_f32(o, pos, "l_last-" + L);
        } else {
          if (!o.find(pos, "linear_attn_out-" + L).empty()) yy = node_f32(o, pos, "linear_attn_out-" + L, 0);   // GDN layers
          else {   // attention layers: the o_proj result (the MUL_MAT of attn_output.weight)
            const OracleNode* n = find_by_src(o, pos, "MUL_MAT", "blk." + L + ".attn_output.weight");
            if (!n) fail("oracle: no attention output node for layer %d at position %d", layer, pos);
            yy = o.load_f32(*n);
          }
          outp = node_f32(o, pos, "hc_combine-" + L);
        }
        std::copy(Rin.begin(), Rin.end(), R.begin() + static_cast<size_t>(col) * 8192);
        std::copy(yy.begin(), yy.end(), y.begin() + static_cast<size_t>(col) * 2048);
        std::copy(outp.begin(), outp.end(), want.begin() + static_cast<size_t>(col) * 8192);
        const std::vector<float> inj = node_f32(o, pos, "hc_inject-" + L, static_cast<size_t>(side));
        for (int s = 0; s < 4; ++s) lo[static_cast<size_t>(col) * stride + 256 + s] = inj[s] * 4.0f;   // lo_raw = 4 x the oracle's scaled value (exact)
      } else {
        for (int i = 0; i < 2048; ++i) y[static_cast<size_t>(col) * 2048 + i] = static_cast<float>(cr.normal() * (adv ? 1e4 : 1.0));
        for (int i = 0; i < 8192; ++i) R[static_cast<size_t>(col) * 8192 + i] = static_cast<float>(cr.normal() * (adv ? 1e3 : 1.0));
        for (uint32_t i = 0; i < stride; ++i) lo[static_cast<size_t>(col) * stride + i] = static_cast<float>(cr.normal() * (adv ? 30.0 : 4.0));
        for (int s = 0; s < 4; ++s) {
          const double w = 2.0 * sigmoid(static_cast<double>(lo[static_cast<size_t>(col) * stride + 256 + s]) * 0.25);
          for (int i = 0; i < 2048; ++i)
            want[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(R[static_cast<size_t>(col) * 8192 + s * 2048 + i] + static_cast<double>(y[static_cast<size_t>(col) * 2048 + i]) * w);
        }
      }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"rin", Role::Input, R.size() * 4, bytes_of(R)});   // L2 resident in production
    p.bufs.push_back(BufferSpec{"y", Role::Input, y.size() * 4, bytes_of(y)});
    p.bufs.push_back(BufferSpec{"lo", Role::Input, lo.size() * 4, bytes_of(lo)});
    p.bufs.push_back(BufferSpec{"rout", Role::Output, R.size() * 4, {}});
    p.checks = {Check{3, Elem::F32, 1e-30, 0.0}};
    p.note = strf("cols %u", COLS);
    const uint32_t wg = c.variant.u32("wg");
    const uint32_t groups = (2048 + wg - 1) / wg;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], stride, 0}, groups, COLS)}; };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0;
        for (size_t i = 0; i < want.size(); ++i) { me = std::max(me, std::fabs(get_f(got[3], i) - static_cast<double>(want[i]))); mv = std::max(mv, std::fabs(static_cast<double>(want[i]))); }
        report_oracle("hc_write", c.shape.str(), me, mv, 0.0);
      }
      return "";
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[3] = bytes_of(want);
      out.tol[3].resize(want.size());
      for (uint32_t col = 0; col < COLS; ++col)
        for (int s = 0; s < 4; ++s) {
          const double w = 2.0 * sigmoid(static_cast<double>(lo[static_cast<size_t>(col) * stride + 256 + s]) * 0.25);
          for (int i = 0; i < 2048; ++i) {
            const size_t e = static_cast<size_t>(col) * 8192 + s * 2048 + i;
            out.tol[3][e] = 5e-6 * (std::fabs(static_cast<double>(R[e])) + std::fabs(static_cast<double>(y[static_cast<size_t>(col) * 2048 + i])) * w) + 1e-30;
          }
        }
    };
    return p;
  };
}
