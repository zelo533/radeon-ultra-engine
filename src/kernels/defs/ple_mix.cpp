// ple_mix: the n-gram injection at block 1, from the two projections to the residual (GLSL: glsl/ple_mix.comp; docs/MODEL.md 4.5).
//   gate[s] = sigmoid(sgn(a) sqrt(max(|a|, 1e-6))),  a = sum keyn . query / sqrt(2048);  gv = value * gate;  cin = rms(gv) * g_conv
//   conv = silu(taps 0..3 over cin(t-9), cin(t-6), cin(t-3), cin(t));  R' = R + (gv + conv)
// The history ring [42][8192] is indexed by absolute position (pos mod 42); column c of a window sits at pos0 + c.
// Synthetic shapes: pos0 (0, 2, 5, 9, 100, 1000 = ring wrap), window columns from the variant. Real data (kind "real", needs the oracle):
// positions 0..3 of acts/short24 are fully dumped, so the history of position p (cin of positions < p) is rebuilt from the oracle's
// ple_gated_value-1 nodes; positions 7 and 23 cannot be tested for lack of dumps of their predecessors (the conv history of the
// oracle, conv_state_at-1, is an alias node too big to be written).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t rin, key, value, g_key, g_query, g_conv, conv_w, ring, pos0, rout, gate_out, cin_out;
};
constexpr uint32_t kRing = 42;
// cin of one stream-set from the gated value gv [4][2048] (float arithmetic of the kernel; double sums)
void cin_from_gv(const float* gv, const float* gconv, float* cin) {
  for (int s = 0; s < 4; ++s) {
    double ss = 0;
    for (int i = 0; i < 2048; ++i) ss += static_cast<double>(gv[s * 2048 + i]) * gv[s * 2048 + i];
    const float rg = 1.0f / std::sqrt(static_cast<float>(ss / 2048.0) + static_cast<float>(kEps));
    for (int i = 0; i < 2048; ++i) cin[s * 2048 + i] = (gv[s * 2048 + i] * rg) * gconv[s * 2048 + i];
  }
}
}  // namespace

RUE_KERNEL(ple_mix) {
  k.doc = "n-gram injection mix: gate, gated value, dilated causal conv over a position-indexed ring, R += gv + conv";
  k.spec_axis("wg", 0, {128, 256}, 256);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("tap", 2, {0, 1}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) return v.get("wg") == 256 && shape.get("pos0") + v.get("cols") <= 4;   // positions 0..3 are fully dumped
    return true;
  };
  for (int pos0 : {0, 2, 5, 9, 100, 1000}) k.parity_shapes.push_back(Params{{"pos0", pos0}, {"real", 0}});
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int p = 0; p < 4; ++p) k.parity_shapes.push_back(Params{{"pos0", p}, {"real", 1}});
  }
  k.bench_shapes = {Params{{"pos0", 1000}, {"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.variant.u32("cols"), wg = c.variant.u32("wg");
    const uint32_t pos0 = c.shape.u32("pos0");
    const bool adv = c.kind == "adversarial";
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<float> R(static_cast<size_t>(COLS) * 8192), key(R.size()), val(static_cast<size_t>(COLS) * 2048), gk(8192), gq(8192), gc(8192);
    std::vector<uint8_t> cw;
    std::vector<float> ring(static_cast<size_t>(kRing) * 8192);
    std::vector<std::vector<float>> o_rout(COLS), o_gate(COLS);
    if (real) {
      const gguf::File& m = model_file();
      auto f32t = [&](const char* n, std::vector<float>& dst) { std::memcpy(dst.data(), m.get(n).data, 8192 * 4); };
      f32t("blk.1.ple_norm_key.weight", gk);
      f32t("blk.1.ple_norm_query.weight", gq);
      f32t("blk.1.ple_norm_conv.weight", gc);
      const gguf::Tensor& t = m.get("blk.1.ple_conv1d.weight");
      cw.assign(t.data, t.data + t.nbytes);
      const OracleSet& o = short24();
      Rng jr(base ^ 77);
      for (auto& v : ring) v = static_cast<float>(jr.normal());   // junk in every slot; the clamp at the start of the sequence must hide it
      // history: cin of the positions before pos0 (all of them are fully dumped, pos0 <= 3)
      for (uint32_t pp = 0; pp < pos0; ++pp) {
        std::vector<float> gv = node_f32(o, static_cast<int>(pp), "ple_gated_value-1"), cin(8192);
        cin_from_gv(gv.data(), gc.data(), cin.data());
        std::memcpy(&ring[static_cast<size_t>(pp % kRing) * 8192], cin.data(), 8192 * 4);
      }
      for (uint32_t col = 0; col < COLS; ++col) {
        const int pos = static_cast<int>(pos0 + col);
        const std::vector<float> r0 = node_f32(o, pos, "l_last-0"), gv = node_f32(o, pos, "ple_gated_value-1"), cv = node_f32(o, pos, "ple_conv_out-1");
        std::copy(r0.begin(), r0.end(), R.begin() + static_cast<size_t>(col) * 8192);
        o_rout[col].resize(8192);
        for (int i = 0; i < 8192; ++i) o_rout[col][i] = r0[i] + (gv[i] + cv[i]);
        o_gate[col] = node_f32(o, pos, "ple_gate-1");
        const OracleNode* mk = find_by_src(o, pos, "MUL_MAT", "blk.1.ple_key.weight");
        const OracleNode* mv = find_by_src(o, pos, "MUL_MAT", "blk.1.ple_value.weight");
        if (!mk || !mv) fail("oracle: no ple MUL_MAT nodes at position %d", pos);
        const std::vector<float> kk = o.load_f32(*mk), vv = o.load_f32(*mv);
        std::copy(kk.begin(), kk.end(), key.begin() + static_cast<size_t>(col) * 8192);
        std::copy(vv.begin(), vv.end(), val.begin() + static_cast<size_t>(col) * 2048);
      }
    } else {
      cw = random_bf16(wr, 8192u * 4u, 0.6);
      for (auto& g : gk) g = static_cast<float>(wr.uniform(0.2, 3.0));
      for (auto& g : gq) g = static_cast<float>(wr.uniform(0.2, 3.0));
      for (auto& g : gc) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
      for (auto& v : ring) v = static_cast<float>(wr.normal());
      for (uint32_t col = 0; col < COLS; ++col) {
        Rng cr(mix64(base ^ (0x1000u + col)));
        for (int s = 0; s < 4; ++s) {
          const double sc = adv ? (s == 0 ? 1e-20 : s == 1 ? 0.0 : s == 2 ? 1e8 : 1.0) : 1.0;
          for (int i = 0; i < 2048; ++i) {
            R[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * sc);
            key[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * (adv ? 5e3 : 1.0));
          }
        }
        for (int i = 0; i < 2048; ++i) val[static_cast<size_t>(col) * 2048 + i] = static_cast<float>(adv && col == 0 ? 0.0 : cr.normal() * (adv ? 100.0 : 1.0));
      }
    }
    // ---- CPU reference (double sums, the kernel's formulas) ----
    std::vector<float> ring_cpu(ring);
    std::vector<float> want_r(R.size()), want_cin(R.size()), want_gate(static_cast<size_t>(COLS) * 4);
    std::vector<double> tol_r(R.size());
    for (uint32_t col = 0; col < COLS; ++col) {
      const int pos = static_cast<int>(pos0 + col);
      const float* r = &R[static_cast<size_t>(col) * 8192];
      const float* ke = &key[static_cast<size_t>(col) * 8192];
      const float* va = &val[static_cast<size_t>(col) * 2048];
      double sv = 0;
      for (int i = 0; i < 2048; ++i) sv += static_cast<double>(va[i]) * va[i];
      for (int s = 0; s < 4; ++s) {
        double sr = 0, sk = 0, T = 0;
        for (int i = 0; i < 2048; ++i) {
          const int ch = s * 2048 + i;
          sr += static_cast<double>(r[ch]) * r[ch];
          sk += static_cast<double>(ke[ch]) * ke[ch];
          T += static_cast<double>(ke[ch]) * gk[ch] * r[ch] * gq[ch];
        }
        const double rq = 1.0 / std::sqrt(sr / 2048.0 + kEps), rk = 1.0 / std::sqrt(sk / 2048.0 + kEps);
        const double a = rk * rq * T / std::sqrt(2048.0);
        const double sg = a > 0 ? 1.0 : (a < 0 ? -1.0 : 0.0);
        const double gate = sigmoid(sg * std::sqrt(std::max(std::fabs(a), 1e-6)));
        want_gate[col * 4 + s] = static_cast<float>(gate);
        const double rg = 1.0 / std::sqrt(gate * gate * sv / 2048.0 + kEps);
        for (int i = 0; i < 2048; ++i) {
          const int ch = s * 2048 + i;
          const double gv = static_cast<double>(va[i]) * gate;
          const double cin = gv * rg * gc[ch];
          ring_cpu[static_cast<size_t>(pos % kRing) * 8192 + ch] = static_cast<float>(cin);
          uint16_t wh[4];
          std::memcpy(wh, cw.data() + static_cast<size_t>(ch) * 8, 8);
          double cs = 0, ca = 0;
          for (int tp = 0; tp < 4; ++tp) {
            const int back = 3 * (3 - tp);
            double h = 0;
            if (tp == 3) h = cin;
            else if (pos - back >= 0) h = ring_cpu[static_cast<size_t>((pos - back) % kRing) * 8192 + ch];
            cs += static_cast<double>(bf16_to_f(wh[tp])) * h;
            ca += std::fabs(static_cast<double>(bf16_to_f(wh[tp])) * h);
          }
          const double conv = silu(cs);
          const size_t e = static_cast<size_t>(col) * 8192 + ch;
          want_r[e] = static_cast<float>(r[ch] + (gv + conv));
          want_cin[e] = static_cast<float>(cin);
          tol_r[e] = 4e-5 * (std::fabs(static_cast<double>(r[ch])) + std::fabs(gv) + ca + std::fabs(conv)) + 1e-12;
          if (real) want_r[e] = o_rout[col][ch];
        }
        if (real) want_gate[col * 4 + s] = o_gate[col][s];
      }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"rin", Role::Input, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"key", Role::Input, key.size() * 4, bytes_of(key)});
    p.bufs.push_back(BufferSpec{"value", Role::Input, val.size() * 4, bytes_of(val)});
    p.bufs.push_back(BufferSpec{"g_key", Role::Weights, 32768, bytes_of(gk)});
    p.bufs.push_back(BufferSpec{"g_query", Role::Weights, 32768, bytes_of(gq)});
    p.bufs.push_back(BufferSpec{"g_conv", Role::Weights, 32768, bytes_of(gc)});
    BufferSpec bw;
    bw.name = "conv_w"; bw.role = Role::Weights; bw.bytes = cw.size(); bw.init = cw;
    p.bufs.push_back(std::move(bw));
    p.bufs.push_back(BufferSpec{"ring", Role::Input, ring.size() * 4, bytes_of(ring)});
    p.bufs.push_back(BufferSpec{"pos0", Role::Input, 16, [&] { std::vector<uint8_t> b(16, 0); std::memcpy(b.data(), &pos0, 4); return b; }()});
    p.bufs.push_back(BufferSpec{"rout", Role::Output, R.size() * 4, {}});
    p.bufs.push_back(BufferSpec{"gate", Role::Output, static_cast<size_t>(COLS) * 16, {}});
    p.bufs.push_back(BufferSpec{"cin", Role::Output, R.size() * 4, {}});
    p.checks = {Check{9, Elem::F32, 1e-30, 0.0}, Check{10, Elem::F32, 0.0, real ? 3e-5 : 3e-6}};
    if (c.variant.u32("tap")) p.checks.push_back(Check{11, Elem::F32, 1e-12, 4e-5}), p.checks.back().abs_tol = 1e-12;
    p.weight_bytes = 3 * 32768 + cw.size() + 0;
    p.note = strf("%s pos0 %u cols %u", real ? "real" : "synthetic", pos0, COLS);
    p.parity_calls = 1;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11]}, 8192 / wg)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[9] = bytes_of(want_r);
      out.tol[9] = tol_r;
      out.expected[10] = bytes_of(want_gate);
      out.expected[11] = bytes_of(want_cin);
      out.tol[11].resize(want_cin.size());
      for (size_t i = 0; i < want_cin.size(); ++i) out.tol[11][i] = 3e-5 * std::fabs(static_cast<double>(want_cin[i]));
    };
    const std::string key_s = strf("ple_mix %s %s wg%u", c.shape.str().c_str(), c.kind.c_str(), wg);
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0, mg = 0;
        for (size_t i = 0; i < want_r.size(); ++i) { me = std::max(me, std::fabs(get_f(got[9], i) - static_cast<double>(want_r[i]))); mv = std::max(mv, std::fabs(static_cast<double>(want_r[i]))); }
        for (uint32_t col = 0; col < COLS; ++col)
          for (int s = 0; s < 4; ++s) mg = std::max(mg, std::fabs(get_f(got[10], static_cast<size_t>(col) * 4 + s) - static_cast<double>(want_gate[col * 4 + s])));
        report_oracle("ple_mix", strf("%s (gate max abs err %.3g)", c.shape.str().c_str(), mg), me, mv, 0.0);
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) {
        cols[col].assign(got[9].begin() + static_cast<size_t>(col) * 8192 * 4, got[9].begin() + static_cast<size_t>(col + 1) * 8192 * 4);
        cols[col].insert(cols[col].end(), got[10].begin() + static_cast<size_t>(col) * 16, got[10].begin() + static_cast<size_t>(col + 1) * 16);
      }
      return cross_cols_check(key_s, cols);   // note: column c holds a different position for a different pos0, so the key carries the shape
    };
    return p;
  };
}
