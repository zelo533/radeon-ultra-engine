// idx_score: indexer block scores for the sparse attention (GLSL glsl/idx_score.comp; MODEL.md 4.7 indexer; DESIGN.md 5.4 Q3b; review F6.1).
//   iq_h = RoPE_p( rms(iq_raw_h) * indexer.q_norm )  (4 heads x 128);  score[c][b] = sum_h max(0, iq_h . pooled_b) / sqrt(128),  b < (p+1)/4.
// Reference in double (exact RoPE angle). Tolerances: score 6e-6 * sum_h sum_d |iq pooled| / sqrt(128) (f32 sum of 128 terms per head,
// 8-lane tree, plus the 3e-7 rad RoPE angle error); the prepared queries 8e-6 of the rotated pair's magnitude. Real data: the oracle's raw indexer
// q projection at positions 7, 23 (short24) and 2098, 2099 (long2100) of layers 3, 7, 19, 39 -> prepared queries compared with indexer_q.
// Row-exactness: the words of the scores of a position are hashed per variant (COLS, blocks per workgroup).
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/attn_real.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t iqraw, qnw, pooled, score, iqout;
  uint32_t pos0, score_stride, pad0, pad1;
};
enum { B_IQRAW, B_QNW, B_POOL, B_SCORE, B_IQOUT };
}  // namespace

RUE_KERNEL(idx_score) {
  k.doc = "indexer scoring: prepare the 4 indexer queries (norm + RoPE) and score every complete pooled key block (relu of 4 dots, sum, /sqrt(128))";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("bpw", 2, {32, 64, 128, 256, 512}, 64);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) { return v.get("cols") == s.get("ncols", 1) || v.get("cols") == 1; };   // cols = 1 = default variant must be valid for every shape
  auto shp = [](int64_t ncols, int64_t pos) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", 0}}; };
  for (int n : {1, 2, 3, 4, 8, 12, 16}) k.parity_shapes.push_back(shp(n, 2100));
  for (int pos : {2051, 2052, 2099, 2100, 2101, 4095, 8000, 37999}) k.parity_shapes.push_back(shp(1, pos));
  { Params s = shp(3, 2100); s.set("off", 3); k.parity_shapes.push_back(s); }
  k.parity_shapes.push_back(shp(5, 99990));
  if (have_real())
    for (int layer : {3, 7, 19, 39}) {
      for (int pos : {7, 23}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", pos}, {"off", 0}, {"real", 1}, {"layer", layer}, {"src", 0}});
      for (int pos : {2098, 2099}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", pos}, {"off", 0}, {"real", 1}, {"layer", layer}, {"src", 1}});
    }
  auto bs = [](int64_t pos, int64_t ncols = 1) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", 0}, {"cold", 1}}; };
  k.bench_shapes = {bs(2099), bs(8191), bs(36999), bs(36999, 4), bs(131071)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    const uint32_t ncols = c.variant.u32("cols"), pos = c.shape.u32("pos"), off = static_cast<uint32_t>(c.shape.get("off", 0));
    const bool real = c.shape.get("real", 0) != 0, cold = c.shape.get("cold", 0) != 0;
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0x3131;
    const uint32_t p0 = pos + off, bpw = c.variant.u32("bpw");
    const uint32_t nvmax = (p0 + ncols) / 4;                 // (p_last + 1) / 4
    const uint32_t stride = (nvmax + 3) & ~3u;
    std::vector<float> iqraw(static_cast<size_t>(ncols) * 512), qnw(128);
    std::vector<AttnOracle> orc;
    if (!real) {
      Rng rw(mix(seed, 0x55));
      for (auto& x : qnw) x = static_cast<float>(std::fabs(1.0 + 0.4 * rw.normal()));
      for (uint32_t i = 0; i < ncols; ++i) {
        Rng r(mix(mix(seed, 0x56), p0 + i));
        for (int d = 0; d < 512; ++d) iqraw[static_cast<size_t>(i) * 512 + d] = static_cast<float>(r.normal() * (adv ? 30.0 : 1.5));
      }
    } else {
      qnw = load_attn_weights(static_cast<uint32_t>(c.shape.get("layer", 3))).iqn;
      const std::string set = c.shape.get("src", 0) ? "long2100" : "short24";
      for (uint32_t i = 0; i < ncols; ++i) {
        orc.push_back(load_attn_oracle(set, static_cast<int>(p0 + i), static_cast<uint32_t>(c.shape.get("layer", 3))));
        std::copy(orc.back().iqraw.begin(), orc.back().iqraw.end(), iqraw.begin() + static_cast<size_t>(i) * 512);
      }
    }
    std::vector<uint16_t> pooled(static_cast<size_t>(std::max(nvmax, 1u)) * 128);
    {
      Rng r(mix(seed, 0x57));
      for (size_t b = 0; b < pooled.size() / 128; ++b)
        for (int d = 0; d < 128; ++d) {
          float x = static_cast<float>(r.normal() * (adv ? 8.0 : 1.0));
          if (adv && b % 11 == 0) x = 0.f;                                   // an all-zero key: score exactly 0
          if (adv && b % 13 == 5 && b > 0) x = f16_to_f32(pooled[(b - 1) * 128 + d]);   // a duplicate of the previous key: equal scores
          pooled[b * 128 + d] = f32_to_f16(x);
        }
    }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("iqraw", Role::Input, iqraw.size() * 4, bytes_of(iqraw));
    add("qnw", Role::Input, 512, bytes_of(qnw));
    { std::vector<uint8_t> pb(pooled.size() * 2); std::memcpy(pb.data(), pooled.data(), pb.size()); add("pooled", cold ? Role::Weights : Role::Input, pb.size(), pb); }
    add("score", Role::Output, static_cast<size_t>(ncols) * stride * 4);
    add("iqout", Role::Output, static_cast<size_t>(ncols) * 512 * 4);
    const uint32_t groups = std::max(1u, (nvmax + bpw - 1) / bpw);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.iqraw = a[B_IQRAW]; pc.qnw = a[B_QNW]; pc.pooled = a[B_POOL]; pc.score = a[B_SCORE]; pc.iqout = a[B_IQOUT];
      pc.pos0 = p0; pc.score_stride = stride;
      return std::vector<Launch>{Launch::make(pc, groups)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      const std::vector<float> ir = floats_of(host[B_IQRAW]);
      std::vector<uint16_t> pk(pooled.size());
      std::memcpy(pk.data(), host[B_POOL].data(), pk.size() * 2);
      std::vector<float> sc(static_cast<size_t>(ncols) * stride), iqo(static_cast<size_t>(ncols) * 512);
      std::memset(sc.data(), 0xCD, sc.size() * 4);
      std::vector<double> tol(sc.size(), 0.0), itol(iqo.size(), 0.0);
      for (uint32_t i = 0; i < ncols; ++i) {
        std::vector<std::vector<double>> iq(4);
        for (int h = 0; h < 4; ++h) {
          std::vector<double> y = rms_gamma(&ir[static_cast<size_t>(i) * 512 + h * 128], qnw.data(), 128);
          iq[h] = y;
          rope_apply(iq[h], 0, p0 + i);
          for (int d = 0; d < 128; ++d) {
            iqo[static_cast<size_t>(i) * 512 + h * 128 + d] = static_cast<float>(iq[h][d]);
            itol[static_cast<size_t>(i) * 512 + h * 128 + d] = 8e-6 * (d < 64 ? std::fabs(y[d & 31]) + std::fabs(y[(d & 31) + 32]) : std::fabs(y[d])) + 1e-9;
          }
        }
        const uint32_t nv = (p0 + i + 1) / 4;
        for (uint32_t b = 0; b < nv; ++b) {
          double sum = 0, sabs = 0;
          for (int h = 0; h < 4; ++h) {
            double a = 0, aa = 0;
            for (int d = 0; d < 128; ++d) {
              const double t = iq[h][d] * static_cast<double>(f16_to_f32(pk[static_cast<size_t>(b) * 128 + d]));
              a += t; aa += std::fabs(t);
            }
            sum += std::max(a, 0.0);
            sabs += aa;
          }
          sc[static_cast<size_t>(i) * stride + b] = static_cast<float>(sum * 0.08838834764831845);
          tol[static_cast<size_t>(i) * stride + b] = 6e-6 * sabs * 0.08838834764831845 + 1e-9;
        }
      }
      out.expected[B_SCORE] = bytes_of(sc); out.tol[B_SCORE] = tol;
      out.expected[B_IQOUT].assign(iqo.size() * 4, 0xCD);
      out.tol[B_IQOUT].assign(iqo.size(), 0.0);
      // workgroup 0 writes the queries of all columns
      out.expected[B_IQOUT] = bytes_of(iqo); out.tol[B_IQOUT] = itol;
    };
    p.checks = {Check{B_SCORE, Elem::F32, 1e-9, 0.0}, Check{B_IQOUT, Elem::F32, 1e-9, 0.0}};
    auto orcs = std::make_shared<std::vector<AttnOracle>>(orc);
    const std::string kind = c.kind;
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* sc = reinterpret_cast<const float*>(got[B_SCORE].data());
      if (orcs->empty()) {
        for (uint32_t i = 0; i < ncols; ++i) {
          const uint32_t nv = (p0 + i + 1) / 4;
          const std::string m = xcheck(strf("idx_score %s position %u", kind.c_str(), p0 + i), fnv(&sc[static_cast<size_t>(i) * stride], nv * 4));
          if (!m.empty()) return m;
        }
        return {};
      }
      double worst = 0;
      const float* iq = reinterpret_cast<const float*>(got[B_IQOUT].data());
      for (uint32_t i = 0; i < ncols; ++i) {
        const std::vector<float>& want = (*orcs)[i].iq;
        double mx = 0;
        for (float x : want) mx = std::max(mx, std::fabs(static_cast<double>(x)));
        const double tolr = (p0 + i) > 1000 ? 3e-4 : 1e-5;   // the oracle's own RoPE angle error grows with the position (MODEL.md 11.12)
        for (size_t d = 0; d < 512; ++d) {
          const double err = std::fabs(static_cast<double>(iq[static_cast<size_t>(i) * 512 + d]) - want[d]);
          worst = std::max(worst, err / mx);
          if (err > tolr * mx) return strf("oracle indexer_q position %u [%zu]: got %.9g oracle %.9g (max %.4g)", p0 + i, d, static_cast<double>(iq[static_cast<size_t>(i) * 512 + d]), static_cast<double>(want[d]), mx);
        }
      }
      std::fprintf(stderr, "idx_score real layer %lld positions %u..: worst difference of indexer_q to the oracle %.3g of the largest value\n", static_cast<long long>(c.shape.get("layer", 0)), p0, worst);
      return {};
    };
    p.weight_bytes = static_cast<uint64_t>(nvmax) * 256;
    p.note = strf("%u column(s) at position %u: %u blocks, %u workgroups", ncols, p0, nvmax, groups);
    return p;
  };
}
