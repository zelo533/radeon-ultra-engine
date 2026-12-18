// attn_merge: combine the chunk partials of every (column, head) in chunk order, divide by the softmax sum, times sigmoid(gate), act32
// (GLSL glsl/attn_merge.comp; MODEL.md 4.7 attn_pregate / attn_gated; DESIGN.md 5.3 Q5). The input partials are synthetic (any values:
// the merge is a pure function; chunks the row does not use hold NaN, so reading one fails the test) or computed by the CPU reference from the real K/V of
// the oracle (positions 0..3, layers 3, 7, 19, 39), then the output is compared with the oracle's attn_pregate and attn_gated (3e-4 of the largest value).
// Checks: floats against the double reference (tolerance 4e-6 * sum_i w_i |o_i| / L), act32 validity against the GPU's own floats, row-exactness hash.
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/attn_real.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t part, qraw, oq, od, os, opre, ogated;
  uint32_t pos0, pad0;
};
enum { B_PART, B_QRAW, B_OQ, B_OD, B_OS, B_OPRE, B_OGATED };
}  // namespace

RUE_KERNEL(attn_merge) {
  k.doc = "attention merge: partials -> o * sigmoid(gate) as act32 [COLS][4096] (dense: chunks 0..p/64, sparse: 32 + tail)";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("sparse", 2, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) {   // the defaults (cols 1, dense) must be valid for every shape; they then run that configuration
    return (v.get("cols") == s.get("ncols", 1) || v.get("cols") == 1) && (v.get("sparse") == s.get("sparse", 0) || v.get("sparse") == 0);
  };
  auto shp = [](int64_t ncols, int64_t pos, int64_t sparse) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", 0}, {"sparse", sparse}}; };
  for (int n : {1, 2, 3, 4, 8, 12, 16}) k.parity_shapes.push_back(shp(n, 100, 0));
  for (int pos : {0, 63, 64, 2050}) k.parity_shapes.push_back(shp(1, pos, 0));
  k.parity_shapes.push_back(shp(8, 60, 0));
  for (int pos : {2100, 2101, 2102, 2103, 37999}) k.parity_shapes.push_back(shp(1, pos, 1));
  k.parity_shapes.push_back(shp(4, 2100, 1));
  k.parity_shapes.push_back(shp(16, 2100, 1));
  if (have_real())
    for (int layer : {3, 7, 19, 39}) k.parity_shapes.push_back(Params{{"ncols", 4}, {"pos", 0}, {"off", 0}, {"sparse", 0}, {"real", 1}, {"layer", layer}});
  k.bench_shapes = {shp(1, 99, 0), shp(1, 799, 0), shp(1, 2050, 0), shp(4, 2050, 0), shp(1, 8191, 1), shp(1, 37999, 1)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    const uint32_t ncols = c.variant.u32("cols"), off = static_cast<uint32_t>(c.shape.get("off", 0));
    const bool sparse = c.variant.get("sparse") != 0;
    const uint32_t pos = sparse ? c.shape.u32("pos") : std::min<uint32_t>(c.shape.u32("pos"), 2111u - off - (ncols - 1));   // dense: cells <= 2111 (33 chunks)
    const bool real = c.shape.get("real", 0) != 0;
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0x9999;
    const uint32_t p0 = pos + off;
    const size_t pf = static_cast<size_t>(ncols) * 16 * kNChunks * kPartStride;
    std::vector<float> part(pf, std::nanf(""));
    std::vector<float> qraw(static_cast<size_t>(ncols) * 8192);
    std::vector<Partial> parts(static_cast<size_t>(ncols) * 16 * kNChunks);
    std::shared_ptr<DenseReal> dr;
    auto nchunks = [sparse](uint32_t pp) { return sparse ? 32u + (((pp + 1) & 3) != 0 ? 1u : 0u) : (pp >> 6) + 1u; };
    if (!real) {
      for (uint32_t i = 0; i < ncols; ++i) {
        Rng rg(mix(mix(seed, 0x91), p0 + i));
        for (int d = 0; d < 8192; ++d) qraw[static_cast<size_t>(i) * 8192 + d] = static_cast<float>(rg.normal() * (adv ? 8.0 : 2.0));
        for (uint32_t h = 0; h < 16; ++h)
          for (uint32_t ch = 0; ch < nchunks(p0 + i); ++ch) {
            Rng r(mix(mix(mix(seed, 0x92), p0 + i), h * 64 + ch));
            Partial& pt = parts[(static_cast<size_t>(i) * 16 + h) * kNChunks + ch];
            pt.present = true;
            pt.m = r.normal() * (adv ? 40.0 : 3.0);
            pt.l = r.uniform(1.0, 40.0);
            pt.o.resize(256);
            for (auto& x : pt.o) x = r.normal() * pt.l * (adv ? 1000.0 : 1.0);
          }
      }
    } else {
      dr = std::make_shared<DenseReal>(load_dense_real(static_cast<uint32_t>(c.shape.get("layer", 3))));
      for (uint32_t i = 0; i < ncols; ++i) {
        std::copy(dr->o[p0 + i].qfull.begin(), dr->o[p0 + i].qfull.end(), qraw.begin() + static_cast<size_t>(i) * 8192);
        for (uint32_t h = 0; h < 16; ++h)
          for (uint32_t ch = 0; ch < nchunks(p0 + i); ++ch)
            parts[(static_cast<size_t>(i) * 16 + h) * kNChunks + ch] = partial_ref(&dr->q[static_cast<size_t>(p0 + i) * 4096 + h * 256], dr->kc.data(), dr->vc.data(), h / 8, false, p0 + i, ch, nullptr);
      }
    }
    for (size_t row = 0; row < parts.size(); ++row)
      if (parts[row].present) {
        float* q = &part[row * kPartStride];
        for (int d = 0; d < 256; ++d) q[d] = static_cast<float>(parts[row].o[d]);
        q[256] = static_cast<float>(parts[row].m);
        q[257] = static_cast<float>(parts[row].l);
      }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("part", Role::Input, pf * 4, bytes_of(part));
    add("qraw", Role::Input, qraw.size() * 4, bytes_of(qraw));
    add("oq", Role::Output, static_cast<size_t>(ncols) * 4096);
    add("od", Role::Output, static_cast<size_t>(ncols) * 128 * 4);
    add("os", Role::Output, static_cast<size_t>(ncols) * 256 * 4);
    add("opre", Role::Output, static_cast<size_t>(ncols) * 4096 * 4);
    add("ogated", Role::Output, static_cast<size_t>(ncols) * 4096 * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.part = a[B_PART]; pc.qraw = a[B_QRAW]; pc.oq = a[B_OQ]; pc.od = a[B_OD]; pc.os = a[B_OS]; pc.opre = a[B_OPRE]; pc.ogated = a[B_OGATED];
      pc.pos0 = p0;
      return std::vector<Launch>{Launch::make(pc, 16, ncols)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      const std::vector<float> pa = floats_of(host[B_PART]), qr = floats_of(host[B_QRAW]);
      std::vector<float> pre(static_cast<size_t>(ncols) * 4096), gated(pre.size());
      std::vector<double> tp(pre.size()), tg(pre.size());
      for (uint32_t i = 0; i < ncols; ++i)
        for (uint32_t h = 0; h < 16; ++h) {
          const uint32_t nch = nchunks(p0 + i);
          const float* base = &pa[(static_cast<size_t>(i) * 16 + h) * kNChunks * kPartStride];
          double M = -1e300;
          for (uint32_t ch = 0; ch < nch; ++ch) M = std::max(M, static_cast<double>(base[ch * kPartStride + 256]));
          double L = 0;
          std::vector<double> o(256, 0.0), oa(256, 0.0);
          for (uint32_t ch = 0; ch < nch; ++ch) {
            const double w = std::exp(static_cast<double>(base[ch * kPartStride + 256]) - M);
            L += w * base[ch * kPartStride + 257];
            for (int d = 0; d < 256; ++d) { o[d] += w * base[ch * kPartStride + d]; oa[d] += w * std::fabs(static_cast<double>(base[ch * kPartStride + d])); }
          }
          for (int d = 0; d < 256; ++d) {
            const size_t ix = static_cast<size_t>(i) * 4096 + h * 256 + d;
            const double ov = o[d] / L;
            const double gate = qr[static_cast<size_t>(i) * 8192 + h * 512 + 256 + d];
            pre[ix] = static_cast<float>(ov);
            gated[ix] = static_cast<float>(ov * sigmoid_d(gate));
            tp[ix] = 6e-6 * (oa[d] / L) + 1e-9;
            tg[ix] = tp[ix] * sigmoid_d(gate) + 2e-6 * std::fabs(gated[ix]);
          }
        }
      out.expected[B_OPRE] = bytes_of(pre); out.tol[B_OPRE] = tp;
      out.expected[B_OGATED] = bytes_of(gated); out.tol[B_OGATED] = tg;
    };
    p.checks = {Check{B_OPRE, Elem::F32, 1e-9, 0.0}, Check{B_OGATED, Elem::F32, 1e-9, 0.0}};
    const std::string kind = c.kind;
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const std::vector<float> fl = floats_of(got[B_OGATED]);
      const int8_t* q = reinterpret_cast<const int8_t*>(got[B_OQ].data());
      const float* d = reinterpret_cast<const float*>(got[B_OD].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[B_OS].data());
      for (uint32_t i = 0; i < ncols; ++i) {
        std::string why;
        if (!act32_valid(&fl[static_cast<size_t>(i) * 4096], 4096, q + static_cast<size_t>(i) * 4096, d + static_cast<size_t>(i) * 128, s + static_cast<size_t>(i) * 256, &why)) return strf("act32 of column %u: %s", i, why.c_str());
        if (!real) {
          uint64_t h = fnv(&q[static_cast<size_t>(i) * 4096], 4096);
          h = fnv(&d[static_cast<size_t>(i) * 128], 512, h);
          h = fnv(&s[static_cast<size_t>(i) * 256], 1024, h);
          h = fnv(&fl[static_cast<size_t>(i) * 4096], 16384, h);
          const std::string m = xcheck(strf("attn_merge %s sparse=%d position %u", kind.c_str(), sparse ? 1 : 0, p0 + i), h);
          if (!m.empty()) return m;
        }
      }
      if (real) {
        double worst = 0;
        const std::vector<float> pre = floats_of(got[B_OPRE]);
        for (uint32_t i = 0; i < ncols; ++i) {
          const AttnOracle& o = dr->o[p0 + i];
          for (int w = 0; w < 2; ++w) {
            const float* g = w ? &fl[static_cast<size_t>(i) * 4096] : &pre[static_cast<size_t>(i) * 4096];
            const std::vector<float>& want = w ? o.gated : o.pregate;
            double mx = 0;
            for (float x : want) mx = std::max(mx, std::fabs(static_cast<double>(x)));
            for (size_t dd = 0; dd < 4096; ++dd) {
              const double err = std::fabs(static_cast<double>(g[dd]) - want[dd]);
              worst = std::max(worst, err / mx);
              if (err > 3e-4 * mx) return strf("oracle %s position %u [%zu]: got %.9g oracle %.9g (max %.4g)", w ? "attn_gated" : "attn_pregate", p0 + i, dd, static_cast<double>(g[dd]), static_cast<double>(want[dd]), mx);
            }
          }
        }
        std::fprintf(stderr, "attn_merge real layer %lld: worst difference to the oracle's attn_pregate / attn_gated %.3g of the largest value\n", static_cast<long long>(c.shape.get("layer", 0)), worst);
      }
      return {};
    };
    p.weight_bytes = static_cast<uint64_t>(ncols) * 16 * nchunks(p0 + ncols - 1) * 1040;
    p.note = strf("%u column(s) at position %u, %u chunks", ncols, p0, nchunks(p0 + ncols - 1));
    return p;
  };
}
