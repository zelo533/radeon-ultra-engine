// attn_part: chunked attention partials (dense and sparse), GLSL glsl/attn_part.comp; maths docs/MODEL.md 4.7, DESIGN.md 5.3/5.4, review F6.4.
// The kernel writes, per (column, q head, chunk of 64 cells): the chunk max m, the sum l of exp(s - m) and the unnormalised o[256]; attn_merge
// combines them in chunk order. Reference: partial_ref() in double with f16-rounded q, K, V (what the oracle's flash attention reads).
// Tolerances (per element, derived from the data): scores are f32 sums of 256 products, error about 4e-7 * sum|q k|/16 =: e_s; a softmax
// weight then has relative error e_s, so m: e_s + 1e-6, l: 2 e_s l + 1e-6 l, o[d]: (2 e_s + 3e-6) * sum_c p_c |v_c[d]| + 1e-7.
// Row-exactness: the words of the partial of (position, head, chunk) are hashed and must be equal in every variant of the process
// (COLS, heads per workgroup). Dense and sparse shapes. Real data: positions 0..3 of acts/short24 (layer 3, 7, 19, 39): q, K, V from the
// oracle; the GPU partials are merged in double on the host and compared with the oracle's attn_pregate (tolerance 3e-4 of the largest value:
// the oracle runs its flash attention with f16 intermediates, MODEL.md measured 1.1e-4).
// kvq8 = 1 (spec constant 16): K and V are in the 8-bit layout of kernels/support/kv_q8.hpp (the generated f16 cells are quantised on the host; the kernel reads q * d in f32 (exact, no f16
// rounding) and the reference reads the same exact values back, so the tolerances above apply unchanged and the words of a partial stay independent of COLS / HPW / CG / RSC).
// Shape keys: ncols (= cols variant), pos (position of logical column 0), off, sparse, cold (K/V in the cold pool), real, layer.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>

#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/attn_real.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/kv_q8.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t qn, kc, vc, part, sel;
  uint32_t pos0, pad0;
};
enum { B_QN, B_KC, B_VC, B_SEL, B_PART };

void make_cell(uint64_t seed, uint32_t p, bool adv, uint16_t* k, uint16_t* v) {
  Rng r(mix(mix(seed, 0x81), p));
  const double ks = adv ? 4.0 : 1.0, vs = adv ? 3000.0 : 1.0;
  for (int i = 0; i < 512; ++i) k[i] = f32_to_f16(static_cast<float>(r.normal() * ks));
  for (int i = 0; i < 512; ++i) v[i] = f32_to_f16(static_cast<float>(r.normal() * vs));
}

void make_q(uint64_t seed, uint32_t p, bool adv, float* q) {
  Rng r(mix(mix(seed, 0x82), p));
  for (int i = 0; i < 4096; ++i) q[i] = static_cast<float>(r.normal() * (adv ? 4.0 : 1.0));
}

// the selection of a row: 512 distinct blocks of the nv complete ones, ascending
std::vector<uint32_t> make_sel(uint64_t seed, uint32_t p) {
  const uint32_t nv = (p + 1) / 4;
  Rng r(mix(mix(seed, 0x83), p));
  std::set<uint32_t> s;
  s.insert(0);
  s.insert(nv - 1);
  while (s.size() < 512) s.insert(r.below(nv));
  return std::vector<uint32_t>(s.begin(), s.end());
}
}  // namespace

RUE_KERNEL(attn_part) {
  k.doc = "attention chunk partials (m, l, o[256]) over 64-cell chunks, dense or sparse (selected blocks), GQA 16:2, f16 K/V cache, COLS columns";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("hpw", 2, {1, 2, 4, 8}, 2);   // 2 heads per workgroup was the fastest at every context length (bench sweep)
  k.spec_axis("sparse", 3, {0, 1}, 0);
  k.spec_axis("rsc", 5, {0, 1}, 0);            // scores: the 8 cell sums of a wave reduced together (same tree)
  k.spec_axis("cg", 4, {0, 1, 2, 4}, 0);       // dense: columns per workgroup (0 = all), grid y = ceil(cols / cg); the words of a row do not depend on it
  k.spec_axis("kvq8", 16, {0, 1}, 0);          // 1: K / V cache in the 8-bit layout (the shape's data is quantised on the host)
  k.spec_axis("dbg", 15, {0, 1, 2, 4, 8, 16, 32, 3, 7, 15, 63}, 0);   // PROFILING ONLY: parts of the kernel switched off (see the shader); only the variant equal to the shape's dbg runs
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) {   // the defaults (cols 1, dense) must be valid for every shape; they then run that configuration
    const int64_t cols = v.get("cols"), cg = v.get("cg"), ce = v.get("sparse") != 0 ? 1 : ((cg == 0 || cg > cols) ? cols : cg);
    if (v.get("hpw") * ce > 32) return false;   // more than 32 query rows per workgroup do not fit in LDS (the pipeline cannot be created)
    if (v.get("kvq8") != 0 && v.get("cg") >= 2) return false;   // the 8-bit form: cg 0 / 1 (the engine's choices: dense windows of 5 columns and more use hpw 4 with cg 1); the f16 form keeps its full product
    return (v.get("cols") == s.get("ncols", 1) || v.get("cols") == 1) && (v.get("sparse") == s.get("sparse", 0) || v.get("sparse") == 0) && v.get("dbg") == s.get("dbg", 0);
  };
  auto shp = [](int64_t ncols, int64_t pos, int64_t sparse) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", 0}, {"sparse", sparse}}; };
  for (int n : {1, 2, 3, 4, 8, 12, 16}) k.parity_shapes.push_back(shp(n, 100, 0));
  for (int pos : {0, 1, 63, 64, 127, 128, 2050}) k.parity_shapes.push_back(shp(1, pos, 0));
  k.parity_shapes.push_back(shp(8, 60, 0));          // the window crosses the chunk boundary at 64
  k.parity_shapes.push_back(shp(16, 56, 0));         // a wide window across the chunk boundary at 64
  k.parity_shapes.push_back(shp(16, 2040, 0));       // a wide window up to the 33rd chunk
  k.parity_shapes.push_back(shp(4, 2048, 0));        // the 33rd chunk
  { Params s = shp(3, 100, 0); s.set("off", 2); k.parity_shapes.push_back(s); }
  { Params s = shp(1, 100, 0); s.set("off", 5); k.parity_shapes.push_back(s); }
  for (int pos : {2100, 2101, 2102, 2103, 8000}) k.parity_shapes.push_back(shp(1, pos, 1));
  k.parity_shapes.push_back(shp(4, 2100, 1));
  k.parity_shapes.push_back(shp(16, 2100, 1));
  k.parity_shapes.push_back(shp(12, 8001, 1));
  k.parity_shapes.push_back(shp(2, 8001, 1));
  k.parity_shapes.push_back(shp(1, 37999, 1));
  if (have_real()) {
    for (int layer : {3, 7, 19, 39}) k.parity_shapes.push_back(Params{{"ncols", 4}, {"pos", 0}, {"off", 0}, {"sparse", 0}, {"real", 1}, {"layer", layer}});
    k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", 0}, {"off", 3}, {"sparse", 0}, {"real", 1}, {"layer", 3}});
  }
  auto bs = [](int64_t pos, int64_t sparse, int64_t ncols = 1) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", 0}, {"sparse", sparse}, {"cold", 1}}; };
  k.bench_shapes = {bs(99, 0), bs(799, 0), bs(2050, 0), bs(2050, 0, 4), bs(8191, 1), bs(37999, 1), bs(2099, 1)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    const uint32_t ncols = c.variant.u32("cols"), off = static_cast<uint32_t>(c.shape.get("off", 0));
    const bool sparse = c.variant.get("sparse") != 0;
    const uint32_t pos = sparse ? c.shape.u32("pos") : std::min<uint32_t>(c.shape.u32("pos"), 2111u - off - (ncols - 1));   // dense: cells <= 2111 (33 chunks)
    const bool cold = c.shape.get("cold", 0) != 0, real = c.shape.get("real", 0) != 0;
    const bool q8 = c.variant.get("kvq8") != 0;
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0x7777;
    const uint32_t p0 = pos + off;
    const uint32_t nrows = p0 + ncols;
    std::vector<float> qn(static_cast<size_t>(ncols) * 4096);
    std::vector<uint16_t> kc(static_cast<size_t>(nrows) * 512), vc(static_cast<size_t>(nrows) * 512);
    std::vector<uint32_t> sel(static_cast<size_t>(ncols) * 512, 0);
    std::shared_ptr<DenseReal> dr;
    if (!real) {
      for (uint32_t i = 0; i < ncols; ++i) make_q(seed, p0 + i, adv, &qn[static_cast<size_t>(i) * 4096]);
      for (uint32_t q = 0; q < nrows; ++q) make_cell(seed, q, adv, &kc[static_cast<size_t>(q) * 512], &vc[static_cast<size_t>(q) * 512]);
      if (sparse)
        for (uint32_t i = 0; i < ncols; ++i) {
          auto s = make_sel(seed, p0 + i);
          std::copy(s.begin(), s.end(), sel.begin() + static_cast<size_t>(i) * 512);
        }
    } else {
      dr = std::make_shared<DenseReal>(load_dense_real(static_cast<uint32_t>(c.shape.get("layer", 3))));
      for (uint32_t i = 0; i < ncols; ++i) std::copy(dr->q.begin() + static_cast<size_t>(p0 + i) * 4096, dr->q.begin() + static_cast<size_t>(p0 + i + 1) * 4096, qn.begin() + static_cast<size_t>(i) * 4096);
      for (uint32_t q = 0; q < nrows; ++q) {
        std::copy(dr->kc.begin() + static_cast<size_t>(q) * 512, dr->kc.begin() + static_cast<size_t>(q + 1) * 512, kc.begin() + static_cast<size_t>(q) * 512);
        std::copy(dr->vc.begin() + static_cast<size_t>(q) * 512, dr->vc.begin() + static_cast<size_t>(q + 1) * 512, vc.begin() + static_cast<size_t>(q) * 512);
      }
    }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    auto u16bytes = [](const std::vector<uint16_t>& v) { std::vector<uint8_t> b(v.size() * 2); std::memcpy(b.data(), v.data(), b.size()); return b; };
    add("qn", Role::Input, qn.size() * 4, bytes_of(qn));
    std::vector<uint8_t> kbytes = u16bytes(kc), vbytes = u16bytes(vc);
    if (q8) {   // the cells in the 8-bit layout (the last block padded with zero cells); the reference below reads back what the kernel will dequantise
      const uint64_t cells4 = (static_cast<uint64_t>(nrows) + 3) / 4 * 4;
      std::vector<uint16_t> kp(cells4 * 512, 0), vp(cells4 * 512, 0);
      std::copy(kc.begin(), kc.end(), kp.begin());
      std::copy(vc.begin(), vc.end(), vp.begin());
      kbytes.assign(kv8::layer_bytes(cells4), 0);
      vbytes.assign(kv8::layer_bytes(cells4), 0);
      kv8::pack_from_f16(kp.data(), cells4, kbytes.data());
      kv8::pack_from_f16(vp.data(), cells4, vbytes.data());
    }
    add("kc", cold ? Role::Weights : Role::Input, kbytes.size(), kbytes);
    add("vc", cold ? Role::Weights : Role::Input, vbytes.size(), vbytes);
    { std::vector<uint8_t> sb(sel.size() * 4); std::memcpy(sb.data(), sel.data(), sb.size()); add("sel", Role::Input, sb.size(), sb); }
    const size_t part_floats = static_cast<size_t>(ncols) * 16 * kNChunks * kPartStride;
    add("part", Role::Output, part_floats * 4);
    const uint32_t hpw = c.variant.u32("hpw");
    const uint32_t groups = (16 / hpw) * kNChunks;
    const uint32_t cg = c.variant.u32("cg");
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.qn = a[B_QN]; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.sel = a[B_SEL]; pc.part = a[B_PART];
      pc.pos0 = p0;
      return std::vector<Launch>{Launch::make(pc, groups, sparse ? ncols : (cg == 0 || cg >= ncols ? 1u : (ncols + cg - 1) / cg))};
    };
    // ---- reference ----
    struct Ref {
      std::vector<Partial> parts;   // [col][head][chunk]
    };
    auto compute = [=](const std::vector<float>& q, const auto& kcache, const auto& vcache, const std::vector<uint32_t>& sl) {
      Ref r;
      r.parts.resize(static_cast<size_t>(ncols) * 16 * kNChunks);
      for (uint32_t i = 0; i < ncols; ++i)
        for (uint32_t h = 0; h < 16; ++h)
          for (uint32_t ch = 0; ch < kNChunks; ++ch)
            r.parts[(static_cast<size_t>(i) * 16 + h) * kNChunks + ch] = partial_ref(&q[(static_cast<size_t>(i) * 16 + h) * 256], kcache.data(), vcache.data(), h / 8, sparse, p0 + i, ch, sparse ? &sl[static_cast<size_t>(i) * 512] : nullptr);
      return r;
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      std::vector<uint16_t> k16, v16;
      std::vector<float> kf, vf;
      if (q8) {   // what the kernel's loads turn the stored cells into: q * d in f32, exact
        const uint64_t cells4 = (static_cast<uint64_t>(nrows) + 3) / 4 * 4;
        kf.resize(cells4 * 512);
        vf.resize(cells4 * 512);
        kv8::unpack_to_f32(host[B_KC].data(), cells4, kf.data());
        kv8::unpack_to_f32(host[B_VC].data(), cells4, vf.data());
      } else {
        k16.resize(kc.size());
        v16.resize(vc.size());
        std::memcpy(k16.data(), host[B_KC].data(), k16.size() * 2);
        std::memcpy(v16.data(), host[B_VC].data(), v16.size() * 2);
      }
      std::vector<uint32_t> sl(sel.size());
      std::memcpy(sl.data(), host[B_SEL].data(), sl.size() * 4);
      Ref r = q8 ? compute(floats_of(host[B_QN]), kf, vf, sl) : compute(floats_of(host[B_QN]), k16, v16, sl);
      std::vector<float> e(part_floats);
      std::memset(e.data(), 0xCD, e.size() * 4);
      std::vector<double> tol(part_floats, 0.0);
      for (size_t row = 0; row < r.parts.size(); ++row) {
        const Partial& pt = r.parts[row];
        if (!pt.present) continue;
        float* ep = &e[row * kPartStride];
        double* tp = &tol[row * kPartStride];
        const double es = 4e-7 * pt.sabs;
        for (int d = 0; d < 256; ++d) { ep[d] = static_cast<float>(pt.o[d]); tp[d] = (2 * es + 3e-6) * pt.oabs[d] + 1e-7; }
        ep[256] = static_cast<float>(pt.m); tp[256] = es + 1e-6;
        ep[257] = static_cast<float>(pt.l); tp[257] = (2 * es + 1e-6) * pt.l;
        // [258], [259] are padding: never written (poison)
      }
      out.expected[B_PART].resize(part_floats * 4);
      std::memcpy(out.expected[B_PART].data(), e.data(), part_floats * 4);
      out.tol[B_PART] = tol;
    };
    p.checks = {Check{B_PART, Elem::F32, 1e-9, 0.0}};
    const std::string kind = c.kind;
    const std::string kind_s = c.kind;
    const uint32_t c_off = off;
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      const float* pt = reinterpret_cast<const float*>(got[B_PART].data());
      if (std::getenv("RUE_PART_HASH") != nullptr && !real) {   // bit-exactness A/B between two builds of the kernel: one hash per run over every written partial word
        uint64_t agg = 0xcbf29ce484222325ull;
        for (uint32_t i = 0; i < ncols; ++i)
          for (uint32_t h = 0; h < 16; ++h)
            for (uint32_t ch = 0; ch < kNChunks; ++ch) {
              const uint32_t pp = p0 + i;
              const bool present = sparse ? (ch < 32 || ((pp + 1) & 3) != 0) : ch * 64 <= pp;
              if (present) agg = fnv(&pt[((static_cast<size_t>(i) * 16 + h) * kNChunks + ch) * kPartStride], 258 * 4, agg);
            }
        std::fprintf(stderr, "part_hash cols=%u pos=%u off=%u sparse=%d kind=%s hash=%016llx\n", ncols, p0, static_cast<uint32_t>(c_off), sparse ? 1 : 0, kind_s.c_str(), static_cast<unsigned long long>(agg));
      }
      for (uint32_t i = 0; i < ncols; ++i)
        for (uint32_t h = 0; h < 16; ++h)
          for (uint32_t ch = 0; ch < kNChunks; ++ch) {
            const uint32_t pp = p0 + i;
            const bool present = sparse ? (ch < 32 || ((pp + 1) & 3) != 0) : ch * 64 <= pp;
            if (!present) continue;
            const uint64_t hh = fnv(&pt[((static_cast<size_t>(i) * 16 + h) * kNChunks + ch) * kPartStride], 258 * 4);
            if (!real) {
              const std::string m = xcheck(strf("attn_part %s%s sparse=%d position %u head %u chunk %u", kind.c_str(), q8 ? " q8" : "", sparse ? 1 : 0, pp, h, ch), hh);
              if (!m.empty()) return m;
            }
          }
      if (real) {
        // merge the GPU partials in double and compare with the oracle's attn_pregate
        double worst = 0;
        for (uint32_t i = 0; i < ncols; ++i) {
          std::vector<float> got_o(4096);
          for (uint32_t h = 0; h < 16; ++h) {
            std::vector<Partial> parts(kNChunks);
            for (uint32_t ch = 0; ch < kNChunks; ++ch) {
              if (ch * 64 > p0 + i) continue;
              const float* q = &pt[((static_cast<size_t>(i) * 16 + h) * kNChunks + ch) * kPartStride];
              parts[ch].present = true;
              parts[ch].o.assign(q, q + 256);
              parts[ch].m = q[256];
              parts[ch].l = q[257];
            }
            std::vector<double> o = merge_ref(parts);
            for (int d = 0; d < 256; ++d) got_o[h * 256 + d] = static_cast<float>(o[d]);
          }
          const std::vector<float>& want = dr->o[p0 + i].pregate;
          double mx = 0;
          for (float x : want) mx = std::max(mx, std::fabs(static_cast<double>(x)));
          for (size_t d = 0; d < 4096; ++d) {
            const double err = std::fabs(static_cast<double>(got_o[d]) - want[d]);
            worst = std::max(worst, err / mx);
            if (err > (q8 ? 2e-2 : 3e-4) * mx) return strf("oracle attn_pregate position %u [%zu]: got %.9g oracle %.9g (max %.4g)", p0 + i, d, static_cast<double>(got_o[d]), static_cast<double>(want[d]), mx);
          }
        }
        std::fprintf(stderr, "attn_part real layer %lld position %u..%u: worst difference to the oracle's attn_pregate %.3g of the largest value\n", static_cast<long long>(c.shape.get("layer", 0)), p0, p0 + ncols - 1, worst);
      }
      (void)host;
      return {};
    };
    // bytes of K and V the kernel streams: every visible cell of both kv heads (hpw < 8 re-reads the second group member from L2)
    const uint64_t cells = sparse ? 2048 + ((p0 + 1) & 3) : (static_cast<uint64_t>(p0) + 1);
    p.weight_bytes = cells * (q8 ? 2ull * kv8::kCellRecordBytes : 2048ull);
    p.note = strf("%u column(s) at position %u (%s), %llu cells, %u heads per workgroup", ncols, p0, sparse ? "sparse" : "dense", static_cast<unsigned long long>(cells), hpw);
    return p;
  };
}
