// pf_attn_dense / pf_attn_sparse: flash attention of a chunk of T tokens on the matrix cores (GLSL glsl/pf_attn.comp, one shader, SPARSE spec constant;
// design docs/DESIGN-prefill.md 6, experiment P5; the decode kernels' maths: attn_part + attn_merge, MODEL.md 4.7).
// Row t of the chunk is position pos0 + t. Dense domain: rows with p <= 2050 (every cell 0..p); sparse domain: rows with p >= 2051 (selected blocks of
// the row + its tail cells; the 16 rows of a tile read the union of their selections). Rows outside the kernel's domain must stay untouched (checked).
// Inputs: q (f16, already normalised and roped: pf_kv output), K/V cache f16, the raw projection (gate), for sparse the row selection (sticky model of
// pf_common.hpp) and its tile unions. Output: act32 [T][4096] of u = (o / l) * sigmoid(gate) and u in floats (test tap).
// Reference: double precision, q / K / V as f16 values. Tolerance per element: (6e-4 + 3 e_s) * sum_c p_c |v_c[d]| / l * sigmoid + 1e-7, e_s = 4e-7 * max_c sum |q k| / 16
// (P is rounded to f16 before the V product: relative error 2^-12 per weight). The worst measured error is printed.
// pf_attn2 only: kvq8 = 1 (spec constant 16): K and V are in the 8-bit layout of kernels/support/kv_q8.hpp (the generated f16 cells are quantised on the host; the tile loader dequantises
// f16(q * d) before the cells go to LDS, so the reference reads the dequantised cells back and every tolerance above applies unchanged).
// Shape keys: pos (position of row 0), t (rows), chk (rows compared with the reference, spread over the chunk; all when t <= chk), ov (sticky period; sparse).
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/pf_common.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::pf;

namespace {
struct PC {
  uint64_t qn, kc, vc, qraw, oq, od, os, opre, ublk, umask, ucount;
  uint32_t pos0, T, ucap, pad0;
};
enum { B_QN, B_KC, B_VC, B_QRAW, B_UBLK, B_UMASK, B_UCNT, B_OQ, B_OD, B_OS, B_OPRE };

void define(KernelDef& k, bool sparse, bool v2 = false) {
  k.shader = v2 ? "pf_attn2" : "pf_attn";
  k.spec_axis("sparse_c", 1, {sparse ? 1 : 0}, sparse ? 1 : 0);
  if (v2) {   // pf_attn2: wave32, one head = two waves (dims split), 16 waves per workgroup
    k.spec_axis("wave_c", 2, {32}, 32);
    k.subgroup_axis("wave", {32}, 32);
    k.spec_axis("wg", 0, {512}, 512);
    k.spec_axis("abl", 3, {0, 1, 2, 3, 4, 8, 15, 16, 32, 64, 128, 192}, 0);
    k.spec_axis("pipe", 4, {1, 2, 4, 8}, 2);
    k.spec_axis("kvq8", 16, {0, 1}, 0);   // 1: K / V cache in the 8-bit layout
    k.valid = [](const Params& v, const Params&) {
      if (v.get("kvq8") != 0 && ((v.get("abl") != 0 && v.get("abl") != 64 && v.get("abl") != 128) || (v.get("pipe") != 2 && v.get("pipe") != 4))) return false;   // the 8-bit form: the real kernel and two ablations, the engine's pipe depth and the next
      return v.get("wave") == v.get("wave_c") && v.get("wg") == 16 * v.get("wave");
    };
  } else {
    k.spec_axis("wave_c", 2, {32, 64}, 64);
    k.subgroup_axis("wave", {32, 64}, 64);
    k.spec_axis("wg", 0, {256, 512}, 512);
    k.spec_axis("abl", 3, {0, 8, 27, 128}, 0);
    k.valid = [](const Params& v, const Params&) { return v.get("wave") == v.get("wave_c") && v.get("wg") == 8 * v.get("wave"); };
  }
  auto shp = [](int64_t pos, int64_t t) { return Params{{"pos", pos}, {"t", t}, {"chk", 12}}; };
  if (!sparse) {
    for (auto s : {std::pair{0, 1}, {0, 16}, {0, 17}, {0, 100}, {100, 50}, {1500, 70}, {2030, 40}, {2048, 3}, {3, 33}}) k.parity_shapes.push_back(shp(s.first, s.second));
    k.bench_shapes = {shp(0, 2048), shp(0, 512), shp(1536, 512), shp(1024, 1024)};
  } else {
    for (auto s : {std::pair{2051, 1}, {2051, 16}, {2040, 40}, {2100, 17}, {2048, 20}, {8000, 33}, {8191, 48}, {20000, 20}}) k.parity_shapes.push_back(shp(s.first, s.second));
    k.bench_shapes = {shp(8192, 2048), shp(36864, 2048), shp(36864, 512), shp(129024, 1024)};
  }
  for (auto& s : k.bench_shapes) s.set("cold", 1);
  k.kinds = {"random", "adversarial"};

  k.generate = [sparse](const GenCtx& c) {
    const uint32_t pos0 = c.shape.u32("pos"), T = c.shape.u32("t"), chk = c.shape.u32("chk");
    const bool adv = c.kind == "adversarial", cold = c.shape.get("cold", 0) != 0, q8 = c.variant.get("kvq8", 0) != 0;
    const uint64_t seed = hash_str(c.kind) ^ 0xA77A;
    const uint32_t ncell = pos0 + T, Tpad = (T + 15) / 16 * 16, ntile = (T + 15) / 16;
    // ---- data ----
    std::vector<uint16_t> qn(static_cast<size_t>(Tpad) * 4096, 0), kc(static_cast<size_t>(ncell) * 512), vc(static_cast<size_t>(ncell) * 512);
    fast_f16(qn, 0, static_cast<size_t>(T) * 4096, mix(seed, 1), adv ? 3.0 : 1.0);
    fast_f16(kc, 0, kc.size(), mix(seed, 2), 1.0);
    fast_f16(vc, 0, vc.size(), mix(seed, 3), adv ? 300.0 : 1.0);
    if (adv) {   // keys whose size keeps growing: the running maximum moves over many tiles (exercises the lazy rescale), a few large "sink" keys
      for (uint32_t cl = 0; cl < ncell; ++cl) {
        const float sc = 1.0f + 3.0f * static_cast<float>(cl % 211) / 211.0f + (cl % 997 == 3 ? 6.0f : 0.0f);
        for (int d = 0; d < 512; ++d) kc[static_cast<size_t>(cl) * 512 + d] = f32_to_f16(f16_to_f32(kc[static_cast<size_t>(cl) * 512 + d]) * sc);
      }
    }
    std::vector<float> qraw(static_cast<size_t>(T) * 8192, 0.f);
    {
      std::vector<uint16_t> gtmp(static_cast<size_t>(T) * 8192);
      fast_f16(gtmp, 0, gtmp.size(), mix(seed, 4), 2.0);
      for (size_t i = 0; i < qraw.size(); ++i) qraw[i] = f16_to_f32(gtmp[i]);
    }
    std::vector<uint32_t> sel;
    Union un;
    if (sparse) {
      Sticky m;
      m.seed = mix(seed, 5);
      m.period = static_cast<uint32_t>(c.shape.get("ov", 24));
      sel = sticky_selection(m, pos0, T);
      un = build_union(sel.data(), pos0, T);
      std::fprintf(stderr, "pf_attn_sparse selection: pos %u rows %u period %u: successive-row overlap %.3f, mean union %.1f blocks per 16-row tile (%.3f x 512)\n", pos0, T, m.period, sel_overlap(sel, T), (T + 15) / 16 ? static_cast<double>(un.total) / ((T + 15) / 16) : 0.0, static_cast<double>(un.total) / ((T + 15) / 16) / 512.0);
      std::fprintf(stderr, "pf_attn_sparse union / 512 by tile height: 1 row %.3f, 4 rows %.3f, 8 rows %.3f, 16 rows %.3f, 32 rows %.3f\n", union_ratio(sel, pos0, T, 1), union_ratio(sel, pos0, T, 4), union_ratio(sel, pos0, T, 8), union_ratio(sel, pos0, T, 16), union_ratio(sel, pos0, T, 32));
    } else {
      un.blk.assign(kUCap, 0); un.mask.assign(kUCap, 0); un.count.assign(1, 0);
    }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    auto u16b = [](const std::vector<uint16_t>& v) { std::vector<uint8_t> b(v.size() * 2); std::memcpy(b.data(), v.data(), b.size()); return b; };
    auto u32b = [](const std::vector<uint32_t>& v) { std::vector<uint8_t> b(v.size() * 4); std::memcpy(b.data(), v.data(), b.size()); return b; };
    add("qn", Role::Input, qn.size() * 2, u16b(qn));
    if (q8) {   // the cells in the 8-bit layout; the reference then reads back what the kernel dequantises
      const uint64_t cells4 = (static_cast<uint64_t>(ncell) + 3) / 4 * 4;
      std::vector<uint16_t> kp(cells4 * 512, 0), vp(cells4 * 512, 0);
      std::copy(kc.begin(), kc.end(), kp.begin());
      std::copy(vc.begin(), vc.end(), vp.begin());
      std::vector<uint8_t> kb(kv8::layer_bytes(cells4), 0), vb(kv8::layer_bytes(cells4), 0);
      kv8::pack_from_f16(kp.data(), cells4, kb.data());
      kv8::pack_from_f16(vp.data(), cells4, vb.data());
      add("kc", cold ? Role::Weights : Role::Input, kb.size(), kb);
      add("vc", cold ? Role::Weights : Role::Input, vb.size(), vb);
      kv8::unpack_to_f16(kb.data(), cells4, kp.data());
      kv8::unpack_to_f16(vb.data(), cells4, vp.data());
      std::copy(kp.begin(), kp.begin() + static_cast<std::ptrdiff_t>(kc.size()), kc.begin());
      std::copy(vp.begin(), vp.begin() + static_cast<std::ptrdiff_t>(vc.size()), vc.begin());
    } else {
      add("kc", cold ? Role::Weights : Role::Input, kc.size() * 2, u16b(kc));
      add("vc", cold ? Role::Weights : Role::Input, vc.size() * 2, u16b(vc));
    }
    add("qraw", Role::Input, qraw.size() * 4, bytes_of(qraw));
    add("ublk", Role::Input, un.blk.size() * 4, u32b(un.blk));
    add("umask", Role::Input, un.mask.size() * 4, u32b(un.mask));
    add("ucount", Role::Input, un.count.size() * 4, u32b(un.count));
    add("oq", Role::Output, static_cast<size_t>(T) * 4096);
    add("od", Role::Output, static_cast<size_t>(T) * 128 * 4);
    add("os", Role::Output, static_cast<size_t>(T) * 256 * 4);
    add("opre", Role::Output, static_cast<size_t>(T) * 4096 * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.qn = a[B_QN]; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.qraw = a[B_QRAW]; pc.oq = a[B_OQ]; pc.od = a[B_OD]; pc.os = a[B_OS]; pc.opre = a[B_OPRE];
      pc.ublk = a[B_UBLK]; pc.umask = a[B_UMASK]; pc.ucount = a[B_UCNT];
      pc.pos0 = pos0; pc.T = T; pc.ucap = kUCap;
      return std::vector<Launch>{Launch::make(pc, ntile, 2)};
    };
    // the rows this kernel owns
    auto in_domain = [=](uint32_t t) { const uint32_t pp = pos0 + t; return sparse ? pp > kDenseMaxPos : pp <= kDenseMaxPos; };
    uint32_t nrows_dom = 0;
    for (uint32_t t = 0; t < T; ++t) nrows_dom += in_domain(t) ? 1 : 0;
    p.reference = [](const Blobs&, unsigned, Reference&) {};   // everything is checked by validate (outputs have no single expected value)
    auto sel_sh = std::make_shared<std::vector<uint32_t>>(std::move(sel));
    auto data = std::make_shared<std::array<std::vector<uint16_t>, 3>>();
    (*data)[0] = std::move(qn); (*data)[1] = std::move(kc); (*data)[2] = std::move(vc);
    auto qraw_sh = std::make_shared<std::vector<float>>(std::move(qraw));
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* opre = reinterpret_cast<const float*>(got[B_OPRE].data());
      const int8_t* oq = reinterpret_cast<const int8_t*>(got[B_OQ].data());
      const float* od = reinterpret_cast<const float*>(got[B_OD].data());
      const int32_t* os = reinterpret_cast<const int32_t*>(got[B_OS].data());
      double worst_rel = 0, worst_tol = 0;
      uint32_t nchecked = 0;
      // sampled rows of the domain
      std::vector<uint32_t> dom;
      for (uint32_t t = 0; t < T; ++t) if (in_domain(t)) dom.push_back(t);
      for (uint32_t t = 0; t < T; ++t) {
        const float* row = opre + static_cast<size_t>(t) * 4096;
        if (!in_domain(t)) {
          for (int i = 0; i < 4096; ++i) { uint32_t w; std::memcpy(&w, &row[i], 4); if (w != 0xCDCDCDCDu) return strf("row %u (position %u) is outside the kernel's domain but was written", t, pos0 + t); }
          continue;
        }
        std::string why;
        if (!act32_valid(row, 4096, oq + static_cast<size_t>(t) * 4096, od + static_cast<size_t>(t) * 128, os + static_cast<size_t>(t) * 256, &why))
          return strf("row %u: act32 output invalid: %s", t, why.c_str());
      }
      const size_t nd = dom.size();
      const size_t step = nd <= chk ? 1 : nd / chk;
      for (size_t di = 0; di < nd; di += step) {
        const uint32_t t = dom[di], pp = pos0 + t;
        const std::vector<uint32_t> cells = sparse ? sparse_cells(pp, &(*sel_sh)[static_cast<size_t>(t) * 512]) : dense_cells(pp);
        const RowRef ref = attn_row_ref(&(*data)[0][static_cast<size_t>(t) * 4096], (*data)[1].data(), (*data)[2].data(), &(*qraw_sh)[static_cast<size_t>(t) * 8192], cells, q8);
        const float* row = opre + static_cast<size_t>(t) * 4096;
        double mx = 0;
        for (int i = 0; i < 4096; ++i) mx = std::max(mx, std::fabs(ref.u[i]));
        for (int i = 0; i < 4096; ++i) {
          const double err = std::fabs(static_cast<double>(row[i]) - ref.u[i]);
          worst_rel = std::max(worst_rel, err / mx);
          worst_tol = std::max(worst_tol, err / ref.mag[i]);
          if (!(err <= ref.mag[i])) return strf("row %u (position %u) head %d dim %d: got %.9g want %.9g (|err| %.3g, tolerance %.3g, row max %.4g)", t, pp, i / 256, i % 256, static_cast<double>(row[i]), ref.u[i], err, ref.mag[i], mx);
        }
        ++nchecked;
      }
      std::fprintf(stderr, "%s pos %u rows %u: %u rows vs the double reference, worst error %.3g of the row max (%.3g of the tolerance)\n", sparse ? "pf_attn_sparse" : "pf_attn_dense", pos0, T, nchecked, worst_rel, worst_tol);
      return {};
    };
    // bytes of K/V the kernel streams: dense: the cells every tile reads (up to its last row), sparse: the union of every tile
    uint64_t cells = 0;
    if (sparse) cells = un.total * 4; else for (uint32_t tl = 0; tl < ntile; ++tl) cells += std::min<uint64_t>(pos0 + std::min(tl * 16 + 15, T - 1) + 1, kDenseMaxPos + 1);
    p.weight_bytes = cells * (q8 ? 2ull * kv8::kCellRecordBytes : 2048ull);   // K and V, both heads (the two heads are separate workgroups; per-head traffic is half)
    double flops = 0;
    for (uint32_t t = 0; t < T; ++t) if (in_domain(t)) flops += 16.0 * 4.0 * 256.0 * (sparse ? 2051.0 : static_cast<double>(pos0 + t + 1));
    p.note = strf("%s rows %u..%u (%u in domain), %llu cells read, %.3g GFLOP useful%s", sparse ? "sparse" : "dense", pos0, pos0 + T - 1, nrows_dom, static_cast<unsigned long long>(cells), flops * 1e-9,
                  sparse ? strf(", mean union %.0f blocks per tile (%.2f x 512), mean row overlap %.3f", ntile ? static_cast<double>(un.total) / ntile : 0.0, ntile ? static_cast<double>(un.total) / ntile / 512.0 : 0.0, sel_sh->empty() ? 0.0 : sel_overlap(*sel_sh, T)).c_str() : "");
    return p;
  };
}
}  // namespace

RUE_KERNEL(pf_attn_dense) {
  k.doc = "prefill flash attention (matrix cores), dense rows (p <= 2050): 16 rows x 8 heads per K/V tile, act32 output of (o/l)*sigmoid(gate)";
  define(k, false);
}
RUE_KERNEL(pf_attn2_dense) {
  k.doc = "pf_attn2 (wave32, head = two waves splitting the dims, softmax split by rows): dense rows (p <= 2050)";
  define(k, false, true);
}
RUE_KERNEL(pf_attn2_sparse) {
  k.doc = "pf_attn2 (wave32, head = two waves splitting the dims, softmax split by rows): sparse rows (p >= 2051), union tiles";
  define(k, true, true);
}
RUE_KERNEL(pf_attn_sparse) {
  k.doc = "prefill flash attention (matrix cores), sparse rows (p >= 2051): each 16-row tile reads the union of its rows' selected blocks, per-row masks";
  define(k, true);
}
