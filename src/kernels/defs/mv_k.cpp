// mv_k: dense mat-vec for Q8_0 / Q4_K / Q5_K / Q6_K weights against act32 activations (GLSL: glsl/mv_k.comp, decoders
// glsl/include/dec_k.glsl). Variant axes: workgroup size, lanes per row, TYPE, COLS (1..8 columns), UNR (units in
// flight per lane), LAYOUT (0 = GGUF blocks, 1 = LTL-K, src/quant/ltl_k.hpp), NMAT (matrices per dispatch), RED, wave size.
// Shapes: rows, k, nmat (matrices in the table, equal to the NMAT variant), skew (matrix m has rows + skew*5*m rows),
// ring (0 = plain output [col][row]; else ring slots of that length, pos given), pos.
//
// Checks: (T1) every output within 1e-5 of the sum of |terms| of a double-precision reference built from the CPU decoders
// (src/quant) and the dequantised act32 input; (T0, kind "exact") d = 1 and small integers: the result is an exact integer and
// must match bit for bit; (rowexact, kinds random and exact, butterfly reduction) the output equals a CPU emulation that
// mirrors the shader's float operations one by one, for every COLS; every column that holds the same input as column 0 must
// give the identical words. Kind "adversarial": extreme quants and scales, T1 only.
// Also registered here: mv_kreal, the same shader on real tensors of the model (RUE_MODEL) and real activations (RUE_ORACLE).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>

#include "kernels/defs/mv_host.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/ltl_k.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

namespace {

struct KCfg {
  int ty = kQ4K, layout = 0;
  uint32_t K = 2048, cols = 1, lpr = 32, wg = 128, red = 0, ring = 0, pos = 30, out = 0, chunk = 1;   // chunk = matrices per dispatch (variant NMAT, or 1)
  uint32_t vl = 0;                                     // 16: virtual lanes (variant VL): lpr = 32 lanes produce the bits of 16 lanes per row
  uint32_t epi = 0;                                    // 1: residual write-back epilogue (variant EPI): rows = 2048, buffers rin / lo / rout
  std::shared_ptr<std::vector<float>> epi_rin = std::make_shared<std::vector<float>>(), epi_lo = std::make_shared<std::vector<float>>();   // [cols][8192], [cols][260]
  std::vector<uint32_t> rows;                          // per matrix
  std::shared_ptr<std::vector<std::vector<uint8_t>>> gguf = std::make_shared<std::vector<std::vector<uint8_t>>>();   // per matrix, GGUF layout
  std::vector<Act32> acts;                             // per column (acts[dupc] == acts[0] when dup)
  std::string kind;
  std::string note;
};

constexpr uint8_t kPoisonByte = 0xCD;
constexpr uint32_t kCheckRows = 2600;   // rows of each matrix that are checked (benchmark-size matrices are checked on their first rows only)

Problem build_k(const KCfg& c) {
  const uint32_t nmat = static_cast<uint32_t>(c.rows.size());
  const uint32_t rpw = c.wg / c.lpr;
  const uint32_t rb = row_bytes_of(c.ty, c.K);
  Problem p;
  // weights: matrices back to back, each 256-byte aligned
  BufferSpec w;
  w.name = "w";
  w.role = Role::Weights;
  std::vector<uint64_t> w_off(nmat), y_row_off(nmat);
  uint64_t total_rows = 0;
  for (uint32_t m = 0; m < nmat; ++m) {
    std::vector<uint8_t> g = to_gpu_layout(c.ty, c.layout, (*c.gguf)[m]);
    w_off[m] = (w.init.size() + 255) / 256 * 256;
    w.init.resize(w_off[m]);
    w.init.insert(w.init.end(), g.begin(), g.end());
    y_row_off[m] = total_rows;
    total_rows += c.rows[m];
  }
  w.bytes = w.init.size();
  uint64_t weight_bytes = 0;
  for (uint32_t m = 0; m < nmat; ++m) weight_bytes += static_cast<uint64_t>(c.rows[m]) * rb;
  p.bufs.push_back(std::move(w));
  const uint32_t K = c.K, cols = c.cols;
  const uint32_t xq_cs = K, xd_cs = K / 8, xs_cs = K / 4;
  BufferSpec xq, xd, xs;
  xq.name = "xq"; xd.name = "xd"; xs.name = "xs";
  xq.role = xd.role = xs.role = Role::Input;
  xq.bytes = static_cast<size_t>(xq_cs) * cols; xd.bytes = static_cast<size_t>(xd_cs) * cols; xs.bytes = static_cast<size_t>(xs_cs) * cols;
  xq.init.resize(xq.bytes); xd.init.resize(xd.bytes); xs.init.resize(xs.bytes);
  for (uint32_t col = 0; col < cols; ++col) {
    const Act32& a = c.acts[col];
    std::memcpy(xq.init.data() + static_cast<size_t>(col) * xq_cs, a.q.data(), K);
    std::memcpy(xd.init.data() + static_cast<size_t>(col) * xd_cs, a.d.data(), K / 8);
    std::memcpy(xs.init.data() + static_cast<size_t>(col) * xs_cs, a.s.data(), K / 4);
  }
  p.bufs.push_back(std::move(xq)); p.bufs.push_back(std::move(xd)); p.bufs.push_back(std::move(xs));
  uint32_t ystride = static_cast<uint32_t>((total_rows * 4 + 15) / 16 * 16);
  const uint32_t a32_d_off = (c.rows[0] + 255) / 256 * 256, a32_s_off = a32_d_off + (c.rows[0] / 8 + 255) / 256 * 256;
  if (c.out) ystride = (a32_s_off + c.rows[0] / 4 + 255) / 256 * 256;   // act32 slot: q, d, s (nmat = 1)
  const uint32_t slots = c.ring ? c.ring : cols;
  BufferSpec y;
  y.name = "y";
  y.role = Role::Output;
  y.bytes = static_cast<size_t>(ystride) * slots;
  p.bufs.push_back(std::move(y));
  if (!c.out && !c.epi) p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
  if (c.epi) {   // residual write-back: y is not stored; rin [cols][4][2048], lo [cols][260], rout [cols][4][2048] (buffers 5, 6, 7)
    p.bufs.back().bytes = 16;
    BufferSpec rin, lo, rout;
    rin.name = "rin"; lo.name = "lo"; rout.name = "rout";
    rin.role = lo.role = Role::Input;
    rout.role = Role::Output;
    rin.bytes = rout.bytes = static_cast<size_t>(cols) * 8192 * 4;
    lo.bytes = static_cast<size_t>(cols) * 260 * 4;
    rin.init.resize(rin.bytes); lo.init.resize(lo.bytes);
    std::memcpy(rin.init.data(), c.epi_rin->data(), rin.bytes);
    std::memcpy(lo.init.data(), c.epi_lo->data(), lo.bytes);
    p.bufs.push_back(std::move(rin)); p.bufs.push_back(std::move(lo)); p.bufs.push_back(std::move(rout));
    p.checks = {Check{7, Elem::F32, 1e-30, 0.0}};
  }
  p.weight_bytes = weight_bytes;
  p.note = strf("%s", c.note.c_str());

  const uint32_t nunits = K / unit_weights(c.ty);
  const KCfg cfg = c;   // captured by value (the GGUF bytes are shared, not copied)
  auto g_keep = c.gguf;
  const uint32_t chunk = std::max(1u, std::min(c.chunk, nmat));
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    std::vector<Launch> ls;
    for (uint32_t i0 = 0; i0 < nmat; i0 += chunk) {   // matrices [i0, i0 + chunk) share one dispatch and one table; unused entries get row_begin = ~0
      PcK pc{};
      pc.xq = a[1]; pc.xd = a[2]; pc.xs = a[3];
      pc.nunits = nunits; pc.row_bytes = rb; pc.pos = cfg.pos; pc.ring_len = cfg.ring; pc.ystride = ystride;
      pc.xq_cs = xq_cs; pc.xd_cs = xd_cs; pc.xs_cs = xs_cs;
      for (uint32_t j = 0; j < 8; ++j) pc.m[j] = MatDesc{0, 0, ~0u, 0};
      if (cfg.epi) { pc.ystride = 260 * 4; pc.m[7] = MatDesc{a[5], a[6], ~0u, 0}; pc.m[6] = MatDesc{a[7], 0, ~0u, 0}; }
      uint32_t groups = 0;
      for (uint32_t i = i0; i < std::min(nmat, i0 + chunk); ++i) {
        pc.m[i - i0] = MatDesc{a[0] + w_off[i], a[4] + y_row_off[i] * 4, groups * rpw, cfg.rows[i]};
        groups += (cfg.rows[i] + rpw - 1) / rpw;
      }
      ls.push_back(Launch::make(pc, groups));
    }
    return ls;
  };

  auto xdeq = std::make_shared<std::vector<std::vector<float>>>();
  for (uint32_t col = 0; col < cols; ++col) {
    std::vector<float> v(K);
    act32_dequantize(c.acts[col], v.data());
    xdeq->push_back(std::move(v));
  }
  auto acts = std::make_shared<std::vector<Act32>>(c.acts);
  const bool exact = c.kind == "exact";
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    if (cfg.out) return;   // act32 output: checked by validate()
    if (cfg.epi) {   // rout = rin + y * w with the bit-exact emulated row value y and the double weight w = 2 sigmoid(lo / 4)
      out.expected[7].assign(static_cast<size_t>(cols) * 8192 * 4, 0);
      out.tol[7].assign(static_cast<size_t>(cols) * 8192, 0.0);
      float* ro = reinterpret_cast<float*>(out.expected[7].data());
      for (uint32_t col = 0; col < cols; ++col)
        for (uint32_t r = 0; r < cfg.rows[0]; ++r) {
          const float y = emul_row(cfg.ty, (*g_keep)[0].data() + static_cast<size_t>(r) * rb, K, (*acts)[col], cfg.vl ? cfg.vl : cfg.lpr);
          for (int s = 0; s < 4; ++s) {
            const double w = 2.0 / (1.0 + std::exp(-static_cast<double>((*cfg.epi_lo)[col * 260 + 256 + s]) * 0.25));
            const size_t e = (static_cast<size_t>(col) * 4 + s) * 2048 + r;
            const double rin = (*cfg.epi_rin)[e];
            ro[e] = static_cast<float>(rin + static_cast<double>(y) * w);
            out.tol[7][e] = 5e-6 * (std::fabs(rin) + std::fabs(static_cast<double>(y)) * w) + 1e-30;
          }
        }
      return;
    }
    out.expected[4].assign(static_cast<size_t>(ystride) * slots, kPoisonByte);
    out.tol[4].assign(static_cast<size_t>(ystride) / 4 * slots, 0.0);
    float* yo = reinterpret_cast<float*>(out.expected[4].data());
    for (uint32_t col = 0; col < cols; ++col) {
      const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
      for (uint32_t m = 0; m < nmat; ++m)
        for (uint32_t r = 0; r < cfg.rows[m]; ++r) {
          const size_t idx0 = static_cast<size_t>(slot) * (ystride / 4) + y_row_off[m] + r;
          if (r >= kCheckRows) { yo[idx0] = 0.0f; out.tol[4][idx0] = 3e38; continue; }
          double abs_sum;
          double v = ref_row(cfg.ty, (*g_keep)[m].data() + static_cast<size_t>(r) * rb, K, (*xdeq)[col], abs_sum);
          const size_t idx = static_cast<size_t>(slot) * (ystride / 4) + y_row_off[m] + r;
          yo[idx] = static_cast<float>(v);
          out.tol[4][idx] = exact ? 0.0 : 1e-5 * abs_sum;
        }
    }
  };
  const bool bit_exact = (cfg.kind == "random" || cfg.kind == "exact" || cfg.kind == "real") && cfg.red == 0;
  const bool neg = !env_str("RUE_MV_NEGTEST").empty();
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    if (cfg.epi) {   // row-exact: the column that duplicates column 0 (input, rin and lo) must give identical words
      uint32_t dupc = 0;
      for (uint32_t col = 1; col < cols; ++col)
        if (std::memcmp((*acts)[col].q.data(), (*acts)[0].q.data(), K) == 0 && (*acts)[col].d == (*acts)[0].d) dupc = col;
      if (dupc && std::memcmp(got[7].data(), got[7].data() + static_cast<size_t>(dupc) * 8192 * 4, 8192 * 4) != 0)
        return strf("row-exact: epilogue column %u differs from column 0 on identical input", dupc);
      return "";
    }
    if (cfg.out && cfg.kind == "adversarial") return "";   // extreme data: only the float path is judged
    if (cfg.out) {   // act32 rows: every column is a valid act32 encoding of the emulated (bit-exact) row values; duplicate columns identical
      const uint32_t R = cfg.rows[0];
      for (uint32_t col = 0; col < cols; ++col) {
        const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
        const uint8_t* base = got[4].data() + static_cast<size_t>(slot) * ystride;
        std::vector<float> v(R);
        for (uint32_t r = 0; r < R; ++r) v[r] = emul_row(cfg.ty, (*g_keep)[0].data() + static_cast<size_t>(r) * rb, K, (*acts)[col], cfg.vl ? cfg.vl : cfg.lpr);
        std::vector<int32_t> si(R / 16);
        std::memcpy(si.data(), base + a32_s_off, R / 4);
        std::vector<float> dv(R / 32);
        std::memcpy(dv.data(), base + a32_d_off, R / 8);
        std::string why;
        if (!act32_valid(v.data(), R, reinterpret_cast<const int8_t*>(base), dv.data(), si.data(), &why)) return strf("column %u: not a valid act32 encoding: %s", col, why.c_str());
      }
      return "";
    }
    const float* yg = reinterpret_cast<const float*>(got[4].data());
    auto at = [&](uint32_t col, uint32_t m, uint32_t r) {
      const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
      return yg[static_cast<size_t>(slot) * (ystride / 4) + y_row_off[m] + r];
    };
    uint32_t dup = 0;
    for (uint32_t col = 1; col < cols; ++col)
      if (std::memcmp((*acts)[col].q.data(), (*acts)[0].q.data(), K) == 0 && (*acts)[col].d == (*acts)[0].d) dup = col;
    for (uint32_t m = 0; m < nmat; ++m)
      for (uint32_t r = 0; r < std::min(cfg.rows[m], kCheckRows); ++r) {
        if (dup) {
          uint32_t a = 0, b = 0;
          const float x = at(0, m, r), z = at(dup, m, r);
          std::memcpy(&a, &x, 4); std::memcpy(&b, &z, 4);
          if (a != b) return strf("row-exact: column %u differs from column 0 on identical input (matrix %u row %u: %08x vs %08x)", dup, m, r, b, a);
        }
        if (bit_exact) {
          for (uint32_t col = 0; col < cols; ++col) {
            float e = emul_row(cfg.ty, (*g_keep)[m].data() + static_cast<size_t>(r) * rb, K, (*acts)[col], cfg.vl ? cfg.vl : cfg.lpr);
            float g = at(col, m, r);
            uint32_t a, b;
            std::memcpy(&a, &e, 4); std::memcpy(&b, &g, 4);
            if (neg && m == 0 && r == 0 && col == 0) a ^= 1u;   // RUE_MV_NEGTEST: the check must fail
            if (a != b) return strf("not bit-exact against the CPU emulation: column %u matrix %u row %u got %.9g (%08x) expected %.9g (%08x)", col, m, r, g, b, e, a);
          }
        }
      }
    return "";
  };
  return p;
}

bool valid_variant(const Params& v, const Params& s) {   // NMAT is NOT constrained: a shape with more matrices than the variant's table is run as several dispatches
  const int ty = static_cast<int>(v.get("type")), layout = static_cast<int>(v.get("layout"));
  const int64_t lpr = v.get("lpr"), wg = v.get("wg"), wave = v.get("wave"), red = v.get("red"), K = s.get("k");
  if (v.get("out") == 1 && v.get("cols") > 8) return false;   // the act32 output form stores one (column, block) pair per wave: its workgroups cover up to 8 columns (the window plan never uses it)
  if (v.get("actd") != 0 && (v.get("cols") < 3 || v.get("unr") != 1)) return false;   // the look-ahead exists for COLS > 2 with one unit in flight (the kernel's other forms ignore it: no duplicate variants)
  if (wg % wave != 0 || lpr > wave || lpr > wg) return false;
  if (v.get("vl") == 16 && (lpr != 32 || ty == kQ6K || layout != 0 || v.get("cols") > 2 || v.get("unr") != 1 || red != 0 || v.get("out") == 1 || v.get("actd") != 0 || wave != 32 || K > 2048)) return false;
  if (red == 2 && lpr != wave) return false;
  if (ty == kQ8 && layout != 0) return false;
  if (layout == 1 && K % 2048 != 0) return false;
  if (K % unit_weights(ty) != 0) return false;
  if (ty != kQ8 && K % 256 != 0) return false;
  if (s.get("ring", 0) != 0 && s.get("ring", 0) < v.get("cols")) return false;
  if (v.get("epi") == 1) {
    if (v.get("out") == 1 || s.get("nmat", 1) != 1 || s.get("rows", 2048) != 2048 || s.get("ring", 0) != 0 || s.get("skew", 0) != 0 || red != 0) return false;
  }
  if (v.get("out") == 1) {
    if ((wg / lpr) % 32 != 0 || s.get("nmat", 1) != 1 || s.get("rows", 1) % 32 != 0 || s.get("skew", 0) != 0 || red != 0) return false;
  }
  return true;
}

void define_axes(KernelDef& k, int default_type = kQ5K) {
  k.spec_axis("wg", 0, {128, 256}, 128);
  k.spec_axis("lpr", 1, {8, 16, 32, 64}, 32);
  k.spec_axis("type", 2, {0, 1, 2, 3}, default_type);   // 0 Q8_0, 1 Q4_K, 2 Q5_K, 3 Q6_K
  k.spec_axis("cols", 3, {1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("unr", 4, {1, 2}, 1);
  k.spec_axis("layout", 5, {0, 1}, 0);              // 0 GGUF, 1 LTL-K (Q6_K: 1 only)
  k.spec_axis("nmat", 6, {1, 8}, 1);                // matrices per dispatch table; a shape with more matrices runs as several dispatches (8 = one table for up to 8)
  k.spec_axis("red", 7, {0, 2}, 0);                 // 0 xor butterfly, 2 subgroupAdd (LPR = wave size)
  k.spec_axis("out", 9, {0, 1}, 0);                 // 1: act32 output rows (WG/LPR a multiple of 32, rows a multiple of 32)
  k.spec_axis("epi", 10, {0, 1}, 0);                // 1: residual write-back epilogue (rows = 2048, nmat shape 1, no ring, lpr >= 4)
  k.spec_axis("vl", 17, {0, 16}, 0);                // 16: virtual lanes (lpr 32, one unit per lane, Q8_0 / Q4_K / Q5_K, K <= 2048): the results of lpr 16
  k.spec_axis("actd", 16, {0, 2, 4, 8}, 0);         // COLS > 2: columns of activations requested ahead of the arithmetic of the column being computed
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = valid_variant;
}

KCfg cfg_from(const GenCtx& c, const std::vector<uint32_t>& rows, uint32_t K) {
  KCfg g;
  g.ty = static_cast<int>(c.variant.get("type"));
  g.layout = static_cast<int>(c.variant.get("layout"));
  g.K = K;
  g.cols = c.variant.u32("cols");
  g.lpr = c.variant.u32("lpr");
  g.wg = c.variant.u32("wg");
  g.red = c.variant.u32("red");
  g.out = c.variant.u32("out");
  g.epi = c.variant.u32("epi");
  g.vl = c.variant.u32("vl");
  g.chunk = c.variant.u32("nmat");
  g.ring = static_cast<uint32_t>(c.shape.get("ring", 0));
  g.pos = static_cast<uint32_t>(c.shape.get("pos", 30));
  g.rows = rows;
  g.kind = c.kind;
  return g;
}

}  // namespace

RUE_KERNEL(mv_k) {
  k.doc = "dense mat-vec Q8_0/Q4_K/Q5_K/Q6_K x act32, COLS 1..8, up to 8 matrices per dispatch, ring-slot output, epilogue hook";
  define_axes(k);
  k.kinds = {"random", "exact", "adversarial"};
  auto S = [](int64_t rows, int64_t kk, int64_t nmat = 1, int64_t skew = 0, int64_t ring = 0) {
    return Params{{"rows", rows}, {"k", kk}, {"nmat", nmat}, {"skew", skew}, {"ring", ring}, {"pos", 30}};
  };
  k.parity_shapes = {S(1, 2048), S(7, 2048), S(33, 4096), S(100, 2048), S(64, 256), S(13, 2048, 2, 1, 37), S(9, 4096, 4, 1, 0), S(50, 2048, 8, 1, 10), S(260, 512), S(513, 2048), S(64, 2048, 1, 0, 11), S(96, 4096), S(2048, 4096), S(2048, 2048)};
  k.bench_shapes = {S(12288, 2048), S(2048, 4096), S(8192, 2048), S(512, 2048), S(2048, 512), S(248320, 2048), S(512, 2048, 2), S(512, 2048, 4), S(512, 2048, 8)};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows0 = c.shape.u32("rows"), K = c.shape.u32("k"), nmat = c.shape.u32("nmat"), skew = static_cast<uint32_t>(c.shape.get("skew", 0));
    KCfg g = cfg_from(c, {}, K);
    for (uint32_t m = 0; m < nmat; ++m) g.rows.push_back(rows0 + skew * 5 * m);
    Rng& rng = c.rng;
    const std::string kind = (g.epi && c.kind == "adversarial") ? std::string("random") : c.kind;   // extreme data would overflow the residual update
    uint64_t total = 0;
    for (uint32_t m = 0; m < nmat; ++m) total += g.rows[m];
    const bool big = total * row_bytes_of(g.ty, K) > (64u << 20);
    for (uint32_t m = 0; m < nmat; ++m) {
      if (big) {   // benchmark-size matrices: cheap pseudo-random fill (sane scales are set by the type-specific generator for the first rows)
        std::vector<uint8_t> w = gen_blocks(g.ty, "random", std::min<uint32_t>(g.rows[m], 4096), K, rng);
        const size_t full = static_cast<size_t>(g.rows[m]) * row_bytes_of(g.ty, K);
        std::vector<uint8_t> out(full);
        for (size_t off = 0; off < full; off += w.size()) std::memcpy(out.data() + off, w.data(), std::min(w.size(), full - off));
        g.gguf->push_back(std::move(out));
      } else {
        g.gguf->push_back(gen_blocks(g.ty, kind, g.rows[m], K, rng));
      }
    }
    for (uint32_t col = 0; col < g.cols; ++col) g.acts.push_back(make_act(kind, K, rng));
    if (g.cols > 1) g.acts[std::min<uint32_t>(5, g.cols - 1)] = g.acts[0];   // duplicate input for the row-exact check
    if (g.epi) {   // residual streams and lo_raw per column; the duplicate column repeats column 0 completely
      g.kind = kind;
      g.epi_rin->resize(static_cast<size_t>(g.cols) * 8192);
      g.epi_lo->resize(static_cast<size_t>(g.cols) * 260);
      for (float& x : *g.epi_rin) x = static_cast<float>(rng.normal() * (kind == "exact" ? 4.0 : 1.5));
      for (float& x : *g.epi_lo) x = static_cast<float>(rng.normal() * 4.0);
      if (g.cols > 1) {
        const uint32_t d = std::min<uint32_t>(5, g.cols - 1);
        std::copy(g.epi_rin->begin(), g.epi_rin->begin() + 8192, g.epi_rin->begin() + static_cast<size_t>(d) * 8192);
        std::copy(g.epi_lo->begin(), g.epi_lo->begin() + 260, g.epi_lo->begin() + static_cast<size_t>(d) * 260);
      }
    }
    g.note = strf("%u x %u x %u matrices, %u columns, type %d layout %d%s", g.rows[0], K, nmat, g.cols, g.ty, g.layout, big ? " (tiled random weights)" : "");
    if (big && c.kind != "random") g.kind = "random";
    return build_k(g);
  };
}

// ---- real tensors of the model ---------------------------------------------------------------------------------------------
namespace {

struct RealCase {
  const char* name;       // tensor name pattern with %d for the block
  int block;
  int ty;                 // type id
  uint32_t max_rows;      // rows used (first rows of the tensor)
  const char* act_node;   // oracle node of the real input ("" = random)
  int act_nth;
};
const RealCase kRealCases[] = {
    {"blk.%d.attn_qkv_gate.weight", 6, kQ5K, 1536, "hc_mixed-%d", 0},    // 1
    {"blk.%d.attn_qkv_gate.weight", 2, kQ4K, 1536, "hc_mixed-%d", 0},    // 2
    {"blk.%d.attn_qkv_gate.weight", 5, kQ6K, 1536, "hc_mixed-%d", 0},    // 3
    {"blk.%d.ssm_out.weight", 2, kQ5K, 1024, "norm-%d", 0},                      // 4
    {"blk.%d.ssm_out.weight", 6, kQ6K, 1024, "norm-%d", 0},                      // 5
    {"blk.%d.ssm_out.weight", 1, kQ4K, 1024, "norm-%d", 0},                      // 6
    {"blk.%d.ssm_out.weight", 14, kQ8, 1024, "norm-%d", 0},                      // 7
    {"blk.%d.attn_output.weight", 3, kQ8, 1024, "", 0},                   // 8
    {"blk.%d.attn_output.weight", 11, kQ5K, 1024, "", 0},                 // 9
    {"blk.%d.attn_output.weight", 7, kQ6K, 1024, "", 0},                  // 10
    {"blk.%d.attn_output.weight", 35, kQ4K, 1024, "", 0},                 // 11
    {"blk.%d.attn_q.weight", 11, kQ5K, 1536, "hc_mixed-%d", 0},          // 12
    {"blk.%d.attn_q.weight", 27, kQ4K, 1536, "hc_mixed-%d", 0},          // 13
    {"blk.%d.attn_q.weight", 23, kQ6K, 1536, "hc_mixed-%d", 0},          // 14
    {"blk.%d.ffn_gate_shexp.weight", 0, kQ8, 512, "hc_mixed-%d", 1},     // 15
    {"blk.%d.ffn_down_shexp.weight", 0, kQ8, 2048, "ffn_swiglu-%d", 0},  // 16
    {"output.weight", -1, kQ6K, 2048, "result_norm", 0},                 // 17
};
constexpr int kNReal = static_cast<int>(sizeof(kRealCases) / sizeof(kRealCases[0]));

}  // namespace

// one registration per weight type (the default variant of a kernel must be valid for all its shapes)
static void define_kreal(KernelDef& k, int ty) {
  k.shader = "mv_k";
  k.doc = "mv_k on real tensors of the model (RUE_MODEL) with real activations from the oracle dumps (RUE_ORACLE) where they exist";
  define_axes(k, ty);
  k.kinds = {"real"};
  k.valid = [](const Params& v, const Params& s) {
    const int ci = static_cast<int>(s.get("case")) - 1;
    if (ci < 0 || ci >= kNReal) return false;
    Params s2{{"k", s.get("k")}, {"nmat", 1}};
    // real tensors: a reduced variant set (wave32, one unit in flight, butterfly, float output, one matrix) keeps the parity run short
    if (v.get("wave") != 32 || v.get("unr") != 1 || v.get("red") != 0 || v.get("out") != 0 || v.get("nmat") != 1 || v.get("lpr") < 16 || v.get("lpr") > 32) return false;
    return v.get("epi") == 0 && v.get("type") == kRealCases[ci].ty && valid_variant(v, s2);
  };
  if (have_model()) {
    for (int i = 0; i < kNReal; ++i) {
      const RealCase& rc = kRealCases[i];
      if (rc.ty != ty) continue;
      char nm[128];
      std::snprintf(nm, sizeof nm, rc.name, rc.block);
      const gguf::Tensor* t = model_file().find(nm);
      if (!t) continue;
      Params s{{"case", i + 1}, {"k", static_cast<int64_t>(t->row_elems())}, {"nmat", 1}};
      k.parity_shapes.push_back(s);
    }
    k.bench_shapes = k.parity_shapes;
  }
  k.generate = [](const GenCtx& c) {
    static std::once_flag ltl_once;
    std::call_once(ltl_once, [] {   // LTL-K codecs: unit round trip, and (RUE_LTL_CHECK=1) every Q4_K / Q5_K / Q6_K tensor of the model file
      if (std::string m = quant::ltl_k_selftest(); !m.empty()) fail("ltl_k selftest: %s", m.c_str());
      if (env_str("RUE_LTL_CHECK").empty()) return;
      size_t n = 0, bytes = 0;
      for (const gguf::Tensor& t : model_file().tensors()) {
        if (t.type != gguf::Type::Q4_K && t.type != gguf::Type::Q5_K && t.type != gguf::Type::Q6_K) continue;
        if (t.row_elems() % 2048 != 0) { std::fprintf(stderr, "ltl_k: %s (%s, K=%llu) is not a multiple of 2048: not repacked\n", t.name.c_str(), gguf::type_name(t.type), static_cast<unsigned long long>(t.row_elems())); continue; }
        if (std::string m = quant::ltl_k_roundtrip_tensor(t.type, t.data, t.nbytes); !m.empty()) fail("ltl_k round trip of %s: %s", t.name.c_str(), m.c_str());
        ++n; bytes += t.nbytes;
      }
      std::fprintf(stderr, "ltl_k: round trip bit-exact on %zu K-quant tensors (%.1f MB)\n", n, bytes / 1e6);
    });
    const int ci = static_cast<int>(c.shape.get("case")) - 1;
    const RealCase& rc = kRealCases[ci];
    char nm[128];
    std::snprintf(nm, sizeof nm, rc.name, rc.block);
    const gguf::Tensor& t = model_file().get(nm);
    const uint32_t K = static_cast<uint32_t>(t.row_elems());
    const uint32_t rows = std::min<uint32_t>(rc.max_rows, static_cast<uint32_t>(t.n_rows()));
    KCfg g = cfg_from(c, {rows}, K);
    g.kind = "real";
    const size_t rb = t.row_bytes();
    g.gguf->push_back(std::vector<uint8_t>(t.data, t.data + rb * rows));
    std::string src = "random activations";
    std::vector<float> xv;
    if (rc.act_node[0] != 0 && !oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        char node[64];
        std::snprintf(node, sizeof node, rc.act_node, rc.block);
        const OracleNode& n = set.get(7, node, rc.act_nth);
        xv = set.load_f32(n);
        if (xv.size() >= K) { xv.resize(K); src = std::string("oracle ") + node + " pos 7"; } else xv.clear();
      } catch (const rue::Error&) { xv.clear(); }
    }
    for (uint32_t col = 0; col < g.cols; ++col) {
      if (!xv.empty()) {
        std::vector<float> v = xv;
        for (uint32_t i = 0; i < K; ++i) v[i] *= 1.0f + 0.25f * static_cast<float>(col);   // columns differ (but column 0 is the real vector)
        g.acts.push_back(act32_quantize(v.data(), K));
      } else {
        g.acts.push_back(make_act("random", K, c.rng));
      }
    }
    if (g.cols > 1) g.acts[std::min<uint32_t>(5, g.cols - 1)] = g.acts[0];
    g.note = strf("%s rows 0..%u, %s", nm, rows, src.c_str());
    if (!env_str("RUE_MV_VERBOSE").empty()) std::fprintf(stderr, "%s\n", g.note.c_str());
    Problem p = build_k(g);
    return p;
  };
}

RUE_KERNEL(mv_kreal_q8) { define_kreal(k, kQ8); }
RUE_KERNEL(mv_kreal_q4) { define_kreal(k, kQ4K); }
RUE_KERNEL(mv_kreal_q5) { define_kreal(k, kQ5K); }
RUE_KERNEL(mv_kreal_q6) { define_kreal(k, kQ6K); }

// ---- stage experiment: two independent matrices as two dispatches (with / without a barrier between them) ----------------------------
// mode 0: two dispatches, no barrier between them (one stage); mode 1: two dependent dispatches (barrier); mode 2: both matrices in ONE
// dispatch (needs --variant nmat=2; with nmat=1 it degenerates to mode 0). rows = the big matrix, rows2 = the small one (same type, same K, same input).
RUE_KERNEL(mv_kstage) {
  k.shader = "mv_k";
  k.doc = "two independent dense matrices (big + small) as 2 dispatches in one stage / 2 dependent dispatches / 1 table dispatch (mode 2, variant nmat=2)";
  define_axes(k);
  k.kinds = {"random"};
  k.valid = [](const Params& v, const Params& s) {
    Params s2{{"k", s.get("k")}};
    return v.get("cols") == 1 && valid_variant(v, s2) && v.get("out") == 0 && v.get("epi") == 0;
  };
  auto S = [](int64_t rows, int64_t rows2, int64_t kk, int64_t mode) { return Params{{"rows", rows}, {"rows2", rows2}, {"k", kk}, {"mode", mode}}; };
  k.parity_shapes = {S(100, 20, 2048, 0), S(100, 20, 2048, 1), S(100, 20, 2048, 2)};
  k.bench_shapes = {S(12288, 64, 2048, 0), S(12288, 64, 2048, 1), S(12288, 64, 2048, 2), S(12288, 1, 2048, 0), S(512, 512, 2048, 0), S(512, 512, 2048, 1), S(512, 512, 2048, 2)};
  k.generate = [](const GenCtx& c) {
    const uint32_t r0 = c.shape.u32("rows"), r1 = c.shape.u32("rows2"), K = c.shape.u32("k"), mode = c.shape.u32("mode");
    KCfg g = cfg_from(c, {r0, r1}, K);
    if (mode != 2) g.chunk = 1;
    Rng& rng = c.rng;
    for (uint32_t m = 0; m < 2; ++m) {
      std::vector<uint8_t> w = gen_blocks(g.ty, "random", std::min<uint32_t>(g.rows[m], 4096), K, rng);
      const size_t full = static_cast<size_t>(g.rows[m]) * row_bytes_of(g.ty, K);
      std::vector<uint8_t> out(full);
      for (size_t off = 0; off < full; off += w.size()) std::memcpy(out.data() + off, w.data(), std::min(w.size(), full - off));
      g.gguf->push_back(std::move(out));
    }
    g.acts.push_back(make_act("random", K, rng));
    g.note = strf("%u + %u rows x %u, mode %u", r0, r1, K, mode);
    Problem p = build_k(g);
    p.barrier_between_launches = (mode == 1);
    return p;
  };
}
