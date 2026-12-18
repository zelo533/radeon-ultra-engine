// mv_f: dense mat-vec for BF16 / F32 weights with float activations (GLSL: glsl/mv_f.comp, decoders glsl/include/dec_f.glsl).
// Router (F32), attn_k / attn_v / indexer / ssm_beta_alpha / ple_key / ple_value / output hyper-connection (BF16).
// Variants: workgroup size, lanes per row (may exceed the subgroup size), TYPE, COLS 1..8, UNR, NMAT (matrices per dispatch),
// wave size. Shapes: rows, k, nmat, skew, ring, pos (as mv_k).
// Checks: T1 against a double reference (1e-5 of the sum of |terms|); T0 kind "exact" (small integers, exact floats, bit exact);
// every random/exact output bit for bit against a CPU emulation of the shader's fma sequence and reduction order (so also the
// same for every COLS); columns holding the input of column 0 must produce identical words.
// Also registered: mv_freal (real tensors and oracle activations); it reports whether every router value is exactly
// representable in 16 bits (bf16 / f16) for all 40 layers the first time it runs (stderr).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>

#include "kernels/defs/mv_host.hpp"
#include "kernels/support/fixtures.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

namespace {

constexpr uint8_t kPoisonByte = 0xCD;
constexpr uint32_t kCheckRows = 2600;

struct FCfg {
  int ty = 0;   // 0 BF16, 1 F32
  uint32_t K = 2048, cols = 1, lpr = 64, wg = 128, sg = 32, ring = 0, pos = 30, chunk = 1;   // chunk = matrices per dispatch (variant NMAT, or 1)
  std::vector<uint32_t> rows;
  std::shared_ptr<std::vector<std::vector<uint8_t>>> w = std::make_shared<std::vector<std::vector<uint8_t>>>();   // per matrix, file layout
  std::vector<std::vector<float>> x;   // per column
  std::string kind, note;
};

inline float bf16f(uint16_t h) { uint32_t b = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }
inline uint16_t bf16_round(float f) {   // round to nearest even, finite inputs
  uint32_t b;
  std::memcpy(&b, &f, 4);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}
inline float weight_at(int ty, const uint8_t* row, uint32_t k) {
  if (ty == 0) { uint16_t h; std::memcpy(&h, row + 2 * k, 2); return bf16f(h); }
  float f; std::memcpy(&f, row + 4 * k, 4); return f;
}

float emul_row_f(int ty, const uint8_t* row, uint32_t K, const std::vector<float>& x, uint32_t lpr, uint32_t sg) {
  const uint32_t nunits = K / 8;
  std::vector<float> v(lpr, 0.0f), w(lpr);
  for (uint32_t l = 0; l < lpr; ++l)
    for (uint32_t u = l; u < nunits; u += lpr)
      for (uint32_t i = 0; i < 8; ++i) v[l] = std::fma(weight_at(ty, row, 8 * u + i), x[8 * u + i], v[l]);
  const uint32_t S = std::min(lpr, sg);
  for (uint32_t o = S / 2; o > 0; o >>= 1) {
    for (uint32_t l = 0; l < lpr; ++l) w[l] = v[l] + v[l ^ o];
    v = w;
  }
  float s = v[0];
  for (uint32_t r = 1; r < lpr / S; ++r) s = s + v[r * S];
  return s;
}

Problem build_f(const FCfg& c) {
  const uint32_t nmat = static_cast<uint32_t>(c.rows.size());
  const uint32_t rpw = c.wg / c.lpr, K = c.K, cols = c.cols;
  const uint32_t rb = K * (c.ty == 0 ? 2 : 4);
  Problem p;
  BufferSpec w;
  w.name = "w";
  w.role = Role::Weights;
  std::vector<uint64_t> w_off(nmat), y_row_off(nmat);
  uint64_t total_rows = 0, weight_bytes = 0;
  for (uint32_t m = 0; m < nmat; ++m) {
    w_off[m] = (w.init.size() + 255) / 256 * 256;
    w.init.resize(w_off[m]);
    w.init.insert(w.init.end(), (*c.w)[m].begin(), (*c.w)[m].end());
    y_row_off[m] = total_rows;
    total_rows += c.rows[m];
    weight_bytes += static_cast<uint64_t>(c.rows[m]) * rb;
  }
  w.bytes = w.init.size();
  p.bufs.push_back(std::move(w));
  const uint32_t x_cs = K * 4;
  BufferSpec x;
  x.name = "x";
  x.role = Role::Input;
  x.bytes = static_cast<size_t>(x_cs) * cols;
  x.init.resize(x.bytes);
  for (uint32_t col = 0; col < cols; ++col) std::memcpy(x.init.data() + static_cast<size_t>(col) * x_cs, c.x[col].data(), x_cs);
  p.bufs.push_back(std::move(x));
  const uint32_t ystride = static_cast<uint32_t>((total_rows * 4 + 15) / 16 * 16);
  const uint32_t slots = c.ring ? c.ring : cols;
  BufferSpec y;
  y.name = "y";
  y.role = Role::Output;
  y.bytes = static_cast<size_t>(ystride) * slots;
  p.bufs.push_back(std::move(y));
  p.checks = {Check{2, Elem::F32, 1e-30, 0.0}};
  p.weight_bytes = weight_bytes;
  p.note = c.note;

  const FCfg cfg = c;
  auto wk = c.w;
  const uint32_t chunk = std::max(1u, std::min(c.chunk, nmat));
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    std::vector<Launch> ls;
    for (uint32_t i0 = 0; i0 < nmat; i0 += chunk) {   // matrices [i0, i0 + chunk) share one dispatch and one table; unused entries get row_begin = ~0
      PcF pc{};
      pc.x = a[1]; pc.nunits = K / 8; pc.row_bytes = rb; pc.pos = cfg.pos; pc.ring_len = cfg.ring; pc.ystride = ystride; pc.x_cs = x_cs;
      for (uint32_t j = 0; j < 8; ++j) pc.m[j] = MatDesc{0, 0, ~0u, 0};
      uint32_t groups = 0;
      for (uint32_t i = i0; i < std::min(nmat, i0 + chunk); ++i) {
        pc.m[i - i0] = MatDesc{a[0] + w_off[i], a[2] + y_row_off[i] * 4, groups * rpw, cfg.rows[i]};
        groups += (cfg.rows[i] + rpw - 1) / rpw;
      }
      ls.push_back(Launch::make(pc, groups));
    }
    return ls;
  };
  const bool exact = c.kind == "exact";
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    out.expected[2].assign(static_cast<size_t>(ystride) * slots, kPoisonByte);
    out.tol[2].assign(static_cast<size_t>(ystride) / 4 * slots, 0.0);
    float* yo = reinterpret_cast<float*>(out.expected[2].data());
    for (uint32_t col = 0; col < cols; ++col) {
      const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
      for (uint32_t m = 0; m < nmat; ++m)
        for (uint32_t r = 0; r < cfg.rows[m]; ++r) {
          const size_t idx = static_cast<size_t>(slot) * (ystride / 4) + y_row_off[m] + r;
          if (r >= kCheckRows) { yo[idx] = 0.0f; out.tol[2][idx] = 3e38; continue; }
          const uint8_t* row = (*wk)[m].data() + static_cast<size_t>(r) * rb;
          double s = 0, abs_sum = 0;
          for (uint32_t k = 0; k < K; ++k) {
            double t = static_cast<double>(weight_at(cfg.ty, row, k)) * static_cast<double>(cfg.x[col][k]);
            s += t;
            abs_sum += std::fabs(t);
          }
          yo[idx] = static_cast<float>(s);
          out.tol[2][idx] = exact ? 0.0 : 1e-5 * abs_sum;
        }
    }
  };
  const bool bit_exact = cfg.kind != "adversarial";
  const bool neg = !env_str("RUE_MV_NEGTEST").empty();
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    const float* yg = reinterpret_cast<const float*>(got[2].data());
    auto at = [&](uint32_t col, uint32_t m, uint32_t r) {
      const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
      return yg[static_cast<size_t>(slot) * (ystride / 4) + y_row_off[m] + r];
    };
    uint32_t dup = 0;
    for (uint32_t col = 1; col < cols; ++col)
      if (cfg.x[col] == cfg.x[0]) dup = col;
    for (uint32_t m = 0; m < nmat; ++m)
      for (uint32_t r = 0; r < std::min(cfg.rows[m], kCheckRows); ++r) {
        if (dup) {
          uint32_t a, b;
          const float xa = at(0, m, r), xb = at(dup, m, r);
          std::memcpy(&a, &xa, 4); std::memcpy(&b, &xb, 4);
          if (a != b) return strf("row-exact: column %u differs from column 0 on identical input (matrix %u row %u: %08x vs %08x)", dup, m, r, b, a);
        }
        if (bit_exact)
          for (uint32_t col = 0; col < cols; ++col) {
            float e = emul_row_f(cfg.ty, (*wk)[m].data() + static_cast<size_t>(r) * rb, K, cfg.x[col], cfg.lpr, cfg.sg);
            float g = at(col, m, r);
            uint32_t a, b;
            std::memcpy(&a, &e, 4); std::memcpy(&b, &g, 4);
            if (neg && m == 0 && r == 0 && col == 0) a ^= 1u;   // RUE_MV_NEGTEST: the check must fail
            if (a != b) return strf("not bit-exact against the CPU emulation: column %u matrix %u row %u got %.9g (%08x) expected %.9g (%08x)", col, m, r, g, b, e, a);
          }
      }
    return "";
  };
  return p;
}

bool valid_variant(const Params& v, const Params& s) {
  const int64_t lpr = v.get("lpr"), wg = v.get("wg"), wave = v.get("wave"), K = s.get("k");
  if (wg % wave != 0 || lpr > wg || v.get("sg") != wave) return false;
  if (K % 8 != 0) return false;
  if (s.get("ring", 0) != 0 && s.get("ring", 0) < v.get("cols")) return false;
  return true;
}

void define_axes(KernelDef& k, int default_type = 0) {
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.spec_axis("lpr", 1, {16, 32, 64, 128, 256}, 64);
  k.spec_axis("type", 2, {0, 1}, default_type);          // 0 BF16, 1 F32
  k.spec_axis("cols", 3, {1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("unr", 4, {1, 2}, 1);
  k.spec_axis("nmat", 6, {1, 8}, 1);                // matrices per dispatch table; a shape with more matrices runs as several dispatches (8 = one table for up to 8)
  k.spec_axis("sg", 8, {32, 64}, 32);         // must equal wave
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = valid_variant;
}

FCfg cfg_from(const GenCtx& c, const std::vector<uint32_t>& rows, uint32_t K) {
  FCfg g;
  g.ty = static_cast<int>(c.variant.get("type"));
  g.K = K;
  g.cols = c.variant.u32("cols");
  g.lpr = c.variant.u32("lpr");
  g.wg = c.variant.u32("wg");
  g.sg = c.variant.u32("sg");
  g.chunk = c.variant.u32("nmat");
  g.ring = static_cast<uint32_t>(c.shape.get("ring", 0));
  g.pos = static_cast<uint32_t>(c.shape.get("pos", 30));
  g.rows = rows;
  g.kind = c.kind;
  return g;
}

std::vector<float> make_x(const std::string& kind, uint32_t K, Rng& rng) {
  std::vector<float> x(K);
  for (uint32_t i = 0; i < K; ++i) {
    if (kind == "exact") x[i] = static_cast<float>(static_cast<int>(rng.below(7)) - 3);
    else if (kind == "adversarial") { static const float e[] = {1e10f, -1e10f, 1e-30f, 0.0f, 3.0f, -1e-20f}; x[i] = e[rng.below(6)]; }
    else x[i] = static_cast<float>(rng.normal() * (((rng.u32() & 63u) == 0) ? 14.0 : 0.7));
  }
  return x;
}

std::vector<uint8_t> make_w(int ty, const std::string& kind, uint64_t rows, uint32_t K, Rng& rng) {
  std::vector<uint8_t> w(static_cast<size_t>(rows) * K * (ty == 0 ? 2 : 4));
  for (uint64_t i = 0; i < rows * K; ++i) {
    float f;
    if (kind == "exact") f = static_cast<float>(static_cast<int>(rng.below(7)) - 3);
    else if (kind == "adversarial") { static const float e[] = {1e10f, -1e10f, 1e-30f, 0.0f, 2.0f, -3e-20f}; f = e[rng.below(6)]; }
    else f = static_cast<float>(rng.normal() * 0.05);
    if (ty == 0) { uint16_t h = bf16_round(f); std::memcpy(w.data() + 2 * i, &h, 2); }
    else std::memcpy(w.data() + 4 * i, &f, 4);
  }
  return w;
}

}  // namespace

RUE_KERNEL(mv_f) {
  k.doc = "dense mat-vec BF16/F32 weights x float activations, COLS 1..8, up to 8 matrices per dispatch, ring-slot output, epilogue hook";
  define_axes(k);
  k.kinds = {"random", "exact", "adversarial"};
  auto S = [](int64_t rows, int64_t kk, int64_t nmat = 1, int64_t skew = 0, int64_t ring = 0) {
    return Params{{"rows", rows}, {"k", kk}, {"nmat", nmat}, {"skew", skew}, {"ring", ring}, {"pos", 30}};
  };
  k.parity_shapes = {S(1, 64), S(7, 2048), S(33, 256), S(100, 2048), S(13, 2048, 2, 1, 37), S(9, 512, 4, 1, 0), S(50, 2048, 8, 1, 10), S(65, 4096)};
  k.bench_shapes = {S(64, 2048), S(128, 2048), S(512, 2048), S(8192, 2048), S(2048, 2048), S(256, 2048), S(256, 8192), S(8192, 256), S(64, 2048, 2), S(512, 2048, 4)};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows0 = c.shape.u32("rows"), K = c.shape.u32("k"), nmat = c.shape.u32("nmat"), skew = static_cast<uint32_t>(c.shape.get("skew", 0));
    FCfg g = cfg_from(c, {}, K);
    for (uint32_t m = 0; m < nmat; ++m) g.rows.push_back(rows0 + skew * 5 * m);
    for (uint32_t m = 0; m < nmat; ++m) g.w->push_back(make_w(g.ty, c.kind, g.rows[m], K, c.rng));
    for (uint32_t col = 0; col < g.cols; ++col) g.x.push_back(make_x(c.kind, K, c.rng));
    if (g.cols > 1) g.x[std::min<uint32_t>(5, g.cols - 1)] = g.x[0];
    g.note = strf("%u x %u x %u matrices, %u columns, %s", g.rows[0], K, nmat, g.cols, g.ty == 0 ? "BF16" : "F32");
    return build_f(g);
  };
}

namespace {
struct FReal {
  const char* name;
  int block;
  int ty;
  uint32_t max_rows;
  const char* act_node;
  int nth;
};
const FReal kFReal[] = {
    {"blk.%d.ffn_gate_inp.weight", 0, 1, 256, "hc_mixed-%d", 1},        // 1 router F32
    {"blk.%d.ffn_gate_inp.weight", 27, 1, 256, "hc_mixed-%d", 1},       // 2
    {"blk.%d.attn_k.weight", 3, 0, 512, "hc_mixed-%d", 0},              // 3 BF16
    {"blk.%d.attn_v.weight", 3, 0, 512, "hc_mixed-%d", 0},              // 4
    {"blk.%d.indexer.q_proj.weight", 3, 0, 512, "hc_mixed-%d", 0},      // 5
    {"blk.%d.indexer.k_proj.weight", 3, 0, 128, "hc_mixed-%d", 0},      // 6
    {"blk.%d.ssm_beta_alpha.weight", 0, 0, 64, "hc_mixed-%d", 0},       // 7
    {"blk.%d.ple_key.weight", 1, 0, 2048, "", 0},                       // 8
    {"blk.%d.ple_value.weight", 1, 0, 2048, "", 0},                     // 9
    {"output_hc_down.weight", -1, 0, 256, "", 0},                       // 10 K = 8192
    {"output_hc_up.weight", -1, 0, 2048, "", 0},                        // 11 K = 256
};
constexpr int kNF = static_cast<int>(sizeof(kFReal) / sizeof(kFReal[0]));

void router_report() {
  // every router value of all 40 layers: exactly representable in bf16 / f16 / either?
  uint64_t n = 0, bf = 0, f16 = 0, either = 0, nonfinite = 0;
  double max_bf_err = 0, max_f16_rel = 0;
  uint64_t layers = 0;
  for (int il = 0; il < 40; ++il) {
    char nm[64];
    std::snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);
    const gguf::Tensor* t = model_file().find(nm);
    if (!t || t->type != gguf::Type::F32) continue;
    ++layers;
    const float* f = reinterpret_cast<const float*>(t->data);
    const uint64_t cnt = t->n_elements();
    for (uint64_t i = 0; i < cnt; ++i) {
      float v = f[i];
      ++n;
      if (!std::isfinite(v)) { ++nonfinite; continue; }
      uint32_t b;
      std::memcpy(&b, &v, 4);
      const bool is_bf = (b & 0xFFFFu) == 0;
      const float h = f16_to_f32(f32_to_f16(v));
      const bool is_h = h == v;
      bf += is_bf; f16 += is_h; either += (is_bf || is_h);
      if (!is_bf) max_bf_err = std::max(max_bf_err, std::fabs(static_cast<double>(bf16f(bf16_round(v))) - v) / std::max(1e-30, std::fabs(static_cast<double>(v))));
      if (!is_h) max_f16_rel = std::max(max_f16_rel, std::fabs(static_cast<double>(h) - v) / std::max(1e-30, std::fabs(static_cast<double>(v))));
    }
  }
  std::fprintf(stderr,
               "router check: %llu layers, %llu values: exactly bf16 %llu (%.4f %%), exactly f16 %llu (%.4f %%), either %llu (%.4f %%), non-finite %llu; "
               "worst relative error of rounding to bf16 %.3g, to f16 %.3g (for values that are not exact)\n",
               static_cast<unsigned long long>(layers), static_cast<unsigned long long>(n), static_cast<unsigned long long>(bf), 100.0 * bf / std::max<uint64_t>(n, 1),
               static_cast<unsigned long long>(f16), 100.0 * f16 / std::max<uint64_t>(n, 1), static_cast<unsigned long long>(either), 100.0 * either / std::max<uint64_t>(n, 1),
               static_cast<unsigned long long>(nonfinite), max_bf_err, max_f16_rel);
}
}  // namespace

static void define_freal(KernelDef& k, int ty) {
  k.shader = "mv_f";
  k.doc = "mv_f on real tensors of the model (RUE_MODEL) with real activations from the oracle dumps (RUE_ORACLE) where they exist";
  define_axes(k, ty);
  k.kinds = {"real"};
  k.valid = [](const Params& v, const Params& s) {
    const int ci = static_cast<int>(s.get("case")) - 1;
    if (ci < 0 || ci >= kNF) return false;
    Params s2{{"k", s.get("k")}};
    if (v.get("wave") != 32 || v.get("unr") != 1 || v.get("nmat") != 1 || v.get("lpr") < 64 || v.get("lpr") > 256) return false;   // reduced set for real tensors
    return v.get("type") == kFReal[ci].ty && valid_variant(v, s2);
  };
  if (have_model()) {
    for (int i = 0; i < kNF; ++i) {
      if (kFReal[i].ty != ty) continue;
      char nm[128];
      std::snprintf(nm, sizeof nm, kFReal[i].name, kFReal[i].block);
      const gguf::Tensor* t = model_file().find(nm);
      if (!t) continue;
      Params s{{"case", i + 1}, {"k", static_cast<int64_t>(t->row_elems())}, {"nmat", 1}};
      k.parity_shapes.push_back(s);
    }
    k.bench_shapes = k.parity_shapes;
  }
  k.generate = [](const GenCtx& c) {
    static std::once_flag once;
    std::call_once(once, router_report);
    const int ci = static_cast<int>(c.shape.get("case")) - 1;
    const FReal& rc = kFReal[ci];
    char nm[128];
    std::snprintf(nm, sizeof nm, rc.name, rc.block);
    const gguf::Tensor& t = model_file().get(nm);
    const uint32_t K = static_cast<uint32_t>(t.row_elems());
    const uint32_t rows = std::min<uint32_t>(rc.max_rows, static_cast<uint32_t>(t.n_rows()));
    FCfg g = cfg_from(c, {rows}, K);
    g.kind = "real";
    g.w->push_back(std::vector<uint8_t>(t.data, t.data + t.row_bytes() * rows));
    std::string src = "random activations";
    std::vector<float> xv;
    if (rc.act_node[0] != 0 && !oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        char node[64];
        std::snprintf(node, sizeof node, rc.act_node, rc.block);
        xv = set.load_f32(set.get(7, node, rc.nth));
        if (xv.size() >= K) { xv.resize(K); src = std::string("oracle ") + node + " pos 7"; } else xv.clear();
      } catch (const rue::Error&) { xv.clear(); }
    }
    for (uint32_t col = 0; col < g.cols; ++col) {
      if (!xv.empty()) {
        std::vector<float> v = xv;
        for (auto& e : v) e *= 1.0f + 0.25f * static_cast<float>(col);
        g.x.push_back(v);
      } else {
        g.x.push_back(make_x("random", K, c.rng));
      }
    }
    if (g.cols > 1) g.x[std::min<uint32_t>(5, g.cols - 1)] = g.x[0];
    g.note = strf("%s rows 0..%u, %s", nm, rows, src.c_str());
    if (!env_str("RUE_MV_VERBOSE").empty()) std::fprintf(stderr, "%s\n", g.note.c_str());
    return build_f(g);
  };
}

RUE_KERNEL(mv_freal_bf16) { define_freal(k, 0); }
RUE_KERNEL(mv_freal_f32) { define_freal(k, 1); }

// ---- stage experiment for the small BF16 projections: a set of independent matrices as separate dispatches in one stage (mode 0),
// as dependent dispatches (mode 1), or as ONE dispatch with a matrix table (mode 2: needs --variant nmat=4, or 1 for set 3; with a smaller
// table it degenerates to separate dispatches). set 1 = QSA layer {512, 512, 512, 128} (attn_k, attn_v, indexer q_proj, indexer k_proj),
// set 2 = {64, 512, 512, 128}, set 3 = {64} (ssm_beta_alpha alone).
RUE_KERNEL(mv_fstage) {
  k.shader = "mv_f";
  k.doc = "small BF16 projections of one stage: separate dispatches without barrier / with barrier / one table dispatch (mode 2, variant nmat=4)";
  define_axes(k);
  k.kinds = {"random"};
  auto rows_of = [](int64_t set) -> std::vector<uint32_t> {
    return set == 1 ? std::vector<uint32_t>{512, 512, 512, 128} : set == 2 ? std::vector<uint32_t>{64, 512, 512, 128} : std::vector<uint32_t>{64};
  };
  k.valid = [](const Params& v, const Params& s) {
    Params s2{{"k", s.get("k")}};
    return v.get("cols") == 1 && v.get("type") == 0 && valid_variant(v, s2);
  };
  auto S = [](int64_t set, int64_t mode) { return Params{{"set", set}, {"k", 2048}, {"mode", mode}}; };
  k.parity_shapes = {S(1, 0), S(1, 1), S(1, 2), S(2, 2)};
  k.bench_shapes = {S(1, 0), S(1, 1), S(1, 2), S(2, 0), S(2, 1), S(2, 2), S(3, 2)};
  k.generate = [rows_of](const GenCtx& c) {
    const uint32_t K = c.shape.u32("k"), mode = c.shape.u32("mode");
    FCfg g = cfg_from(c, rows_of(c.shape.get("set")), K);
    if (mode != 2) g.chunk = 1;
    const uint32_t nmat = static_cast<uint32_t>(g.rows.size());
    for (uint32_t m = 0; m < nmat; ++m) g.w->push_back(make_w(g.ty, c.kind, g.rows[m], K, c.rng));
    g.x.push_back(make_x(c.kind, K, c.rng));
    g.note = strf("set %lld (%u matrices), mode %u", static_cast<long long>(c.shape.get("set")), nmat, mode);
    Problem p = build_f(g);
    p.barrier_between_launches = (mode == 1);
    return p;
  };
}
