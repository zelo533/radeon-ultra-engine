// nc_mv_k: the dense mat-vec of Mistral 5 Nano with its output epilogues (GLSL: glsl/nc_mv_k.comp, a copy of mv_k.comp reduced to one matrix;
// decoders glsl/include/dec_k.glsl, hyper-connection arithmetic glsl/include/nc_hc.glsl). Two registrations share the shader:
//   nc_mv_hcw    EPI 1: the residual write-back of the three hyper-connection streams (nc_ops hc_write): the row value y (+ xadd with ADDX) is
//                folded into stream_s = a_s + w_s * u. Diagonal mix (MIX 0, what the model has) and a general 3 x 3 mix (MIX 1), in place or not.
//   nc_mv_relu2  EPI 0: the relu^2 soft clamp (nc_ops relu2_clamp) on float rows or in front of the act32 producer (the shared expert and dense FFN
//                up projections), and with VAL 0 the plain / act32 / ring outputs of mv_k (the copy is checked against the same emulation).
// Checks. The row value y is bit-identical to mv_k's: the CPU emulation of the shader's float arithmetic (mvh::emul_row, the one of mv_k's test)
// gives every row; hcw outputs are compared bit for bit with ref::nc::hc_write on that y; relu2 float rows within 2e-6 relative of the libm
// tanhf version (the hardware tanh is not bit-exact); act32 rows are valid encodings of the emulated values (exact for VAL 0, with the
// tanh tolerance for VAL 1); a duplicate column gives identical words (row-exactness). Only a sample of the rows of a big matrix is checked
// (the first and last 384 and every 31st): rows beyond 2048 are in it, a literal 2048 anywhere would show.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/mv_host.hpp"
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

namespace {

struct PcN {   // mirrors `PC` of nc_mv_k.comp
  uint64_t xq, xd, xs, w, y, rout, rin, mix, wgt, xadd;
  uint32_t rows, nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs, sn, rcs;
  float rl, rli;
  uint32_t pad;
};
static_assert(sizeof(PcN) == 136, "push constant mirror");

constexpr float kLimit = 16.0f;
constexpr uint8_t kPoisonByte = 0xCD;

struct NCfg {
  int ty = kQ8, layout = 0;
  uint32_t K = 3072, rows = 32, cols = 1, lpr = 32, wg = 256, ring = 0, pos = 30, out = 0, epi = 0, val = 0, mix = 0, addx = 0, inplace = 0, actd = 0, unr = 1;
  std::string kind;
  std::string note;
  std::shared_ptr<std::vector<uint8_t>> gguf = std::make_shared<std::vector<uint8_t>>();
  std::vector<Act32> acts;
  // EPI 1 data
  std::shared_ptr<std::vector<float>> rin = std::make_shared<std::vector<float>>(), xadd = std::make_shared<std::vector<float>>();
  float mixm[9] = {}, wv[3] = {};
};

bool row_checked(uint32_t r, uint32_t rows) { return r < 384 || r + 384 >= rows || r % 31 == 0; }
bool blk_checked(uint32_t b, uint32_t nblk) { return b < 12 || b + 12 >= nblk || b % 5 == 0; }

// act32 validity of one block of 32 values with a relative tolerance on the values (the hardware tanh): d within `drel`, q within 0.5 + qtol of the scaled value
bool block_valid(const float* v, const int8_t* q, const float* d, const int32_t* s, double drel, double qtol, std::string* why) {
  double maxabs = 0;
  for (int i = 0; i < 32; ++i) maxabs = std::fmax(maxabs, std::fabs(static_cast<double>(v[i])));
  int32_t s0 = 0, s1 = 0;
  for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[i];
  if (s[0] != s0 || s[1] != s1) { *why = "half sums do not match q"; return false; }
  if (maxabs == 0.0) {
    if (d[0] != 0.0f) { *why = strf("all-zero input but d = %g", static_cast<double>(d[0])); return false; }
    for (int i = 0; i < 32; ++i)
      if (q[i] != 0) { *why = strf("all-zero input but q[%d] = %d", i, q[i]); return false; }
    return true;
  }
  const double want_d = maxabs / 127.0;
  if (std::fabs(static_cast<double>(d[0]) - want_d) > drel * want_d) { *why = strf("d = %.9g, expected %.9g", static_cast<double>(d[0]), want_d); return false; }
  const double inv = 127.0 / maxabs;
  for (int i = 0; i < 32; ++i) {
    const double t = static_cast<double>(v[i]) * inv;
    if (std::fabs(static_cast<double>(q[i]) - t) > 0.5 + qtol) { *why = strf("q[%d] = %d for scaled value %.6f", i, q[i], t); return false; }
  }
  return true;
}

Problem build_n(const NCfg& c) {
  const uint32_t K = c.K, cols = c.cols, rows = c.rows;
  const uint32_t rpw = c.wg / c.lpr;
  const uint32_t rb = row_bytes_of(c.ty, K);
  Problem p;
  BufferSpec w;
  w.name = "w";
  w.role = Role::Weights;
  w.init = to_gpu_layout(c.ty, c.layout, *c.gguf);
  w.bytes = w.init.size();
  p.bufs.push_back(std::move(w));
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
  const uint32_t a32_d_off = (rows + 255) / 256 * 256, a32_s_off = a32_d_off + (rows / 8 + 255) / 256 * 256;
  uint32_t ystride = (rows * 4 + 15) / 16 * 16;
  if (c.out) ystride = (a32_s_off + rows / 4 + 255) / 256 * 256;
  const uint32_t slots = c.ring ? c.ring : cols;
  const uint32_t sn = rows, rcs = 3 * sn + 32;
  if (!c.epi) {
    BufferSpec y;
    y.name = "y"; y.role = Role::Output; y.bytes = static_cast<size_t>(ystride) * slots;
    p.bufs.push_back(std::move(y));   // buffer 4
    if (!c.out) p.checks = {Check{4, Elem::F32, 0.0, 0.0}};
  } else {
    // buffers 4 y (unused), 5 rin (Output with its initial data when in place), 6 mix, 7 wgt, 8 xadd, 9 rout
    BufferSpec y; y.name = "y"; y.role = Role::Output; y.bytes = 16;
    p.bufs.push_back(std::move(y));
    BufferSpec rin;
    rin.name = "rin"; rin.role = c.inplace ? Role::Output : Role::Input;
    rin.bytes = static_cast<size_t>(cols) * rcs * 4;
    rin.init.resize(rin.bytes);
    std::memcpy(rin.init.data(), c.rin->data(), rin.bytes);
    p.bufs.push_back(std::move(rin));
    BufferSpec mix; mix.name = "mix"; mix.role = Role::Input; mix.bytes = 36; mix.init.resize(36);
    std::memcpy(mix.init.data(), c.mixm, 36);
    p.bufs.push_back(std::move(mix));
    BufferSpec wg; wg.name = "wgt"; wg.role = Role::Input; wg.bytes = 12; wg.init.resize(12);
    std::memcpy(wg.init.data(), c.wv, 12);
    p.bufs.push_back(std::move(wg));
    BufferSpec xa; xa.name = "xadd"; xa.role = Role::Input; xa.bytes = static_cast<size_t>(ystride) * cols; xa.init.resize(xa.bytes);
    if (c.addx) std::memcpy(xa.init.data(), c.xadd->data(), std::min(xa.bytes, c.xadd->size() * 4));
    p.bufs.push_back(std::move(xa));
    BufferSpec ro; ro.name = "rout"; ro.role = Role::Output; ro.bytes = c.inplace ? 16 : static_cast<size_t>(cols) * rcs * 4;
    p.bufs.push_back(std::move(ro));
    p.checks = {Check{c.inplace ? 5u : 9u, Elem::F32, 0.0, 0.0}};
  }
  uint64_t weight_bytes = static_cast<uint64_t>(rows) * rb;
  p.weight_bytes = weight_bytes;
  p.note = c.note;
  const uint32_t nunits = K / unit_weights(c.ty);
  const NCfg cfg = c;
  const uint32_t groups = (rows + rpw - 1) / rpw;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PcN pc{};
    pc.xq = a[1]; pc.xd = a[2]; pc.xs = a[3]; pc.w = a[0]; pc.y = a[4];
    pc.rows = rows; pc.nunits = nunits; pc.row_bytes = rb; pc.pos = cfg.pos; pc.ring_len = cfg.ring; pc.ystride = ystride;
    pc.xq_cs = xq_cs; pc.xd_cs = xd_cs; pc.xs_cs = xs_cs; pc.sn = sn; pc.rcs = rcs;
    pc.rl = kLimit; pc.rli = 1.0f / kLimit;
    if (cfg.epi) { pc.rin = a[5]; pc.mix = a[6]; pc.wgt = a[7]; pc.xadd = a[8]; pc.rout = cfg.inplace ? a[5] : a[9]; }
    return std::vector<Launch>{Launch::make(pc, groups)};
  };

  auto gguf = c.gguf;
  auto ycache = std::make_shared<std::vector<std::vector<float>>>(cols, std::vector<float>(rows, NAN));   // emulated row values by (column, row), lazily
  auto yemul = [=](uint32_t col, uint32_t r) {
    float& y = (*ycache)[col][r];
    if (std::isnan(y)) y = emul_row(cfg.ty, gguf->data() + static_cast<size_t>(r) * rb, K, cfg.acts[col], cfg.lpr);
    return y;
  };
  uint32_t dup = 0;   // the column that repeats column 0 completely (row-exactness)
  for (uint32_t col = 1; col < cols; ++col)
    if (std::memcmp(c.acts[col].q.data(), c.acts[0].q.data(), K) == 0 && c.acts[col].d == c.acts[0].d) dup = col;

  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    if (cfg.epi) {
      const size_t ob = cfg.inplace ? 5 : 9;
      const size_t n = static_cast<size_t>(cols) * rcs;
      out.expected[ob].assign(n * 4, kPoisonByte);
      if (cfg.inplace) std::memcpy(out.expected[ob].data(), cfg.rin->data(), n * 4);
      out.tol[ob].assign(n, 0.0);
      float* eo = reinterpret_cast<float*>(out.expected[ob].data());
      for (uint32_t col = 0; col < cols; ++col)
        for (uint32_t r = 0; r < rows; ++r) {
          if (!row_checked(r, rows)) { for (uint32_t s = 0; s < 3; ++s) { eo[col * rcs + s * sn + r] = 0.0f; out.tol[ob][col * rcs + s * sn + r] = 3e38; } continue; }
          float u = yemul(col, r);
          if (cfg.addx) u = (*cfg.xadd)[static_cast<size_t>(col) * (ystride / 4) + r] + u;
          float st[3];
          for (uint32_t s = 0; s < 3; ++s) st[s] = (*cfg.rin)[static_cast<size_t>(col) * rcs + s * sn + r];
          ref::nc::hc_write(st, 1, cfg.mixm, cfg.wv, &u);
          for (uint32_t s = 0; s < 3; ++s) eo[col * rcs + s * sn + r] = st[s];
        }
      return;
    }
    if (cfg.out) return;
    out.expected[4].assign(static_cast<size_t>(ystride) * slots, kPoisonByte);
    out.tol[4].assign(static_cast<size_t>(ystride) / 4 * slots, 0.0);
    float* yo = reinterpret_cast<float*>(out.expected[4].data());
    for (uint32_t col = 0; col < cols; ++col) {
      const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
      for (uint32_t r = 0; r < rows; ++r) {
        const size_t idx = static_cast<size_t>(slot) * (ystride / 4) + r;
        if (!row_checked(r, rows)) { yo[idx] = 0.0f; out.tol[4][idx] = 3e38; continue; }
        float y = yemul(col, r);
        if (cfg.val) {
          float t;
          ref::nc::relu2_clamp(&y, &t, 1, kLimit);
          out.tol[4][idx] = 2e-6 * std::fabs(static_cast<double>(t)) + 1e-30;
          y = t;
        }
        yo[idx] = y;
      }
    }
  };
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    if (cfg.epi) {
      const std::vector<uint8_t>& g = got[cfg.inplace ? 5 : 9];
      if (dup && std::memcmp(g.data(), g.data() + static_cast<size_t>(dup) * rcs * 4, static_cast<size_t>(3) * sn * 4) != 0)
        return strf("row-exact: epilogue column %u differs from column 0 on identical input", dup);
      return "";
    }
    if (cfg.out) {   // act32 rows: every checked block is a valid encoding of the emulated (relu2) values; the duplicate column is identical
      const uint32_t nblk = rows / 32;
      for (uint32_t col = 0; col < cols; ++col) {
        const uint32_t slot = cfg.ring ? (cfg.pos + col) % cfg.ring : col;
        const uint8_t* base = got[4].data() + static_cast<size_t>(slot) * ystride;
        const int8_t* q = reinterpret_cast<const int8_t*>(base);
        const float* d = reinterpret_cast<const float*>(base + a32_d_off);
        const int32_t* s = reinterpret_cast<const int32_t*>(base + a32_s_off);
        for (uint32_t b = 0; b < nblk; ++b) {
          if (!blk_checked(b, nblk)) continue;
          float v[32];
          for (uint32_t i = 0; i < 32; ++i) {
            v[i] = yemul(col, 32 * b + i);
            if (cfg.val) { float t; ref::nc::relu2_clamp(&v[i], &t, 1, kLimit); v[i] = t; }
          }
          std::string why;
          const bool ok = cfg.val ? block_valid(v, q + 32 * b, d + b, s + 2 * b, 2e-6, 1.5e-3, &why) : act32_valid(v, 32, q + 32 * b, d + b, s + 2 * b, &why);
          if (!ok) return strf("column %u block %u: not a valid act32 encoding: %s", col, b, why.c_str());
        }
        if (col == dup && dup) {
          const uint8_t* b0 = got[4].data() + static_cast<size_t>(cfg.ring ? cfg.pos % cfg.ring : 0) * ystride;
          if (std::memcmp(base, b0, rows) != 0 || std::memcmp(base + a32_d_off, b0 + a32_d_off, rows / 8) != 0 || std::memcmp(base + a32_s_off, b0 + a32_s_off, rows / 4) != 0)
            return strf("row-exact: act32 column %u differs from column 0 on identical input", dup);
        }
      }
      return "";
    }
    if (dup) {   // float rows: identical words
      const uint32_t s0 = cfg.ring ? cfg.pos % cfg.ring : 0, sd = cfg.ring ? (cfg.pos + dup) % cfg.ring : dup;
      if (std::memcmp(got[4].data() + static_cast<size_t>(s0) * ystride, got[4].data() + static_cast<size_t>(sd) * ystride, rows * 4) != 0)
        return strf("row-exact: column %u differs from column 0 on identical input", dup);
    }
    return "";
  };
  return p;
}

bool valid_nc(const Params& v, const Params& s, bool epi) {
  const int ty = static_cast<int>(v.get("type")), layout = static_cast<int>(v.get("layout"));
  const int64_t lpr = v.get("lpr"), wg = v.get("wg"), wave = v.get("wave"), K = s.get("k"), rows = s.get("rows"), cols = v.get("cols");
  if (wg % wave != 0 || lpr > wave || lpr > wg) return false;
  if (ty == kQ8 && layout != 0) return false;
  if (layout == 1 && K % 2048 != 0) return false;
  if (K % unit_weights(ty) != 0) return false;
  if (ty != kQ8 && K % 256 != 0) return false;
  if (v.get("actd") != 0 && (cols < 3 || v.get("unr") != 1)) return false;
  if (s.get("ring", 0) != 0 && (s.get("ring", 0) < cols || epi)) return false;
  const bool big = rows * K > (1 << 22);
  if (big && (v.get("unr") != 1 || v.get("actd") != 0 || wg != 256 || (cols != 1 && cols != 8) || (lpr != 32 && !(v.get("out", 0) == 1 && lpr == 8)))) return false;
  if (epi) {
    if (lpr < 4) return false;
    const int64_t extras = v.get("mix") + v.get("addx") + v.get("inplace");
    if (extras != 0 && (v.get("unr") != 1 || v.get("actd") != 0 || wg != 256 || (lpr != 8 && lpr != 32) || cols == 4)) return false;
    if (big && extras != 0 && !(ty == kQ8 && v.get("mix") + v.get("addx") + v.get("inplace") == 3)) return false;
  } else {
    if (v.get("val") != 0 && v.get("unr") != 1 && v.get("out") == 0) return false;
    if (v.get("out") == 1 && ((wg / lpr) % 32 != 0 || rows % 32 != 0 || cols * (wg / lpr) > wg)) return false;   // act32 rows: one wave per (column, block) pair, so COLS * WG/LPR <= WG
    if (v.get("val") != 0 && v.get("actd") != 0) return false;
  }
  return true;
}

void define_axes(KernelDef& k, bool epi) {
  k.spec_axis("wg", 0, {128, 256}, 256);
  k.spec_axis("lpr", 1, {4, 8, 16, 32}, 32);
  k.spec_axis("type", 2, {0, 1, 2, 3}, kQ8);   // 0 Q8_0, 1 Q4_K, 2 Q5_K, 3 Q6_K
  k.spec_axis("cols", 3, {1, 2, 4, 8}, 1);
  k.spec_axis("unr", 4, {1, 2}, 1);
  k.spec_axis("layout", 5, {0, 1}, 0);   // 0 GGUF, 1 LTL-K (K % 2048 == 0)
  k.spec_axis("actd", 16, {0, 4}, 0);
  if (epi) {
    k.spec_axis("mix", 12, {0, 1}, 0);       // 1: general 3 x 3 mix (the model's is diagonal)
    k.spec_axis("addx", 13, {0, 1}, 0);      // 1: y + xadd (shared expert sum)
    k.info_axis("inplace", {0, 1}, 0);       // 1: rout = rin
  } else {
    k.spec_axis("out", 9, {0, 1}, 0);        // 1: act32 rows
    k.spec_axis("val", 11, {0, 1}, 1);       // 1: relu^2 soft clamp
  }
  k.spec_axis("epi", 10, {epi ? 1 : 0}, epi ? 1 : 0);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "exact"};
  k.valid = [epi](const Params& v, const Params& s) { return valid_nc(v, s, epi); };
}

NCfg cfg_for(const GenCtx& c, bool epi) {
  NCfg g;
  g.ty = static_cast<int>(c.variant.get("type"));
  g.layout = static_cast<int>(c.variant.get("layout"));
  g.K = c.shape.u32("k");
  g.rows = c.shape.u32("rows");
  g.cols = c.variant.u32("cols");
  g.lpr = c.variant.u32("lpr");
  g.wg = c.variant.u32("wg");
  g.unr = c.variant.u32("unr");
  g.actd = c.variant.u32("actd");
  g.epi = epi ? 1 : 0;
  if (epi) {
    g.mix = c.variant.u32("mix"); g.addx = c.variant.u32("addx"); g.inplace = c.variant.u32("inplace");
  } else {
    g.out = c.variant.u32("out"); g.val = c.variant.u32("val");
    g.ring = static_cast<uint32_t>(c.shape.get("ring", 0));
    g.pos = static_cast<uint32_t>(c.shape.get("pos", 30));
  }
  g.kind = c.kind;
  return g;
}

void fill_data(NCfg& g, Rng& rng) {
  const bool big = static_cast<uint64_t>(g.rows) * row_bytes_of(g.ty, g.K) > (64u << 20);
  if (big) {   // benchmark-size matrix: a cheap pseudo-random fill from the first rows
    std::vector<uint8_t> w = gen_blocks(g.ty, "random", std::min<uint32_t>(g.rows, 4096), g.K, rng);
    const size_t full = static_cast<size_t>(g.rows) * row_bytes_of(g.ty, g.K);
    g.gguf->resize(full);
    for (size_t off = 0; off < full; off += w.size()) std::memcpy(g.gguf->data() + off, w.data(), std::min(w.size(), full - off));
  } else {
    *g.gguf = gen_blocks(g.ty, g.kind, g.rows, g.K, rng);
  }
  for (uint32_t col = 0; col < g.cols; ++col) g.acts.push_back(make_act(g.kind, g.K, rng));
  if (g.cols > 1) g.acts[std::min<uint32_t>(5, g.cols - 1)] = g.acts[0];   // duplicate input for the row-exact check
}

}  // namespace

RUE_KERNEL(nc_mv_hcw) {
  k.shader = "nc_mv_k";
  k.doc = "Mistral 5 Nano dense mat-vec (Q8_0/Q4_K/Q5_K/Q6_K x act32) with the 3-stream residual write-back epilogue (diagonal or general mix, optional added row, in place)";
  define_axes(k, true);
  auto S = [](int64_t rows, int64_t kk) { return Params{{"rows", rows}, {"k", kk}}; };
  // awkward small shapes, then the model's: wo 3072 x 4096, GDP out 3072 x 1536, dense FFN down 3072 x 12288, latent up 3072 x 768
  k.parity_shapes = {S(1, 256), S(7, 768), S(33, 1536), S(100, 3072), S(64, 4096), S(96, 2048), S(3072, 1536), S(3072, 4096), S(3072, 12288), S(3072, 768)};
  k.bench_shapes = {S(3072, 4096), S(3072, 1536), S(3072, 12288), S(3072, 768)};
  k.generate = [](const GenCtx& c) {
    NCfg g = cfg_for(c, true);
    Rng& rng = c.rng;
    fill_data(g, rng);
    const uint32_t sn = g.rows, rcs = 3 * sn + 32;
    g.rin->assign(static_cast<size_t>(g.cols) * rcs, 0.0f);
    for (uint32_t col = 0; col < g.cols; ++col)
      for (uint32_t s = 0; s < 3; ++s)
        for (uint32_t r = 0; r < g.rows; ++r) (*g.rin)[static_cast<size_t>(col) * rcs + s * sn + r] = static_cast<float>(rng.normal() * (g.kind == "exact" ? 4.0 : 1.5));
    const uint32_t ystride = (g.rows * 4 + 15) / 16 * 16;
    g.xadd->assign(static_cast<size_t>(g.cols) * (ystride / 4), 0.0f);
    for (uint32_t col = 0; col < g.cols; ++col)
      for (uint32_t r = 0; r < g.rows; ++r) (*g.xadd)[static_cast<size_t>(col) * (ystride / 4) + r] = static_cast<float>(rng.normal() * 2.0);
    if (g.cols > 1) {   // the duplicate column repeats column 0 completely
      const uint32_t d = std::min<uint32_t>(5, g.cols - 1);
      std::copy(g.rin->begin(), g.rin->begin() + rcs, g.rin->begin() + static_cast<size_t>(d) * rcs);
      std::copy(g.xadd->begin(), g.xadd->begin() + ystride / 4, g.xadd->begin() + static_cast<size_t>(d) * (ystride / 4));
    }
    for (int i = 0; i < 9; ++i) g.mixm[i] = 0.0f;
    for (int s = 0; s < 3; ++s) {
      g.mixm[s * 4] = static_cast<float>(rng.uniform(0.9, 1.0));   // diag(1 - 0.1 sigmoid(-logit))
      g.wv[s] = static_cast<float>(rng.uniform(0.0, 2.0));          // 2 sigmoid(logit)
    }
    if (g.mix)   // general mix: every entry used
      for (int i = 0; i < 9; ++i)
        if (i % 4 != 0) g.mixm[i] = static_cast<float>(rng.uniform(-0.5, 0.5));
    g.note = strf("%u x %u, %u columns, type %d layout %d mix %u addx %u inplace %u", g.rows, g.K, g.cols, g.ty, g.layout, g.mix, g.addx, g.inplace);
    return build_n(g);
  };
}

RUE_KERNEL(nc_mv_relu2) {
  k.shader = "nc_mv_k";
  k.doc = "Mistral 5 Nano dense mat-vec with the relu^2 soft-clamp value hook, float rows or act32 rows (shared expert / dense FFN up projection); VAL 0: the plain and act32 outputs of mv_k";
  define_axes(k, false);
  auto S = [](int64_t rows, int64_t kk, int64_t ring = 0) { return Params{{"rows", rows}, {"k", kk}, {"ring", ring}, {"pos", 30}}; };
  // shapes with rows % 32 == 0 serve the act32 output as well; the model's: dense FFN up 12288 x 3072, shared expert up 4096 x 3072, shared / dense inputs of K = 1536, 768
  k.parity_shapes = {S(32, 256), S(64, 768), S(96, 1536), S(160, 3072), S(64, 4096), S(96, 2048), S(64, 2048, 11), S(13, 3072), S(12288, 3072), S(4096, 3072)};
  k.bench_shapes = {S(12288, 3072), S(4096, 3072)};
  k.generate = [](const GenCtx& c) {
    NCfg g = cfg_for(c, false);
    fill_data(g, c.rng);
    g.note = strf("%u x %u, %u columns, type %d layout %d out %u val %u", g.rows, g.K, g.cols, g.ty, g.layout, g.out, g.val);
    return build_n(g);
  };
}
