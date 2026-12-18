// head_exact: the full output head (exact Q6_K logits for COLS columns + per-workgroup top-K lists) and its fallback form
// (pair table, indirect dispatch). GLSL: glsl/head_exact.comp; layout and arithmetic: glsl/include/head_q6.glsl and head_common.hpp.
// Registered: head_exact (random / adversarial data, awkward shapes + the production shape for bench) and head_exact_real
// (rows of the real output.weight and x_final of the oracle dumps; absent when RUE_MODEL is unset).
#include <cmath>
#include <cstring>

#include "kernels/defs/head_common.hpp"
#include "kernels/head_gumbel.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
struct PC {
  uint64_t pre, low, xq, xd, xs, logits, lst_id, lst_val, pairs, cnt, samp, lse;
  uint32_t rows, nwg, samp_stride, pad0;
};
constexpr uint32_t kSampStride = 64;

struct ExactData {
  Split w;
  std::vector<Act32> x;     // one per column
  std::string note;
};


void define_axes(KernelDef& k) {
  k.spec_axis("cols", 1, {1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("kout", 2, {1, 20}, 20);
  k.spec_axis("mode", 3, {0, 1}, 0);
  k.spec_axis("wl", 4, {0, 1}, 1);
  k.spec_axis("rpw", 5, {1, 2, 4, 8, 16}, 4);
  k.info_axis("noise", {0, 1}, 0);   // 1: Gumbel noise on the ranked values (sampling records buffer), temperature 0.7
  k.spec_axis("lse", 6, {0, 1}, 0);  // 1: the log-sum-exp parts (M, S) of every workgroup's raw logits (top-p over the whole vocabulary)
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return !(v.get("mode") == 1 && (v.get("cols") != 1 || v.get("wl") == 1)) && !(v.get("lse") == 1 && v.get("mode") == 1); };
}

Problem build_exact(const GenCtx& c, ExactData d) {
  const uint32_t rows = d.w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t COLS = c.variant.u32("cols"), KOUT = c.variant.u32("kout"), MODE = c.variant.u32("mode"), WL = c.variant.u32("wl");
  const bool NOISE = c.variant.get("noise", 0) != 0;
  const bool LSE = c.variant.get("lse", 0) != 0;
  const uint64_t seed = 0x1234567890ABCDEFull ^ c.rng.u64();
  const uint32_t pos0 = c.rng.below(100000);
  const float inv_t = 1.0f / 0.7f;
  const uint32_t ncols = MODE == 1 ? 3 : COLS;
  while (d.x.size() < ncols) d.x.push_back(d.x[0]);
  d.x.resize(ncols);
  // pairs for the fallback form: every (column, wg) of a pseudo-random subset, plus guard entries after cnt
  std::vector<uint32_t> pairs;
  uint32_t npairs = 0;
  if (MODE == 1) {
    const uint32_t want = c.shape.has("pairs") ? c.shape.u32("pairs") : 0;   // bench: an exact number of pairs
    if (want > 0) {
      for (uint32_t i = 0; i < want; ++i) pairs.push_back(((i % ncols) << 16) | ((i * 37) % nwg));
    } else {
      for (uint32_t col = 0; col < ncols; ++col)
        for (uint32_t g = 0; g < nwg; ++g)
          if (((col * 7 + g * 3 + c.rng.u32()) & 3u) != 0 || nwg == 1) pairs.push_back((col << 16) | g);
    }
    if (pairs.empty()) pairs.push_back(0);
    npairs = uint32_t(pairs.size());
  }
  const uint32_t grid = MODE == 0 ? nwg : (c.shape.has("grid") ? c.shape.u32("grid") : npairs + 2);   // mode 1: groups beyond the count must do nothing (bench: --shape grid=N measures the empty ones)
  Problem p;
  BufferSpec pre, low, xq, xd, xs, lg, li, lv, pr, cn, sp, ls;
  pre.name = "pre"; pre.role = Role::Weights; pre.bytes = d.w.pre.size(); pre.init = d.w.pre;
  low.name = "low"; low.role = Role::Weights; low.bytes = d.w.low.size(); low.init = d.w.low;
  xq.name = "xq"; xq.role = Role::Input; xq.bytes = size_t(ncols) * kK;
  xd.name = "xd"; xd.role = Role::Input; xd.bytes = size_t(ncols) * kK / 32 * 4;
  xs.name = "xs"; xs.role = Role::Input; xs.bytes = size_t(ncols) * kK / 16 * 4;
  for (uint32_t col = 0; col < ncols; ++col) {
    const Act32& a = d.x[col];
    xq.init.insert(xq.init.end(), reinterpret_cast<const uint8_t*>(a.q.data()), reinterpret_cast<const uint8_t*>(a.q.data()) + kK);
    xd.init.insert(xd.init.end(), reinterpret_cast<const uint8_t*>(a.d.data()), reinterpret_cast<const uint8_t*>(a.d.data()) + kK / 8);
    xs.init.insert(xs.init.end(), reinterpret_cast<const uint8_t*>(a.s.data()), reinterpret_cast<const uint8_t*>(a.s.data()) + kK / 4);
  }
  lg.name = "logits";
  lg.role = WL ? Role::Output : Role::Input;
  lg.bytes = WL ? size_t(ncols) * rows * 4 : 16;
  const uint32_t nlists = MODE == 0 ? ncols * nwg : npairs;
  li.name = "lst_id"; li.role = Role::Output; li.bytes = size_t(nlists) * kList * 4;
  lv.name = "lst_val"; lv.role = Role::Output; lv.bytes = size_t(nlists) * kList * 4;
  pr.name = "pairs"; pr.role = Role::Input; pr.bytes = std::max<size_t>(16, size_t(pairs.size()) * 4);
  pr.init.resize(pr.bytes);
  if (!pairs.empty()) std::memcpy(pr.init.data(), pairs.data(), pairs.size() * 4);
  cn.name = "cnt"; cn.role = Role::Input; cn.bytes = 16; cn.init.resize(16); std::memcpy(cn.init.data(), &npairs, 4);
  sp.name = "samp"; sp.role = Role::Input; sp.bytes = size_t(ncols) * kSampStride; sp.init.assign(sp.bytes, 0);
  if (NOISE)
    for (uint32_t col = 0; col < ncols; ++col) {
      uint32_t w[8] = {1u, 0, pos0 + col, uint32_t(seed), uint32_t(seed >> 32), 0, 0, 0};
      std::memcpy(&w[1], &inv_t, 4);
      std::memcpy(&sp.init[size_t(col) * kSampStride], w, 32);
    }
  ls.name = "lse"; ls.role = LSE ? Role::Output : Role::Input; ls.bytes = LSE ? std::max<size_t>(16, size_t(ncols) * nwg * 8) : 16;
  p.bufs = {pre, low, xq, xd, xs, lg, li, lv, pr, cn, sp, ls};
  p.checks = {Check{6, Elem::U32, 0, 0}, Check{7, Elem::F32, 1e-30, 0}};
  if (WL) p.checks.push_back(Check{5, Elem::F32, 1e-30, 0});
  if (LSE) p.checks.push_back(Check{11, Elem::F32, 1e-30, 0});
  p.weight_bytes = uint64_t(rows) * (kPreRow + kLowRow);
  p.note = strf("%u rows x %u cols (%s), %s", rows, COLS, MODE ? "pair mode" : "full head", d.note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], NOISE ? a[10] : 0, LSE ? a[11] : 0, rows, nwg, kSampStride, 0}, grid)};
  };
  auto xs_ = std::make_shared<std::vector<Act32>>(d.x);
  auto w_ = std::make_shared<Split>(std::move(d.w));
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<float> score(size_t(ncols) * rows);
    std::vector<double> terms(size_t(ncols) * rows);
    for (uint32_t col = 0; col < ncols; ++col)
      for (uint32_t r = 0; r < rows; ++r) {
        score[size_t(col) * rows + r] = row_score(*w_, r, (*xs_)[col], 0);
        terms[size_t(col) * rows + r] = row_abs_terms(*w_, r, (*xs_)[col]);
      }
    if (WL) {
      out.expected[5].resize(score.size() * 4);
      std::memcpy(out.expected[5].data(), score.data(), score.size() * 4);
      out.tol[5].assign(score.size(), 0.0);
      for (size_t i = 0; i < score.size(); ++i) out.tol[5][i] = 2e-5 * terms[i];
    }
    std::vector<uint32_t> ids(size_t(nlists) * kList, kNoId);
    std::vector<float> vals(size_t(nlists) * kList, neg_inf());
    std::vector<double> tol(size_t(nlists) * kList, 0.0);
    for (uint32_t li_ = 0; li_ < nlists; ++li_) {
      uint32_t col, g;
      if (MODE == 0) { col = li_ / nwg; g = li_ % nwg; } else { col = pairs[li_] >> 16; g = pairs[li_] & 0xFFFF; }
      std::vector<Ent> e;
      for (uint32_t r = g * kWgRows; r < std::min(rows, (g + 1) * kWgRows); ++r) {
        float sv = score[size_t(col) * rows + r];
        if (NOISE) sv = rue::gumbel::perturbed(sv, inv_t, rue::gumbel::gumbel(seed, pos0 + col, r));
        e.push_back(Ent{clean(sv), r});
      }
      auto lst = top_list(e, KOUT, kList);
      for (uint32_t t = 0; t < kList; ++t) {
        ids[size_t(li_) * kList + t] = lst[t].id;
        vals[size_t(li_) * kList + t] = lst[t].v;
        if (lst[t].id != kNoId) tol[size_t(li_) * kList + t] = 2e-5 * terms[size_t(col) * rows + lst[t].id] * (NOISE ? inv_t : 1.0f);
      }
    }
    if (LSE) {
      // raw logits (no noise): per workgroup M, S in the kernel's order (wave = 128 rows, lane partials m = 0..3, butterfly, then the 8 waves)
      std::vector<float> lse(size_t(ncols) * nwg * 2, 0.0f);
      for (uint32_t col = 0; col < ncols; ++col)
        for (uint32_t g = 0; g < nwg; ++g) {
          float wm_[8], ws_[8];
          for (uint32_t wv = 0; wv < 8; ++wv) {
            float zv[32][4];
            float wm = neg_inf();
            for (uint32_t lane = 0; lane < 32; ++lane)
              for (uint32_t m = 0; m < 4; ++m) {
                uint32_t row = g * kWgRows + wv * 128 + m * 32 + lane;
                zv[lane][m] = row < rows ? clean(score[size_t(col) * rows + row]) : neg_inf();
                wm = std::max(wm, zv[lane][m]);
              }
            float part[32];
            for (uint32_t lane = 0; lane < 32; ++lane) {
              float zs = 0.0f;
              if (wm != neg_inf()) for (uint32_t m = 0; m < 4; ++m) zs = zs + rue_exp(zv[lane][m] - wm);
              part[lane] = zs;
            }
            wm_[wv] = wm;
            ws_[wv] = row_sum_butterfly(part);
          }
          float M = neg_inf();
          for (uint32_t wv = 0; wv < 8; ++wv) M = std::max(M, wm_[wv]);
          float S = 0.0f;
          if (M != neg_inf()) for (uint32_t wv = 0; wv < 8; ++wv) S = S + ws_[wv] * rue_exp(wm_[wv] - M);
          lse[(size_t(col) * nwg + g) * 2] = M;
          lse[(size_t(col) * nwg + g) * 2 + 1] = S;
        }
      out.expected[11].resize(lse.size() * 4);
      std::memcpy(out.expected[11].data(), lse.data(), lse.size() * 4);
      out.expected[11].resize(std::max<size_t>(16, out.expected[11].size()), 0xCD);   // tiny buffers are padded to 16 bytes (untouched = poison)
      out.tol[11].assign(std::max<size_t>(4, lse.size()), 0.0);
      for (size_t i = 0; i < lse.size() / 2; ++i) out.tol[11][i * 2 + 1] = 1e-5 * std::fabs(double(lse[i * 2 + 1]));   // S goes through exp of z: a few ulp of slack
    }
    out.expected[6].resize(ids.size() * 4);
    std::memcpy(out.expected[6].data(), ids.data(), ids.size() * 4);
    out.expected[7].resize(vals.size() * 4);
    std::memcpy(out.expected[7].data(), vals.data(), vals.size() * 4);
    out.tol[7] = tol;
  };
  return p;
}

ExactData make_random_exact(const GenCtx& c, uint32_t rows) {
  ExactData d;
  const bool adv = c.kind == "adversarial";
  auto q6 = random_q6k(c.rng, rows, adv);
  d.w = split_q6k(q6.data(), rows);
  for (int i = 0; i < 8; ++i) d.x.push_back(random_act(c.rng, adv));
  d.note = adv ? "adversarial data" : "random data";
  return d;
}
}  // namespace

RUE_KERNEL(head_exact) {
  k.doc = "output head: exact Q6_K logits (split pre/low layout), COLS columns, per-workgroup top-K lists; pair mode for the fallback";
  k.shader = "head_exact";
  define_axes(k);
  k.parity_shapes = {Params{{"rows", 1}}, Params{{"rows", 33}}, Params{{"rows", 1000}}, Params{{"rows", 1024}}, Params{{"rows", 1025}}, Params{{"rows", 2600}}};
  k.bench_shapes = {Params{{"rows", 248320}}, Params{{"rows", 24576}}};
  k.generate = [](const GenCtx& c) { return build_exact(c, make_random_exact(c, c.shape.u32("rows"))); };
}

// real rows of output.weight and real x_final (oracle result_norm, positions of short24 / long2100)
RUE_KERNEL(head_exact_real) {
  k.doc = "head_exact on real output.weight rows and real x_final vectors of the oracle dumps";
  k.shader = "head_exact";
  k.kinds = {"real"};
  define_axes(k);
  if (have_model()) {
    k.parity_shapes = {Params{{"rows", 2600}, {"row0", 0}}, Params{{"rows", 1500}, {"row0", 123456}}, Params{{"rows", 700}, {"row0", 247620}}};
    k.bench_shapes = {Params{{"rows", 248320}, {"row0", 0}}};
  }
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), row0 = c.shape.u32("row0");
    const gguf::Tensor& t = model_file().get("output.weight");
    ExactData d;
    std::vector<uint8_t> q6(t.data + size_t(row0) * kQ6Row, t.data + size_t(row0 + rows) * kQ6Row);
    d.w = split_q6k(q6.data(), rows);
    d.note = strf("output.weight rows %u..%u", row0, row0 + rows);
    if (!oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        for (int pos : {0, 3, 7, 23}) {
          std::vector<float> xv = set.load_f32(set.get(pos, "result_norm"));
          if (xv.size() == kK) d.x.push_back(act32_quantize(xv.data(), kK));
        }
        d.note += ", x_final of oracle short24";
      } catch (const rue::Error&) { d.x.clear(); }
    }
    while (d.x.size() < 8) d.x.push_back(random_act(c.rng, false));
    return build_exact(c, std::move(d));
  };
}
