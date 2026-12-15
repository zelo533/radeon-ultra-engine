// head_pre: the preselector of the two-stage head (GLSL: glsl/head_pre.comp). Scores every row from the pre array (2 or 3 high bits of
// the Q6_K quants + scales + d) and keeps the NC best rows per workgroup of 1,024 rows. Reference: head_common.hpp row_score(mode 2 / 3).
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
  uint64_t pre, b3, xq, xd, xs, cand_id, cand_sc;
  uint64_t low, kappa, uflag, pairs, cnt, ctrl, result, samp;   // FUSE = 1 only (kernel head_front), samp: noise records (this form: optional)
  uint32_t rows, nwg, samp_stride, pad0;
};
constexpr uint32_t kSampStride = 64;

Problem build_pre(const GenCtx& c, Split w, std::vector<Act32> x, const std::string& note) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t COLS = c.variant.u32("cols"), NC = c.variant.u32("nc"), PB = c.variant.u32("pb");
  Problem p;
  BufferSpec pre, b3, xq, xd, xs, ci, cs, sp;
  const bool NOISE = c.variant.get("noise", 0) != 0;
  const uint64_t nseed = 0xABCDEF0123ull ^ c.rng.u64();
  const uint32_t npos0 = c.rng.below(50000);
  const float na = 1.0f / 0.9f;
  pre.name = "pre"; pre.role = Role::Weights; pre.bytes = w.pre.size(); pre.init = w.pre;
  b3.name = "b3";
  if (PB == 3) { b3.role = Role::Weights; b3.bytes = w.b3.size(); b3.init = w.b3; }
  else { b3.role = Role::Input; b3.bytes = 16; }
  pack_act_columns(x, COLS, xq, xd, xs);
  ci.name = "cand_id"; ci.role = Role::Output; ci.bytes = size_t(COLS) * nwg * NC * 4;
  cs.name = "cand_sc"; cs.role = Role::Output; cs.bytes = size_t(COLS) * nwg * NC * 4;
  sp.name = "samp"; sp.role = Role::Input; sp.bytes = size_t(COLS) * kSampStride; sp.init.assign(sp.bytes, 0);
  if (NOISE)
    for (uint32_t col = 0; col < COLS; ++col) {
      uint32_t w6[8] = {1u, 0, npos0 + col, uint32_t(nseed), uint32_t(nseed >> 32), 0, 0, 0};
      std::memcpy(&w6[1], &na, 4);
      std::memcpy(&sp.init[size_t(col) * kSampStride], w6, 32);
    }
  p.bufs = {pre, b3, xq, xd, xs, ci, cs, sp};
  p.checks = {Check{5, Elem::U32, 0, 0}, Check{6, Elem::F32, 1e-30, 0}};
  p.weight_bytes = uint64_t(rows) * (kPreRow + (PB == 3 ? kB3Row : 0));
  p.note = strf("%u rows x %u cols, pb=%u nc=%u, %s", rows, COLS, PB, NC, note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], 0, 0, 0, 0, 0, 0, 0, NOISE ? a[7] : 0, rows, nwg, kSampStride, 0}, nwg)};
  };
  auto xs_ = std::make_shared<std::vector<Act32>>(x);
  auto w_ = std::make_shared<Split>(std::move(w));
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<uint32_t> ids(size_t(COLS) * nwg * NC, kNoId);
    std::vector<float> sc(size_t(COLS) * nwg * NC, neg_inf());
    for (uint32_t col = 0; col < COLS; ++col) {
      const Act32& a = (*xs_)[col % xs_->size()];
      std::vector<float> s(rows);
      for (uint32_t r = 0; r < rows; ++r) {
        float sv = row_score(*w_, r, a, int(PB));
        if (NOISE) sv = rue::gumbel::perturbed(sv, na, rue::gumbel::gumbel(nseed, npos0 + col, r));
        s[r] = clean(sv);
      }
      for (uint32_t g = 0; g < nwg; ++g) {
        std::vector<Ent> e;
        for (uint32_t r = g * kWgRows; r < std::min(rows, (g + 1) * kWgRows); ++r) e.push_back(Ent{s[r], r});
        auto lst = top_list(e, NC, NC);
        for (uint32_t t = 0; t < NC; ++t) {
          ids[(size_t(col) * nwg + g) * NC + t] = lst[t].id;
          sc[(size_t(col) * nwg + g) * NC + t] = lst[t].v;
        }
      }
    }
    out.expected[5].resize(ids.size() * 4);
    std::memcpy(out.expected[5].data(), ids.data(), ids.size() * 4);
    out.expected[6].resize(sc.size() * 4);
    std::memcpy(out.expected[6].data(), sc.data(), sc.size() * 4);
  };
  return p;
}
void axes(KernelDef& k) {
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 8}, 1);
  k.spec_axis("nc", 2, {16, 32}, 16);
  k.spec_axis("pb", 3, {2, 3}, 2);
  k.spec_axis("rpw", 5, {1, 2, 4, 8, 16}, 4);
  k.spec_axis("fuse", 6, {0}, 0);
  k.spec_axis("red", 12, {0, 1, 2}, 0);   // 1, 2: transposed row reduction (pb = 2 only)
  k.info_axis("noise", {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return v.get("red") == 0 || (v.get("pb") == 2 && v.get("cols") <= 4); };   // red: LDS (the unfused lists + the score scratch) limits it to 4 columns
}
}  // namespace

RUE_KERNEL(head_pre) {
  k.doc = "two-stage head preselector: approximate scores from the high bits (pb=2/3), per-workgroup top-NC candidates (random data)";
  k.shader = "head_pre";
  axes(k);
  k.parity_shapes = {Params{{"rows", 1}}, Params{{"rows", 33}}, Params{{"rows", 1000}}, Params{{"rows", 1024}}, Params{{"rows", 1025}}, Params{{"rows", 3000}}};
  k.bench_shapes = {Params{{"rows", 248320}}};
  k.generate = [](const GenCtx& c) {
    const bool adv = c.kind == "adversarial";
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), adv);
    std::vector<Act32> x;
    for (int i = 0; i < 8; ++i) x.push_back(random_act(c.rng, adv));
    return build_pre(c, split_q6k(q6.data(), c.shape.u32("rows")), x, adv ? "adversarial" : "random");
  };
}

RUE_KERNEL(head_pre_real) {
  k.doc = "head_pre on real output.weight rows and real x_final vectors";
  k.shader = "head_pre";
  k.kinds = {"real"};
  axes(k);
  if (have_model()) {
    k.parity_shapes = {Params{{"rows", 3000}, {"row0", 0}}, Params{{"rows", 2100}, {"row0", 200000}}};
    k.bench_shapes = {Params{{"rows", 248320}, {"row0", 0}}};
  }
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), row0 = c.shape.u32("row0");
    const gguf::Tensor& t = model_file().get("output.weight");
    std::vector<uint8_t> q6(t.data + size_t(row0) * kQ6Row, t.data + size_t(row0 + rows) * kQ6Row);
    std::vector<Act32> x;
    std::string note = strf("output.weight rows %u..%u", row0, row0 + rows);
    if (!oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        for (int pos : {0, 3, 7, 23}) {
          std::vector<float> xv = set.load_f32(set.get(pos, "result_norm"));
          if (xv.size() == kK) x.push_back(act32_quantize(xv.data(), kK));
        }
        note += ", x_final of oracle short24";
      } catch (const rue::Error&) { x.clear(); }
    }
    while (x.size() < 8) x.push_back(random_act(c.rng, false));
    return build_pre(c, split_q6k(q6.data(), rows), x, note);
  };
}
