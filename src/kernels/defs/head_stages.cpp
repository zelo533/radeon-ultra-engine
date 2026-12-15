// The stages of the two-stage head after the preselector, each registered as its own kernel (the harness runs one shader per kernel):
//   head_rescore  exact logits of the candidates (gather), per-workgroup top lists        glsl/head_rescore.comp
//   head_guard    L* (k-th best candidate), ||x'||, unsafe workgroups (review F7)            glsl/head_guard.comp
//   head_plan     compaction of the unsafe flags into the fallback work list + indirect args glsl/head_plan.comp
//   head_final    merge of the exact lists + the sampler (rule documented in head_final.comp) glsl/head_final.comp
//   head_final_stat  100,000 draws of the sampler from one distribution: bit-exact against the reference AND a chi-square test.
// References: head_common.hpp. Real-data coverage of the chain lives in head_exact_real / head_pre_real and in tools/headstudy.
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>

#include "kernels/defs/head_common.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {

template <class T>
std::vector<uint8_t> raw(const std::vector<T>& v) {
  std::vector<uint8_t> o(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(o.data(), v.data(), o.size());
  return o;
}
BufferSpec mk(const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
  if (b.role != Role::Output && b.init.size() > b.bytes) b.bytes = b.init.size();
  return b;
}

// ---- head_rescore ------------------------------------------------------------------------------------------------
struct RescorePC { uint64_t pre, low, xq, xd, xs, cand_id, lst_id, lst_val; uint32_t rows, nwg; };

Problem build_rescore(const GenCtx& c, Split w, std::vector<Act32> x, uint32_t ncols, const std::string& note) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t NC = c.variant.u32("nc"), KOUT = c.variant.u32("kout");
  const bool adv = c.kind == "adversarial";
  std::vector<uint32_t> cand(size_t(ncols) * nwg * NC, kNoId);
  for (uint32_t col = 0; col < ncols; ++col)
    for (uint32_t g = 0; g < nwg; ++g) {
      uint32_t lo = g * kWgRows, hi = std::min(rows, lo + kWgRows), n = hi - lo;
      std::vector<uint32_t> pool(n);
      std::iota(pool.begin(), pool.end(), lo);
      for (uint32_t i = 0; i < NC && i < n; ++i) {
        uint32_t j = i + c.rng.below(n - i);
        std::swap(pool[i], pool[j]);
        cand[(size_t(col) * nwg + g) * NC + i] = (adv && c.rng.below(5) == 0) ? kNoId : pool[i];
      }
    }
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, ncols, xq, xd, xs);
  p.bufs = {mk("pre", Role::Weights, w.pre.size(), w.pre), mk("low", Role::Weights, w.low.size(), w.low), xq, xd, xs,
            mk("cand_id", Role::Input, cand.size() * 4, raw(cand)), mk("lst_id", Role::Output, size_t(ncols) * nwg * kList * 4),
            mk("lst_val", Role::Output, size_t(ncols) * nwg * kList * 4)};
  p.checks = {Check{6, Elem::U32, 0, 0}, Check{7, Elem::F32, 1e-30, 0}};
  size_t ncand = 0;
  for (uint32_t v : cand) ncand += v != kNoId;
  p.weight_bytes = ncand * (kPreRow + kLowRow);
  p.note = strf("%u rows, %u columns, nc=%u kout=%u, %zu candidate rows, %s", rows, ncols, NC, KOUT, ncand, note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(RescorePC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], rows, nwg}, nwg, ncols)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<uint32_t> ids(size_t(ncols) * nwg * kList, kNoId);
    std::vector<float> vals(size_t(ncols) * nwg * kList, neg_inf());
    std::vector<double> tol(vals.size(), 0.0);
    for (uint32_t col = 0; col < ncols; ++col)
      for (uint32_t g = 0; g < nwg; ++g) {
        std::vector<Ent> e;
        std::vector<double> terms(NC, 0.0);
        for (uint32_t t = 0; t < NC; ++t) {
          uint32_t id = cand[(size_t(col) * nwg + g) * NC + t];
          if (id == kNoId) continue;
          e.push_back(Ent{clean(row_score(*w_, id, (*x_)[col % x_->size()], 0)), id});
        }
        auto lst = top_list(e, KOUT, kList);
        for (uint32_t t = 0; t < kList; ++t) {
          ids[(size_t(col) * nwg + g) * kList + t] = lst[t].id;
          vals[(size_t(col) * nwg + g) * kList + t] = lst[t].v;
          if (lst[t].id != kNoId) tol[(size_t(col) * nwg + g) * kList + t] = 2e-5 * row_abs_terms(*w_, lst[t].id, (*x_)[col % x_->size()]);
        }
      }
    out.expected[6] = raw(ids);
    out.expected[7] = raw(vals);
    out.tol[7] = tol;
  };
  return p;
}

void rescore_axes(KernelDef& k) {
  k.spec_axis("nc", 2, {16, 32}, 16);
  k.spec_axis("kout", 3, {1, 20}, 20);
  k.subgroup_axis("wave", {32}, 32);
}

// ---- head_guard ---------------------------------------------------------------------------------------------------
struct GuardPC { uint64_t lst_id, lst_val, cand_sc, xq, xd, kappa, uflag, ucount, lstar; uint32_t nwg, k_guard; };

// ---- head_plan ---------------------------------------------------------------------------------------------------
struct PlanPC { uint64_t uflag, pairs, pair_of, cnt, args; uint32_t nwg, ncols; };

// ---- head_final --------------------------------------------------------------------------------------------------
struct FinalPC { uint64_t lst_id, lst_val, full_id, full_val, pair_of, ucount, counts, params, result, samp, lse; uint32_t nwg, kmerge, samp_stride, pad0; };

}  // namespace

RUE_KERNEL(head_rescore) {
  k.doc = "two-stage head: exact logits of the preselected candidates (gathered rows), per-workgroup top lists";
  rescore_axes(k);
  k.parity_shapes = {Params{{"rows", 1}, {"cols", 1}}, Params{{"rows", 40}, {"cols", 2}}, Params{{"rows", 1025}, {"cols", 3}}, Params{{"rows", 3000}, {"cols", 2}}};
  k.bench_shapes = {Params{{"rows", 248320}, {"cols", 1}}, Params{{"rows", 248320}, {"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    const bool adv = c.kind == "adversarial";
    uint32_t rows = c.shape.u32("rows"), ncols = c.shape.u32("cols");
    auto q6 = random_q6k(c.rng, rows, adv);
    std::vector<Act32> x;
    for (uint32_t i = 0; i < ncols; ++i) x.push_back(random_act(c.rng, adv));
    return build_rescore(c, split_q6k(q6.data(), rows), x, ncols, adv ? "adversarial" : "random");
  };
}

RUE_KERNEL(head_rescore_real) {
  k.doc = "head_rescore on the real output.weight and real x_final";
  k.shader = "head_rescore";
  k.kinds = {"real"};
  rescore_axes(k);
  if (have_model()) {
    k.parity_shapes = {Params{{"rows", 3000}, {"row0", 100000}, {"cols", 2}}};
    k.bench_shapes = {Params{{"rows", 248320}, {"row0", 0}, {"cols", 1}}};
  }
  k.generate = [](const GenCtx& c) {
    uint32_t rows = c.shape.u32("rows"), row0 = c.shape.u32("row0"), ncols = c.shape.u32("cols");
    const gguf::Tensor& t = model_file().get("output.weight");
    std::vector<uint8_t> q6(t.data + size_t(row0) * kQ6Row, t.data + size_t(row0 + rows) * kQ6Row);
    std::vector<Act32> x;
    std::string note = "output.weight";
    if (!oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        for (int pos : {1, 7}) {
          std::vector<float> xv = set.load_f32(set.get(pos, "result_norm"));
          if (xv.size() == kK) x.push_back(act32_quantize(xv.data(), kK));
        }
        note += " + oracle x_final";
      } catch (const rue::Error&) { x.clear(); }
    }
    while (x.size() < ncols) x.push_back(random_act(c.rng, false));
    return build_rescore(c, split_q6k(q6.data(), rows), x, ncols, note);
  };
}

// ---------------------------------------------------------------------------------------------------------------------
RUE_KERNEL(head_guard) {
  k.doc = "two-stage head guard: L* = k-th best candidate logit, ||x'||, unsafe workgroups (per-workgroup kappa table)";
  k.spec_axis("nc", 1, {16, 32}, 16);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"nwg", 1}, {"kg", 1}}, Params{{"nwg", 7}, {"kg", 5}}, Params{{"nwg", 243}, {"kg", 20}}, Params{{"nwg", 243}, {"kg", 1}}, Params{{"nwg", 100}, {"kg", 20}}};
  k.bench_shapes = {Params{{"nwg", 243}, {"kg", 1}}, Params{{"nwg", 243}, {"kg", 20}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t nwg = c.shape.u32("nwg"), kg = c.shape.u32("kg"), NC = c.variant.u32("nc"), ncols = 3;
    const bool adv = c.kind == "adversarial";
    Rng& rng = c.rng;
    std::vector<uint32_t> ids(size_t(ncols) * nwg * kList, kNoId);
    std::vector<float> vals(size_t(ncols) * nwg * kList, neg_inf());
    for (uint32_t col = 0; col < ncols; ++col)
      for (uint32_t g = 0; g < nwg; ++g) {
        std::vector<Ent> e;
        if (adv) {
          uint32_t n = 20 - rng.below(21);
          for (uint32_t i = 0; i < n; ++i) e.push_back(Ent{std::round(float(rng.normal() * 3.0) * 4.0f) / 4.0f, g * kWgRows + i * 17 + rng.below(16)});   // many ties across lists
        } else {   // the real shape of the data: the 20 best of the 1,024 logits of a workgroup
          for (uint32_t i = 0; i < kWgRows; ++i) e.push_back(Ent{float(rng.normal() * 3.0), (g * kWgRows + i) % kVocab});
        }
        auto l = top_list(e, 20, 20);
        for (uint32_t t = 0; t < 20; ++t) { ids[(size_t(col) * nwg + g) * 20 + t] = l[t].id; vals[(size_t(col) * nwg + g) * 20 + t] = l[t].v; }
      }
    // L* per column (reference merge), then tau / kappa
    std::vector<float> lstar(ncols);
    for (uint32_t col = 0; col < ncols; ++col) {
      std::vector<Ent> all;
      for (uint32_t i = 0; i < nwg * 20; ++i) all.push_back(Ent{vals[size_t(col) * nwg * 20 + i], ids[size_t(col) * nwg * 20 + i]});
      for (auto& e : all) if (e.v == neg_inf()) e.id = kNoId;
      auto m = top_list(all, kg, kg);
      lstar[col] = m[kg - 1].id == kNoId ? neg_inf() : m[kg - 1].v;
    }
    std::vector<float> tau(size_t(ncols) * nwg * NC), kappa(nwg);
    for (uint32_t i = 0; i < tau.size(); ++i) tau[i] = float(rng.normal() * 3.0 - 6.0);
    for (uint32_t g = 0; g < nwg; ++g) kappa[g] = adv && g % 3 == 0 ? 0.0f : float(rng.uniform(0.0, 0.08));
    if (adv)
      for (uint32_t col = 0; col < ncols; ++col)
        for (uint32_t g = 0; g < nwg; ++g) {
          float& t = tau[(size_t(col) * nwg + g) * NC + NC - 1];
          uint32_t m = (g + col) % 6;
          if (kappa[g] == 0.0f && std::isfinite(lstar[col])) {
            if (m == 0) t = lstar[col];                                        // exactly at the threshold: unsafe (>=)
            else if (m == 3) t = std::nextafter(lstar[col], 100.0f);            // one ulp above
            else if (m == 6 - 0) t = std::nextafter(lstar[col], -100.0f);       // (never) one ulp below
          }
          if (g % 7 == 5) t = neg_inf();                                        // a workgroup with fewer than NC rows
        }
    Act32 xa = random_act(rng, adv);
    std::vector<Act32> xs_{xa, random_act(rng, adv), random_act(rng, adv)};
    BufferSpec xq, xd, xs;
    pack_act_columns(xs_, ncols, xq, xd, xs);
    Problem p;
    p.bufs = {mk("lst_id", Role::Input, ids.size() * 4, raw(ids)), mk("lst_val", Role::Input, vals.size() * 4, raw(vals)),
              mk("cand_sc", Role::Input, tau.size() * 4, raw(tau)), xq, xd, mk("kappa", Role::Input, kappa.size() * 4, raw(kappa)),
              mk("uflag", Role::Output, size_t(ncols) * nwg * 4), mk("ucount", Role::Output, ncols * 4), mk("lstar", Role::Output, ncols * 4)};
    p.checks = {Check{6, Elem::U32, 0, 0}, Check{7, Elem::U32, 0, 0}, Check{8, Elem::U32, 0, 0}};
    p.note = strf("%u workgroups, k_guard=%u, nc=%u, 3 columns", nwg, kg, NC);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(GuardPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], nwg, kg}, ncols)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> uflag(size_t(ncols) * nwg), ucount(ncols);
      std::vector<float> ls(ncols);
      for (uint32_t col = 0; col < ncols; ++col) {
        const Act32& a = xs_[col];
        float blk[64];
        for (int b = 0; b < 64; ++b) {
          int sq = 0;
          for (int i = 0; i < 32; ++i) sq += int(a.q[b * 32 + i]) * int(a.q[b * 32 + i]);
          float t = float(sq) * a.d[b];
          blk[b] = t * a.d[b];
        }
        for (int s = 32; s > 0; s >>= 1) for (int i = 0; i < s; ++i) blk[i] = blk[i] + blk[i + s];
        float xn = std::sqrt(blk[0]);
        ls[col] = lstar[col];
        for (uint32_t g = 0; g < nwg; ++g) {
          float t = tau[(size_t(col) * nwg + g) * NC + NC - 1];
          float th = std::fmaf(kappa[g], xn, t);
          bool unsafe = std::isfinite(t) && th >= lstar[col];
          uflag[size_t(col) * nwg + g] = unsafe;
          ucount[col] += unsafe;
        }
      }
      out.expected[6] = raw(uflag);
      out.expected[7] = raw(ucount);
      out.expected[8] = raw(ls);
    };
    return p;
  };
}

// ---------------------------------------------------------------------------------------------------------------------
RUE_KERNEL(head_plan) {
  k.doc = "two-stage head: compaction of the unsafe flags into the fallback work list and indirect dispatch arguments";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"nwg", 1}, {"cols", 1}}, Params{{"nwg", 243}, {"cols", 1}}, Params{{"nwg", 243}, {"cols", 8}}, Params{{"nwg", 100}, {"cols", 3}}, Params{{"nwg", 17}, {"cols", 5}}};
  k.bench_shapes = {Params{{"nwg", 243}, {"cols", 1}}, Params{{"nwg", 243}, {"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t nwg = c.shape.u32("nwg"), ncols = c.shape.u32("cols"), n = nwg * ncols;
    std::vector<uint32_t> f(n);
    uint32_t mode = c.kind == "adversarial" ? c.rng.below(3) : 3;
    for (auto& v : f) v = mode == 0 ? 0u : mode == 1 ? 1u : (c.rng.below(100) < 12 ? 1u : 0u);
    Problem p;
    p.bufs = {mk("uflag", Role::Input, n * 4, raw(f)), mk("pairs", Role::Output, n * 4), mk("pair_of", Role::Output, n * 4), mk("cnt", Role::Output, 16), mk("args", Role::Output, 16)};
    p.checks = {Check{1, Elem::U32, 0, 0}, Check{2, Elem::U32, 0, 0}, Check{3, Elem::U32, 0, 0}, Check{4, Elem::U32, 0, 0}};
    p.note = strf("%u workgroups x %u columns", nwg, ncols);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PlanPC{a[0], a[1], a[2], a[3], a[4], nwg, ncols}, 1)}; };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> pairs(n, 0xCDCDCDCDu), pair_of(n, kNoId), cnt(4, 0xCDCDCDCDu), args(4, 0xCDCDCDCDu);
      uint32_t m = 0;
      for (uint32_t i = 0; i < n; ++i)
        if (f[i]) { pair_of[i] = m; pairs[m++] = ((i / nwg) << 16) | (i % nwg); }
      cnt[0] = m;
      args[0] = m; args[1] = 1; args[2] = 1;
      out.expected[1] = raw(pairs); out.expected[2] = raw(pair_of); out.expected[3] = raw(cnt); out.expected[4] = raw(args);
    };
    return p;
  };
}

// ---------------------------------------------------------------------------------------------------------------------
namespace {
// shared by head_final and head_final_stat
struct FinalCase {
  uint32_t nwg = 1, ncols = 1, kmerge = 20;
  std::vector<uint32_t> lst_id, full_id, pair_of, ucount, rnd_unused;
  std::vector<float> lst_val, full_val;
  std::vector<uint32_t> params;           // 16 words per column
  std::vector<uint16_t> counts;
  std::vector<SampleParams> sp;
  bool fallback = true, use_counts = true, gumbel = false;
  std::vector<uint32_t> samp;             // gumbel: 8 words per column (flags 2, a, pos, seed lo / hi, top_k, top_p, inv_t)
  std::vector<uint64_t> gseed;
  std::vector<uint32_t> gpos;
  std::vector<float> lse;                 // gumbel: 2 floats per (column, workgroup), the (M, S) pairs of head_exact LSE = 1
  std::vector<uint8_t> whole;             // gumbel: per column, the whole-vocabulary top-p rule (record bit 2)
  std::string note;
};

std::vector<Ent> merge_ref(const FinalCase& f, uint32_t col) {
  std::vector<Ent> all;
  for (uint32_t g = 0; g < f.nwg; ++g) {
    uint32_t p = f.fallback ? f.pair_of[size_t(col) * f.nwg + g] : kNoId;
    for (uint32_t t = 0; t < 20; ++t) {
      uint32_t id;
      float v;
      if (p != kNoId) { id = f.full_id[size_t(p) * 20 + t]; v = f.full_val[size_t(p) * 20 + t]; }
      else { id = f.lst_id[(size_t(col) * f.nwg + g) * 20 + t]; v = f.lst_val[(size_t(col) * f.nwg + g) * 20 + t]; }
      v = clean(v);
      if (v == neg_inf()) id = kNoId;
      all.push_back(Ent{v, id});
    }
  }
  return top_list(all, f.kmerge, 20);
}

Problem build_final(FinalCase f, bool stat) {
  Problem p;
  const uint32_t nwg = f.nwg, ncols = f.ncols, npairs = f.fallback ? uint32_t(f.full_id.size() / 20) : 0;
  p.bufs = {mk("lst_id", Role::Input, f.lst_id.size() * 4, raw(f.lst_id)), mk("lst_val", Role::Input, f.lst_val.size() * 4, raw(f.lst_val)),
            mk("full_id", Role::Input, std::max<size_t>(16, f.full_id.size() * 4), raw(f.full_id)),
            mk("full_val", Role::Input, std::max<size_t>(16, f.full_val.size() * 4), raw(f.full_val)),
            mk("pair_of", Role::Input, std::max<size_t>(16, f.pair_of.size() * 4), raw(f.pair_of)),
            mk("ucount", Role::Input, ncols * 4, raw(f.ucount)), mk("counts", Role::Input, f.counts.size() * 2, raw(f.counts)),
            mk("params", Role::Input, f.params.size() * 4, raw(f.params)), mk("result", Role::Output, size_t(ncols) * 192),
            mk("samp", Role::Input, std::max<size_t>(16, f.samp.size() * 4), raw(f.samp)),
            mk("lse", Role::Input, std::max<size_t>(16, f.lse.size() * 4), raw(f.lse))};
  p.checks = {Check{8, Elem::U32, 0, 0}};
  p.note = f.note;
  const bool fb = f.fallback, uc = f.use_counts, gum = f.gumbel;
  const uint32_t kmerge = f.kmerge;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(FinalPC{a[0], a[1], fb ? a[2] : 0, fb ? a[3] : 0, fb ? a[4] : 0, a[5], uc ? a[6] : 0, a[7], a[8], gum ? a[9] : 0, gum ? a[10] : 0, nwg, kmerge, 32, 0}, ncols)};
  };
  (void)npairs;
  auto f_ = std::make_shared<FinalCase>(std::move(f));
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<uint32_t> res(size_t(ncols) * 48);
    for (uint32_t col = 0; col < ncols; ++col) {
      auto m = merge_ref(*f_, col);
      SampleResult r;
      if (f_->gumbel) {
        const SampleParams& sp = f_->sp[col];
        const bool wh = f_->whole[col] != 0;
        float Z = 0.0f;
        if (wh) Z = lse_total_ref(&f_->lse[size_t(col) * f_->nwg * 2], f_->nwg, m.empty() ? 0.0f : m[0].v, !m.empty() && m[0].id != kNoId);
        r = gumbel_final_ref(m, sp.top_k, sp.top_p, sp.inv_temp, f_->gseed[col], f_->gpos[col], f_->ucount[col], wh, Z);
      } else {
        r = sample_ref(m, f_->sp[col], f_->use_counts ? f_->counts.data() : nullptr, f_->ucount[col]);
      }
      r.pack(&res[size_t(col) * 48]);
    }
    out.expected[8] = raw(res);
  };
  if (stat) {
    // validate: chi-square of the drawn tokens against the exact distribution of the rule's kept set
    auto f2 = f_;
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const SampleParams& sp = f2->sp[0];
      std::vector<Ent> m = merge_ref(*f2, 0);
      const uint32_t n = uint32_t(m.size());
      uint32_t k = std::min(sp.top_k, n);
      std::vector<double> w(k);
      double tot = 0;
      for (uint32_t j = 0; j < k; ++j) { w[j] = std::exp((double(m[j].v) - double(m[0].v)) * double(sp.inv_temp)); }
      // kept set by top-p in double (the reference uses float; the sets agree unless a cumulative lands within 1e-6 of the threshold)
      uint32_t nk = k;
      double cum = 0, all = 0;
      for (uint32_t j = 0; j < k; ++j) all += w[j];
      for (uint32_t j = 0; j < k; ++j) { cum += w[j]; if (cum >= double(sp.top_p) * all) { nk = j + 1; break; } }
      for (uint32_t j = 0; j < nk; ++j) tot += w[j];
      std::vector<double> cnt(nk, 0.0);
      const uint32_t* r = reinterpret_cast<const uint32_t*>(got[8].data());
      uint32_t bad = 0;
      for (uint32_t c = 0; c < f2->ncols; ++c) {
        uint32_t tok = r[size_t(c) * 48];
        bool found = false;
        for (uint32_t j = 0; j < nk; ++j) if (m[j].id == tok) { cnt[j] += 1; found = true; }
        if (!found) bad++;
      }
      if (bad) return strf("%u draws outside the kept set", bad);
      double chi = 0;
      uint32_t df = 0;
      double lump_e = 0, lump_o = 0;
      for (uint32_t j = 0; j < nk; ++j) {
        double e = f2->ncols * w[j] / tot;
        if (e < 5.0) { lump_e += e; lump_o += cnt[j]; continue; }
        chi += (cnt[j] - e) * (cnt[j] - e) / e;
        df++;
      }
      if (lump_e >= 5.0) { chi += (lump_o - lump_e) * (lump_o - lump_e) / lump_e; df++; }
      df = df > 0 ? df - 1 : 0;
      // critical value at p = 1e-4 (Wilson-Hilferty)
      double z = 3.719, a = 2.0 / (9.0 * std::max(1u, df));
      double crit = std::max(1u, df) * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
      if (chi > crit) return strf("chi-square %.2f exceeds %.2f (df %u, %u draws)", chi, crit, df, f2->ncols);
      return "";
    };
  }
  return p;
}
}  // namespace

RUE_KERNEL(head_final) {
  k.doc = "head_final: merge of the exact lists (with the fallback replacement) + sampler (greedy, temperature, top-k, top-p, penalties; gum=1: the keyed Gumbel rule)";
  k.info_axis("gum", {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"nwg", 1}, {"cols", 1}, {"kmerge", 20}, {"fb", 0}}, Params{{"nwg", 3}, {"cols", 5}, {"kmerge", 20}, {"fb", 1}},
                     Params{{"nwg", 243}, {"cols", 4}, {"kmerge", 20}, {"fb", 1}}, Params{{"nwg", 243}, {"cols", 3}, {"kmerge", 1}, {"fb", 0}},
                     Params{{"nwg", 50}, {"cols", 40}, {"kmerge", 20}, {"fb", 1}}};
  k.bench_shapes = {Params{{"nwg", 243}, {"cols", 1}, {"kmerge", 20}, {"fb", 1}}, Params{{"nwg", 243}, {"cols", 1}, {"kmerge", 1}, {"fb", 0}},
                    Params{{"nwg", 243}, {"cols", 8}, {"kmerge", 20}, {"fb", 1}}};
  k.generate = [](const GenCtx& c) {
    FinalCase f;
    Rng& rng = c.rng;
    const bool adv = c.kind == "adversarial";
    f.nwg = c.shape.u32("nwg"); f.ncols = c.shape.u32("cols"); f.kmerge = c.shape.u32("kmerge"); f.fallback = c.shape.get("fb") != 0;
    f.lst_id.assign(size_t(f.ncols) * f.nwg * 20, kNoId);
    f.lst_val.assign(f.lst_id.size(), neg_inf());
    auto fill_list = [&](uint32_t* ids, float* vals, uint32_t g) {
      std::vector<Ent> e;
      if (adv) {
        uint32_t n = 20 - rng.below(21);
        for (uint32_t i = 0; i < n; ++i) e.push_back(Ent{std::round(float(rng.normal() * 3.0) * 2.0f) / 2.0f, (g * kWgRows + i * 41 + rng.below(40)) % kVocab});
      } else {
        for (uint32_t i = 0; i < kWgRows; ++i) e.push_back(Ent{float(rng.normal() * 3.0), (g * kWgRows + i) % kVocab});
      }
      auto l = top_list(e, 20, 20);
      for (uint32_t t = 0; t < 20; ++t) { ids[t] = l[t].id; vals[t] = l[t].v; }
      if (adv && rng.below(4) == 0) vals[rng.below(20)] = std::nanf("");   // NaN policy: counts as -inf, the entry does not exist
    };
    for (uint32_t col = 0; col < f.ncols; ++col)
      for (uint32_t g = 0; g < f.nwg; ++g) fill_list(&f.lst_id[(size_t(col) * f.nwg + g) * 20], &f.lst_val[(size_t(col) * f.nwg + g) * 20], g);
    f.pair_of.assign(size_t(f.ncols) * f.nwg, kNoId);
    uint32_t np = 0;
    if (f.fallback)
      for (uint32_t i = 0; i < f.pair_of.size(); ++i) if (rng.below(7) == 0) f.pair_of[i] = np++;
    f.full_id.assign(size_t(np) * 20, kNoId);
    f.full_val.assign(size_t(np) * 20, neg_inf());
    for (uint32_t i = 0; i < f.pair_of.size(); ++i)
      if (f.pair_of[i] != kNoId) fill_list(&f.full_id[size_t(f.pair_of[i]) * 20], &f.full_val[size_t(f.pair_of[i]) * 20], (i % f.nwg));
    f.ucount.assign(f.ncols, 0);
    for (auto& u : f.ucount) u = f.fallback ? rng.below(3) : 0;
    f.counts.assign(kVocab, 0);
    for (uint32_t i = 0; i < kVocab / 50; ++i) f.counts[rng.below(kVocab)] = uint16_t(1 + rng.below(adv ? 60000 : 4));
    for (uint32_t i = 0; i < f.lst_id.size(); i += 3) if (f.lst_id[i] != kNoId) f.counts[f.lst_id[i]] = uint16_t(1 + rng.below(5));
    f.params.assign(size_t(f.ncols) * 16, 0);
    for (uint32_t col = 0; col < f.ncols; ++col) {
      SampleParams sp;
      static const float temps[] = {0.0f, 0.7f, 1.0f, 1.5f, 0.25f};
      static const float tps[] = {1.0f, 0.9f, 0.5f, 0.1f, 0.999f};
      static const float reps[] = {1.0f, 1.1f, 1.3f, 2.0f, 0.0f};
      float t = temps[rng.below(5)], rp = reps[rng.below(5)];
      sp.flags = rng.below(4) == 0 ? 0u : 1u;
      sp.top_k = 1 + rng.below(22);
      sp.inv_temp = t == 0.0f ? 0.0f : 1.0f / t;
      sp.top_p = tps[rng.below(5)];
      sp.rep = rp;
      sp.inv_rep = rp == 0.0f ? 0.0f : 1.0f / rp;
      sp.freq = rng.below(2) ? 0.0f : float(rng.uniform(0, 0.6));
      sp.pres = rng.below(2) ? 0.0f : float(rng.uniform(0, 1.0));
      sp.rnd = rng.u32();
      if (adv && col % 5 == 0) sp.rnd = col % 10 == 0 ? 0u : 0xFFFFFFFFu;
      f.sp.push_back(sp);
      sp.pack(&f.params[size_t(col) * 16]);
    }
    f.gumbel = c.variant.get("gum", 0) != 0;
    if (f.gumbel) {
      f.use_counts = false;
      f.samp.assign(size_t(f.ncols) * 8, 0);
      f.whole.assign(f.ncols, 0);
      f.lse.assign(size_t(f.ncols) * f.nwg * 2, 0.0f);
      for (uint32_t col = 0; col < f.ncols; ++col) {
        const SampleParams& sp = f.sp[col];
        const bool wh = rng.below(3) == 0;
        f.whole[col] = wh;
        for (uint32_t g = 0; g < f.nwg; ++g) {
          f.lse[(size_t(col) * f.nwg + g) * 2] = rng.below(9) == 0 ? neg_inf() : float(rng.uniform(-8.0, 6.0));
          f.lse[(size_t(col) * f.nwg + g) * 2 + 1] = float(rng.uniform(0.5, 30.0));
        }
        uint64_t seed = rng.u64();
        uint32_t pos = rng.below(100000);
        f.gseed.push_back(seed); f.gpos.push_back(pos);
        uint32_t w[8] = {wh ? 6u : 2u, 0, pos, uint32_t(seed), uint32_t(seed >> 32), (wh || rng.below(5) == 0) ? 0u : sp.top_k, 0, 0};
        std::memcpy(&w[6], &sp.top_p, 4);
        float it = sp.inv_temp == 0.0f ? 1.0f : sp.inv_temp;
        f.sp[col].inv_temp = it;
        std::memcpy(&w[7], &it, 4);
        f.sp[col].top_k = w[5];
        if (wh) { f.sp[col].top_p = f.sp[col].top_p; }
        std::memcpy(&f.samp[size_t(col) * 8], w, 32);
      }
    }
    f.note = strf("%u workgroups x %u columns, kmerge=%u, fallback lists %u%s", f.nwg, f.ncols, f.kmerge, np, f.gumbel ? ", gumbel rule" : "");
    return build_final(std::move(f), false);
  };
}

// 100,000 draws from ONE distribution: every column has the same list and a different random word
RUE_KERNEL(head_final_stat) {
  k.doc = "sampler statistics: 100,000 draws (bit-exact against the reference and chi-square against the exact distribution)";
  k.shader = "head_final";
  k.kinds = {"random"};
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"draws", 100000}, {"case", 0}}, Params{{"draws", 100000}, {"case", 1}}, Params{{"draws", 100000}, {"case", 2}}};
  k.bench_shapes = {Params{{"draws", 100000}, {"case", 0}}};
  k.generate = [](const GenCtx& c) {
    FinalCase f;
    f.nwg = 1; f.ncols = c.shape.u32("draws"); f.kmerge = 20; f.fallback = false; f.use_counts = false;
    const uint32_t cs = c.shape.u32("case");
    // list: logits 4, 3.5, 3.25, 3, 2, 2, 1.5, 1, ..., descending with a tied pair
    float lv[20] = {4.0f, 3.5f, 3.25f, 3.0f, 2.0f, 2.0f, 1.5f, 1.0f, 0.75f, 0.5f, 0.25f, 0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f, -9.0f};
    f.lst_id.assign(20, 0); f.lst_val.assign(20, 0);
    for (int i = 0; i < 20; ++i) { f.lst_id[i] = 100 + 7 * i; f.lst_val[i] = lv[i]; }
    f.ucount.assign(f.ncols, 0);
    f.counts.assign(16, 0);
    SampleParams sp;
    sp.flags = 1;
    sp.top_k = cs == 0 ? 20 : cs == 1 ? 12 : 20;
    float temp = cs == 0 ? 1.0f : cs == 1 ? 0.8f : 1.7f;
    sp.inv_temp = 1.0f / temp;
    sp.top_p = cs == 2 ? 0.95f : cs == 1 ? 0.9f : 1.0f;
    uint32_t base[16];
    f.params.assign(size_t(f.ncols) * 16, 0);
    Rng r2(777 + cs);
    for (uint32_t col = 0; col < f.ncols; ++col) {
      sp.rnd = r2.u32();
      f.sp.push_back(sp);
      sp.pack(base);
      std::memcpy(&f.params[size_t(col) * 16], base, 64);
    }
    // replicate the single list for every column: the kernel reads list (col * nwg + wg), so the arrays hold ncols lists
    std::vector<uint32_t> ids1 = f.lst_id;
    std::vector<float> vals1 = f.lst_val;
    f.lst_id.clear(); f.lst_val.clear();
    for (uint32_t col = 0; col < f.ncols; ++col) { f.lst_id.insert(f.lst_id.end(), ids1.begin(), ids1.end()); f.lst_val.insert(f.lst_val.end(), vals1.begin(), vals1.end()); }
    f.note = strf("%u draws, case %u: top_k %u, T %.2f, top_p %.2f", f.ncols, cs, sp.top_k, temp, sp.top_p);
    return build_final(std::move(f), true);
  };
}
