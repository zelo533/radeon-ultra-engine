// head_ktop: the three kernels of the K-list head
//   head_front_k  glsl/head_pre.comp built with KM_BUILD (shader head_pre_k): penalised preselector scores (stored), sorted exact candidate lists, the threshold Lk of the
//                 column, the unsafe workgroups.
//   head_kfb      glsl/head_kfb.comp: the row-level gather of the unsafe workgroups.
//   head_ksel     glsl/head_ksel.comp: merge of the lists + the drafted tokens' exact values, the top-k / nucleus rule and the keyed Gumbel draw.
// References: CPU emulations of the whole kernels in the lane arithmetic of head_common.hpp, with the twin of the rule (head_ksample.hpp); every output compared bit for bit.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/head_common.hpp"
#include "kernels/head_gumbel.hpp"
#include "kernels/head_ksample.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
constexpr uint32_t kRowStride = 0x1A00;       // step buffer row block: the sampling record at 0, the K-list record at 0x1900 - 0x5C
constexpr uint32_t kRecOff = 0x1900 - 0x5C;
constexpr uint32_t kNC = 16, kKL = 32, kCap = 1024;

uint32_t bitsf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
float fbits(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t okey(float v) { uint32_t u = bitsf(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
float unokey(uint32_t o) { uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o; return fbits(u); }
BufferSpec mkb(const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = std::max<size_t>(bytes, 16); b.init = std::move(init);
  if (b.role != Role::Output && b.init.size() > b.bytes) b.bytes = b.init.size();
  return b;
}
template <class T>
std::vector<uint8_t> rawv(const std::vector<T>& v) {
  std::vector<uint8_t> o(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(o.data(), v.data(), o.size());
  return o;
}
float xnorm_ref(const Act32& x) {
  float part[32];
  for (uint32_t lane = 0; lane < 32; ++lane) {
    float t2[2];
    for (uint32_t h = 0; h < 2; ++h) {
      uint32_t b = lane + 32 * h;
      int sq = 0;
      for (uint32_t i = 0; i < 32; ++i) sq += int(x.q[b * 32 + i]) * int(x.q[b * 32 + i]);
      float t = float(sq) * x.d[b];
      t2[h] = t * x.d[b];
    }
    part[lane] = t2[0] + t2[1];
  }
  return std::sqrt(row_sum_butterfly(part));
}

// the record of one column (mirror of include/head_krec.glsl and of the sampling record words 2, 3, 4 / 7)
struct KR {
  uint32_t flags = 1, K = 20, nD = 0;
  float top_p = 1.0f, inv_t = 1.0f, rep = 1.0f, freq = 0.0f, pres = 0.0f;
  uint32_t did[7] = {}, dmul[7] = {};
  uint64_t seed = 0;
  uint32_t pos = 0;
  bool pen() const { return (flags & 2u) != 0; }
  float inv_rep() const { return 1.0f / rep; }
  float lip() const { return pen() && rep != 1.0f ? std::max(rep, 1.0f / rep) * 1.0001f : 1.0f; }
  ksample::Params params() const {
    ksample::Params p;
    p.inv_t = inv_t; p.top_k = K; p.top_p = top_p; p.rep = rep; p.freq = freq; p.pres = pres;
    return p;
  }
};
KR random_record(Rng& rng, uint32_t rows, bool allow_pen, bool window) {
  KR r;
  r.flags = 1u | ((allow_pen && rng.below(2)) ? 2u : 0u);
  r.K = 1 + rng.below(r.pen() ? 25 : 32);
  const float tps[] = {1.0f, 0.95f, 0.8f, 0.5f, 0.999f};
  r.top_p = tps[rng.below(5)];
  const float its[] = {1.0f, 1.0f / 0.7f, 2.0f, 1.0f / 1.5f};
  r.inv_t = its[rng.below(4)];
  if (r.pen()) {
    const float reps[] = {1.0f, 1.2f, 0.8f, 1.5f, 1.05f};
    const float frs[] = {0.0f, 0.2f, -0.1f, 0.5f};
    const float prs[] = {0.0f, 1.5f, -0.3f, 0.6f};
    r.rep = reps[rng.below(5)]; r.freq = frs[rng.below(4)]; r.pres = prs[rng.below(4)];
    if (window) {
      r.nD = rng.below(8);
      for (uint32_t i = 0; i < r.nD; ++i) {
        uint32_t id;
        bool dup;
        do {
          id = rng.below(rows);
          dup = false;
          for (uint32_t j = 0; j < i; ++j) dup |= r.did[j] == id;
        } while (dup);
        r.did[i] = id;
        r.dmul[i] = 1 + rng.below(3);
      }
    }
  }
  r.seed = rng.u64();
  r.pos = rng.below(60000);
  return r;
}
void write_record(std::vector<uint8_t>& buf, uint32_t col, const KR& r) {
  uint32_t* s = reinterpret_cast<uint32_t*>(&buf[size_t(col) * kRowStride]);
  s[0] = 0; s[1] = bitsf(1.0f); s[2] = r.pos; s[3] = uint32_t(r.seed); s[4] = uint32_t(r.seed >> 32); s[5] = r.K; s[6] = bitsf(r.top_p); s[7] = bitsf(r.inv_t);
  uint32_t* k = reinterpret_cast<uint32_t*>(&buf[size_t(col) * kRowStride + kRecOff]);
  std::memset(k, 0, 32 * 4);
  k[0] = r.flags; k[1] = r.K; k[2] = r.K + r.nD; k[3] = bitsf(r.top_p); k[4] = bitsf(r.inv_t); k[5] = bitsf(r.rep); k[6] = bitsf(r.inv_rep()); k[7] = bitsf(r.freq); k[8] = bitsf(r.pres);
  k[9] = bitsf(r.lip()); k[10] = r.nD;
  for (uint32_t i = 0; i < 7; ++i) { k[11 + i] = r.did[i]; k[18 + i] = r.dmul[i]; }
}
std::vector<uint8_t> samp_buffer(const std::vector<KR>& recs) {
  std::vector<uint8_t> b(size_t(recs.size()) * kRowStride + kRowStride, 0);
  for (uint32_t c = 0; c < recs.size(); ++c) write_record(b, c, recs[c]);
  return b;
}

// =====================================================================================================================================================
// head_ksel
// =====================================================================================================================================================
struct SelPC {
  uint64_t pre, low, xq, xd, xs, counts, wl, rl, kthr, cnt, result, samp, rowcnt;
  uint32_t rows, nwg, samp_stride, pad0;
};

Problem build_sel(const GenCtx& c, Split w, std::vector<Act32> x) {
  const uint32_t rows = w.rows;
  const uint32_t nwg = c.shape.u32("nwg"), ncols = c.shape.u32("cols");
  const bool ovf = c.shape.has("ovf") && c.shape.u32("ovf") != 0;
  const bool adv = c.kind == "adversarial";
  Rng& rng = c.rng;
  std::vector<KR> recs(ncols);
  std::vector<uint32_t> counts(std::max<uint32_t>(rows, 1), 0);
  for (uint32_t i = 0; i < rows; ++i)
    if (rng.below(100) < 8) counts[i] = 1 + rng.below(5);
  std::vector<uint32_t> wl(size_t(ncols) * nwg * kNC * 2, 0), rl(size_t(ncols) * nwg * kKL * 2, 0), cnt(std::max<uint32_t>(ncols, 4), 0);
  std::vector<float> kthr(size_t(ncols) * 4, 0.0f);
  for (uint32_t col = 0; col < ncols; ++col) {
    recs[col] = random_record(rng, rows, true, true);
    KR& r = recs[col];
    // the lists of every workgroup: sorted values on a 1/8 grid (many ties), padding after the valid entries
    std::vector<float> all;
    std::vector<uint32_t> used;
    for (uint32_t g = 0; g < nwg; ++g) {
      std::vector<float> v;
      const uint32_t nv = rng.below(5) == 0 ? rng.below(kNC + 1) : kNC;
      for (uint32_t t = 0; t < nv; ++t) v.push_back(std::round(float(rng.uniform(-8.0, adv ? 4.0 : 12.0)) * 8.0f) / 8.0f);
      std::sort(v.begin(), v.end(), std::greater<float>());
      std::vector<uint32_t> ids;
      for (uint32_t t = 0; t < nv; ++t) {
        uint32_t id;
        bool dup;
        do {
          id = g * 1024 + rng.below(1024);
          dup = false;
          for (uint32_t u : ids) dup |= u == id;
        } while (dup);
        ids.push_back(id);
      }
      // a drafted token also sits in a list (it must be dropped from there)
      if (r.nD > 0 && nv > 0 && rng.below(2) == 0) ids[rng.below(nv)] = r.did[rng.below(r.nD)];
      for (uint32_t t = 0; t < kNC; ++t) {
        uint32_t* e = &wl[((size_t(col) * nwg + g) * kNC + t) * 2];
        if (t < nv) { e[0] = ids[t]; e[1] = bitsf(v[t]); all.push_back(v[t]); }
        else { e[0] = kNoId; e[1] = bitsf(neg_inf()); }
      }
    }
    std::sort(all.begin(), all.end(), std::greater<float>());
    float Lk = neg_inf();
    if (!ovf && !all.empty()) Lk = all[std::min<size_t>(all.size() - 1, r.K + r.nD + rng.below(30))];
    kthr[size_t(col) * 4] = Lk;
    // the lists of the gathered rows
    const uint32_t np = std::min(nwg, rng.below(7));
    cnt[col] = np;
    for (uint32_t p = 0; p < np; ++p) {
      const uint32_t nv = rng.below(4) == 0 ? rng.below(kKL + 1) : kKL;
      std::vector<ksample::Entry> ents;
      for (uint32_t t = 0; t < nv; ++t) {
        uint32_t id;
        bool dup;
        do {
          id = rng.below(std::max(rows, 1u));
          dup = false;
          for (const auto& u : ents) dup |= u.id == id;
        } while (dup);
        ents.push_back({std::round(float(rng.uniform(std::isinf(Lk) ? -8.0 : Lk, std::isinf(Lk) ? 12.0 : Lk + 6.0)) * 8.0f) / 8.0f, id});
      }
      // a candidate gathered again: the same (value, id) as an entry of a candidate list (the kernel must count it once)
      if (nv > 0 && rng.below(3) == 0) {
        const uint32_t g = rng.below(nwg), t = rng.below(kNC);
        const uint32_t* e = &wl[((size_t(col) * nwg + g) * kNC + t) * 2];
        if (e[0] != kNoId && fbits(e[1]) >= Lk) {
          bool dup = false;
          for (const auto& u : ents) dup |= u.id == e[0];
          if (!dup) ents[nv - 1] = {fbits(e[1]), e[0]};
        }
      }
      std::sort(ents.begin(), ents.end(), ksample::before);
      for (uint32_t t = 0; t < kKL; ++t) {
        uint32_t* e = &rl[((size_t(col) * nwg + p) * kKL + t) * 2];
        if (t < nv) { e[0] = ents[t].id; e[1] = bitsf(ents[t].v); }
        else { e[0] = kNoId; e[1] = bitsf(neg_inf()); }
      }
    }
  }
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, ncols, xq, xd, xs);
  p.bufs = {mkb("pre", Role::Weights, w.pre.size(), w.pre), mkb("low", Role::Weights, w.low.size(), w.low), xq, xd, xs, mkb("counts", Role::Input, counts.size() * 4, rawv(counts)),
            mkb("wl", Role::Input, wl.size() * 4, rawv(wl)), mkb("rl", Role::Input, rl.size() * 4, rawv(rl)), mkb("kthr", Role::Input, kthr.size() * 4, rawv(kthr)),
            mkb("cnt", Role::Input, cnt.size() * 4, rawv(cnt)), mkb("result", Role::Output, size_t(ncols) * 192), mkb("samp", Role::Input, 0, samp_buffer(recs)),
            mkb("rowcnt", Role::Input, 64, std::vector<uint8_t>(64, 0))};
  p.parity_calls = 1;
  p.weight_bytes = 0;
  p.note = strf("%u columns, %u workgroups' lists, %u rows of weights%s%s", ncols, nwg, rows, ovf ? ", Lk = -inf (overflow)" : "", adv ? ", adversarial" : "");
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(SelPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], rows, nwg, kRowStride, 0}, ncols)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  auto recs_ = std::make_shared<std::vector<KR>>(recs);
  auto counts_ = std::make_shared<std::vector<uint32_t>>(counts);
  auto wl_ = std::make_shared<std::vector<uint32_t>>(wl);
  auto rl_ = std::make_shared<std::vector<uint32_t>>(rl);
  auto kthr_ = std::make_shared<std::vector<float>>(kthr);
  auto cnt_ = std::make_shared<std::vector<uint32_t>>(cnt);
  auto expect = [=](uint32_t col, bool* overflow) {
    const KR& r = (*recs_)[col];
    const ksample::Params kp = r.params();
    const float Lk = (*kthr_)[size_t(col) * 4];
    auto in_d = [&](uint32_t id) { for (uint32_t i = 0; i < r.nD; ++i) if (r.did[i] == id) return true; return false; };
    std::vector<ksample::Entry> cand;
    for (uint32_t i = 0; i < r.nD; ++i) {
      const float z = row_score(*w_, r.did[i], (*x_)[col % x_->size()], 0);
      const float v = r.pen() ? ksample::penalise(z, (*counts_)[r.did[i]] + r.dmul[i], kp) : z;
      cand.push_back({clean(v), r.did[i]});
    }
    for (uint32_t g = 0; g < nwg; ++g)
      for (uint32_t t = 0; t < kNC; ++t) {
        const uint32_t* e = &(*wl_)[((size_t(col) * nwg + g) * kNC + t) * 2];
        const float v = fbits(e[1]);
        if (e[0] != kNoId && v >= Lk && v != neg_inf() && !in_d(e[0])) cand.push_back({v, e[0]});
      }
    for (uint32_t p = 0; p < (*cnt_)[col]; ++p)
      for (uint32_t t = 0; t < kKL; ++t) {
        const uint32_t* e = &(*rl_)[((size_t(col) * nwg + p) * kKL + t) * 2];
        const float v = fbits(e[1]);
        if (e[0] != kNoId && v != neg_inf() && !in_d(e[0])) cand.push_back({v, e[0]});
      }
    *overflow = cand.size() > kCap;
    const uint32_t ncand = uint32_t(std::min<size_t>(cand.size(), kCap));
    // the kernel keeps the first CAP pushed entries (order of the atomics): only the non-overflow case is predictable
    std::vector<ksample::Entry> uniq;
    std::sort(cand.begin(), cand.end(), ksample::before);
    for (const auto& e : cand)
      if (uniq.empty() || !(uniq.back().v == e.v && uniq.back().id == e.id)) uniq.push_back(e);
    std::vector<uint32_t> res(48, 0);
    const uint32_t nu = uint32_t(uniq.size());
    const bool undecided = *overflow || nu < r.K || r.K > 32;
    res[2] = (undecided ? 4u : 0u) | ((*cnt_)[col] > 0 ? 2u : 0u);
    res[3] = (*cnt_)[col];
    res[6] = ncand;
    res[7] = 0;
    res[4] = 1;
    if (!undecided) {
      const ksample::Pick pk = ksample::pick_from_list(uniq.data(), r.K, kp, r.seed, r.pos);
      res[0] = pk.token; res[1] = bitsf(pk.v); res[4] = pk.n_keep; res[5] = pk.idx;
    }
    for (uint32_t j = 0; j < 20; ++j) {
      const bool ok = j < nu && j < 32;
      res[8 + j] = ok ? uniq[j].id : kNoId;
      res[28 + j] = bitsf(ok ? uniq[j].v : neg_inf());
    }
    return res;
  };
  if (ovf) {
    p.reference = [](const Blobs&, unsigned, Reference&) {};   // nothing to compare element by element (the order of the first 1,024 pushed entries is not defined): the validator decides
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const uint32_t* r = reinterpret_cast<const uint32_t*>(got[10].data());
      for (uint32_t col = 0; col < ncols; ++col) {
        bool o;
        const auto e = expect(col, &o);
        if (!o) continue;
        if (!(r[col * 48 + 2] & 4u)) return strf("column %u: more than %u entries >= Lk but the column is not flagged undecided", col, kCap);
      }
      return "";
    };
  } else {
    p.checks = {Check{10, Elem::U32, 0, 0}};
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> res;
      for (uint32_t col = 0; col < ncols; ++col) {
        bool o;
        const auto e = expect(col, &o);
        res.insert(res.end(), e.begin(), e.end());
      }
      out.expected[10] = rawv(res);
      if (out.expected[10].size() < p.bufs[10].bytes) out.expected[10].resize(p.bufs[10].bytes, 0xCD);
    };
  }
  return p;
}
}  // namespace

RUE_KERNEL(head_ksel) {
  k.doc = "K-list head, last stage: merge of the candidate / gathered lists + the drafted tokens' exact values, top-k / nucleus rule, keyed Gumbel draw (head_ksample.hpp)";
  k.shader = "head_ksel";
  k.spec_axis("nc", 2, {16}, 16);
  k.spec_axis("kl", 15, {32}, 32);
  k.spec_axis("cap", 16, {1024}, 1024);
  k.spec_axis("force", 17, {0}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"rows", 3000}, {"nwg", 3}, {"cols", 1}}, Params{{"rows", 3000}, {"nwg", 9}, {"cols", 3}}, Params{{"rows", 1000}, {"nwg", 1}, {"cols", 2}},
                     Params{{"rows", 3000}, {"nwg", 243}, {"cols", 4}}, Params{{"rows", 3000}, {"nwg", 243}, {"cols", 2}, {"ovf", 1}}, Params{{"rows", 9000}, {"nwg", 100}, {"cols", 8}}};
  k.bench_shapes = {Params{{"rows", 3000}, {"nwg", 243}, {"cols", 1}}, Params{{"rows", 3000}, {"nwg", 243}, {"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    // the adversarial part of this kernel's problems is in the lists (ties, duplicates, drafted tokens inside the lists); the exact rows are real-looking (an adversarial row can reach 1e15)
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), false);
    std::vector<Act32> x;
    for (int i = 0; i < 8; ++i) x.push_back(random_act(c.rng, false));
    return build_sel(c, split_q6k(q6.data(), c.shape.u32("rows")), x);
  };
}

// =====================================================================================================================================================
// head_kfb
// =====================================================================================================================================================
namespace {
struct KfbPC {
  uint64_t pre, low, xq, xd, xs, sq, counts, kappa, pairs, cnt, kthr, tau, rl, samp, rowcnt;
  uint32_t rows, nwg, samp_stride, pad0;
};

Problem build_kfb(const GenCtx& c, Split w, std::vector<Act32> x) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t GPV = c.variant.u32("gp");
  const uint32_t ncols = c.shape.u32("cols");
  const bool adv = c.kind == "adversarial";
  Rng& rng = c.rng;
  std::vector<KR> recs(ncols);
  std::vector<uint32_t> counts(rows, 0);
  for (uint32_t i = 0; i < rows; ++i)
    if (rng.below(100) < 10) counts[i] = 1 + rng.below(4);
  std::vector<float> sq(size_t(ncols) * nwg * 1024, fbits(0xCDCDCDCDu)), tau(size_t(ncols) * nwg, 0.0f), kappa(nwg), kthr(size_t(ncols) * 4, 0.0f);
  std::vector<uint32_t> pairs(size_t(ncols) * nwg, 0xCDCDCDCDu), cnt(std::max<uint32_t>(ncols, 4), 0);
  for (uint32_t g = 0; g < nwg; ++g) kappa[g] = float(rng.uniform(0.0, 0.05)) * (adv && (g & 1) ? 30.0f : 1.0f);
  for (uint32_t col = 0; col < ncols; ++col) {
    recs[col] = random_record(rng, rows, true, false);
    const KR& r = recs[col];
    const ksample::Params kp = r.params();
    const Act32& xc = x[col % x.size()];
    std::vector<float> exact(rows);
    for (uint32_t row = 0; row < rows; ++row) {
      const float z = row_score(w, row, xc, 0);
      exact[row] = clean(r.pen() ? ksample::penalise(z, counts[row], kp) : z);
      float s = row_score(w, row, xc, 2);
      if (r.pen()) s = ksample::penalise_approx(s, counts[row], r.rep, r.inv_rep(), r.freq, r.pres);
      sq[(size_t(col) * nwg) * 1024 + row] = clean(s);
    }
    std::vector<float> ev = exact;
    std::sort(ev.begin(), ev.end(), std::greater<float>());
    kthr[size_t(col) * 4] = ev[std::min<size_t>(ev.size() - 1, 4 + rng.below(40))];
    kthr[size_t(col) * 4 + 1] = xnorm_ref(xc);
    for (uint32_t g = 0; g < nwg; ++g) {
      std::vector<float> s;
      for (uint32_t row = g * 1024; row < std::min(rows, (g + 1) * 1024); ++row) s.push_back(sq[(size_t(col) * nwg) * 1024 + row]);
      std::sort(s.begin(), s.end(), std::greater<float>());
      tau[size_t(col) * nwg + g] = s.empty() ? neg_inf() : s[std::min<size_t>(s.size() - 1, rng.below(24))];
    }
    uint32_t n = 0;
    for (uint32_t g = 0; g < nwg; ++g)
      if (rng.below(3) != 0 || g == nwg - 1) pairs[size_t(col) * nwg + n++] = (col << 16) | g;
    cnt[col] = n;
  }
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, ncols, xq, xd, xs);
  const size_t rl_bytes = size_t(ncols) * nwg * kKL * 8;
  p.bufs = {mkb("pre", Role::Weights, w.pre.size(), w.pre), mkb("low", Role::Weights, w.low.size(), w.low), xq, xd, xs, mkb("sq", Role::Input, sq.size() * 4, rawv(sq)),
            mkb("counts", Role::Input, counts.size() * 4, rawv(counts)), mkb("kappa", Role::Input, kappa.size() * 4, rawv(kappa)), mkb("pairs", Role::Input, pairs.size() * 4, rawv(pairs)),
            mkb("cnt", Role::Input, cnt.size() * 4, rawv(cnt)), mkb("kthr", Role::Input, kthr.size() * 4, rawv(kthr)), mkb("tau", Role::Input, tau.size() * 4, rawv(tau)),
            mkb("rl", Role::Output, rl_bytes), mkb("samp", Role::Input, 0, samp_buffer(recs)), mkb("rowcnt", Role::Input, 64, std::vector<uint8_t>(64, 0))};
  p.checks = {Check{12, Elem::U32, 0, 0}};
  p.weight_bytes = 0;
  p.note = strf("%u rows, %u columns, %s", rows, ncols, adv ? "adversarial" : "random");
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(KfbPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], rows, nwg, kRowStride, 0}, std::min(nwg, GPV), ncols)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  auto recs_ = std::make_shared<std::vector<KR>>(recs);
  auto counts_ = std::make_shared<std::vector<uint32_t>>(counts);
  auto sq_ = std::make_shared<std::vector<float>>(sq);
  auto tau_ = std::make_shared<std::vector<float>>(tau);
  auto kappa_ = std::make_shared<std::vector<float>>(kappa);
  auto kthr_ = std::make_shared<std::vector<float>>(kthr);
  auto pairs_ = std::make_shared<std::vector<uint32_t>>(pairs);
  auto cnt_ = std::make_shared<std::vector<uint32_t>>(cnt);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<uint8_t> rl(rl_bytes, 0xCD);
    for (uint32_t col = 0; col < ncols; ++col) {
      const KR& r = (*recs_)[col];
      const ksample::Params kp = r.params();
      const float Lk = (*kthr_)[size_t(col) * 4], xn = (*kthr_)[size_t(col) * 4 + 1];
      const Act32& xc = (*x_)[col % x_->size()];
      for (uint32_t pr = 0; pr < (*cnt_)[col]; ++pr) {
        const uint32_t g = (*pairs_)[size_t(col) * nwg + pr] & 0xFFFFu;
        volatile float ka = (*kappa_)[g] * r.lip();
        volatile float bnd = ka * xn;
        volatile float th1 = Lk - bnd;
        const float th = th1 - 0.004f;
        const float tau = (*tau_)[size_t(col) * nwg + g];
        std::vector<ksample::Entry> surv;
        for (uint32_t row = g * 1024; row < std::min(rows, (g + 1) * 1024); ++row) {
          const float sv = (*sq_)[(size_t(col) * nwg) * 1024 + row];
          if (!(sv >= th && sv <= tau)) continue;
          const float z = row_score(*w_, row, xc, 0);
          const float v = clean(r.pen() ? ksample::penalise(z, (*counts_)[row], kp) : z);
          if (v >= Lk && v != neg_inf()) surv.push_back({v, row});
        }
        std::sort(surv.begin(), surv.end(), ksample::before);
        for (uint32_t t = 0; t < kKL; ++t) {
          uint32_t e[2] = {kNoId, bitsf(neg_inf())};
          if (t < surv.size()) { e[0] = surv[t].id; e[1] = bitsf(surv[t].v); }
          std::memcpy(&rl[((size_t(col) * nwg + pr) * kKL + t) * 8], e, 8);
        }
      }
    }
    out.expected[12] = rl;
  };
  return p;
}
}  // namespace

RUE_KERNEL(head_kfb) {
  k.doc = "K-list head gather: the rows of the unsafe workgroups whose approximate score can still reach the threshold, exact + penalised, sorted lists";
  k.shader = "head_kfb";
  k.spec_axis("cols", 1, {1}, 1);
  k.spec_axis("rpw", 5, {2, 4, 8}, 4);
  k.spec_axis("gp", 13, {4, 32, 1024}, 32);
  k.spec_axis("kl", 15, {32}, 32);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"rows", 1}, {"cols", 1}}, Params{{"rows", 1000}, {"cols", 2}}, Params{{"rows", 1025}, {"cols", 1}}, Params{{"rows", 3000}, {"cols", 3}}, Params{{"rows", 9000}, {"cols", 2}}};
  k.bench_shapes = {Params{{"rows", 30000}, {"cols", 1}}};
  k.generate = [](const GenCtx& c) {
    const bool adv = c.kind == "adversarial";
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), adv);
    std::vector<Act32> x;
    for (int i = 0; i < 4; ++i) x.push_back(random_act(c.rng, adv));
    return build_kfb(c, split_q6k(q6.data(), c.shape.u32("rows")), x);
  };
}

// =====================================================================================================================================================
// head_front_k
// =====================================================================================================================================================
namespace {
struct FrontKPC {
  uint64_t pre, b3, xq, xd, xs, wgtop, tau, low, kappa, uflag, pairs, cnt, ctrl, result, samp;
  uint32_t rows, nwg, samp_stride, pad0;
  uint64_t counts, sq, wl, kthr;
};

Problem build_frontk(const GenCtx& c, Split w, std::vector<Act32> x, const std::string& note) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t ncols = c.variant.u32("cols"), NC = c.variant.u32("nc"), NCW = c.variant.u32("ncw"), il = c.variant.u32("il");
  const uint32_t kap = c.shape.has("kap") ? c.shape.u32("kap") : 2;
  Rng& rng = c.rng;
  std::vector<KR> recs(ncols);
  std::vector<uint32_t> counts(rows, 0);
  for (uint32_t i = 0; i < rows; ++i)
    if (rng.below(100) < 6) counts[i] = 1 + rng.below(4);
  std::vector<float> kappa(nwg);
  for (uint32_t g = 0; g < nwg; ++g) kappa[g] = kap == 0 ? 0.0f : kap == 1 ? 1000.0f : ((g & 1) ? 1000.0f : float(rng.uniform(0.0, 0.1)));
  // the columns of one pass belong to ONE request: the same penalties (the kernel reads the counts for the rows of all columns when column 0 has penalties on); K, seed and position may differ
  recs[0] = random_record(rng, rows, true, false);
  for (uint32_t col = 1; col < ncols; ++col) {
    recs[col] = recs[0];
    recs[col].seed = rng.u64();
    recs[col].pos = rng.below(60000);
  }
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, ncols, xq, xd, xs);
  const size_t nc_ = ncols;
  p.bufs = {mkb("pre", Role::Weights, w.pre.size(), w.pre), mkb("b3", Role::Input, 16), xq, xd, xs, mkb("wgtop", Role::Output, nc_ * nwg * 8), mkb("tau", Role::Output, nc_ * nwg * 4),
            mkb("low", Role::Weights, w.low.size(), w.low), mkb("kappa", Role::Input, nwg * 4, rawv(kappa)), mkb("uflag", Role::Output, nc_ * nwg * 4),
            mkb("pairs", Role::Output, nc_ * nwg * 4), mkb("cnt", Role::Output, nc_ * 4), mkb("ctrl", Role::Input, 16, std::vector<uint8_t>(16, 0)),
            mkb("result", Role::Input, nc_ * 192, std::vector<uint8_t>(nc_ * 192, 0)), mkb("samp", Role::Input, 0, samp_buffer(recs)), mkb("counts", Role::Input, counts.size() * 4, rawv(counts)),
            mkb("sq", Role::Output, nc_ * nwg * 1024 * 4), mkb("wl", Role::Output, nc_ * nwg * NC * 8), mkb("kthr", Role::Output, nc_ * 16)};
  p.checks = {Check{5, Elem::U32, 0, 0}, Check{6, Elem::U32, 0, 0}, Check{9, Elem::U32, 0, 0}, Check{10, Elem::U32, 0, 0}, Check{11, Elem::U32, 0, 0}, Check{16, Elem::U32, 0, 0},
              Check{17, Elem::U32, 0, 0}, Check{18, Elem::F32, 1e-30, 4e-7}};   // kthr = {Lk, ||x'||}: ||x'|| is a square root (the GPU's is within 1 ulp of the CPU's); Lk decides the exact uflag / pairs / cnt
  p.parity_calls = 2;
  p.weight_bytes = uint64_t(rows) * kPreRow;
  p.note = strf("%u rows x %u cols, nc=%u ncw=%u kap=%u, %s", rows, ncols, NC, NCW, kap, note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(FrontKPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], rows, nwg, kRowStride, 0, a[15], a[16], a[17], a[18]}, nwg)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  auto recs_ = std::make_shared<std::vector<KR>>(recs);
  auto counts_ = std::make_shared<std::vector<uint32_t>>(counts);
  auto kappa_ = std::make_shared<std::vector<float>>(kappa);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    std::vector<uint8_t> wgtop(nc_ * nwg * 8, 0xCD), tau(nc_ * nwg * 4, 0xCD), uflag(nc_ * nwg * 4, 0xCD), pairs(nc_ * nwg * 4, 0xCD), cnt_b(std::max<size_t>(nc_ * 4, 16), 0xCD);
    std::vector<uint8_t> sqb(nc_ * nwg * 1024 * 4, 0xCD), wlb(nc_ * nwg * NC * 8, 0xCD), kthrb(std::max<size_t>(nc_ * 16, 16), 0xCD);
    for (uint32_t col = 0; col < ncols; ++col) {
      const KR& r = (*recs_)[col];
      const ksample::Params kp = r.params();
      const Act32& xc = (*x_)[col % x_->size()];
      std::vector<float> top_v(nwg);
      std::vector<uint32_t> top_i(nwg);
      std::vector<float> taus(nwg);
      for (uint32_t g = 0; g < nwg; ++g) {
        std::vector<uint32_t> key(1024, 0);
        for (uint32_t lid = 0; lid < 1024; ++lid) {
          const uint32_t row = g * 1024 + lid;
          if (row >= rows) continue;
          float s = row_score(*w_, row, xc, 2);
          if (r.pen()) s = ksample::penalise_approx(s, (*counts_)[row], r.rep, r.inv_rep(), r.freq, r.pres);
          s = clean(s);
          std::memcpy(&sqb[(size_t(col) * nwg * 1024 + row) * 4], &s, 4);
          key[lid] = (okey(s) & 0xFFFFFC00u) | (1023u - lid);
        }
        std::vector<uint32_t> surv;
        uint32_t B = 0;
        for (uint32_t wv = 0; wv < 8; ++wv) {
          std::vector<uint32_t> kk;
          for (uint32_t m = 0; m < 4; ++m)
            for (uint32_t lane = 0; lane < 32; ++lane) kk.push_back(key[il ? (m * 8 + wv) * 32 + lane : wv * 128 + m * 32 + lane]);
          std::sort(kk.begin(), kk.end(), std::greater<uint32_t>());
          for (uint32_t t = 0; t < NCW; ++t) surv.push_back(kk[t]);
          B = std::max(B, kk[NCW - 1]);
        }
        std::sort(surv.begin(), surv.end(), std::greater<uint32_t>());
        surv.resize(std::max<size_t>(surv.size(), NC), 0);
        B = std::max(B, surv[NC - 1]);
        std::vector<ksample::Entry> ents;
        for (uint32_t t = 0; t < NC; ++t) {
          if (surv[t] == 0) continue;
          const uint32_t row = g * 1024 + (1023u - (surv[t] & 1023u));
          const float z = row_score(*w_, row, xc, 0);
          const float q = clean(r.pen() ? ksample::penalise(z, (*counts_)[row], kp) : z);
          if (q == neg_inf()) continue;
          ents.push_back({q, row});
        }
        std::sort(ents.begin(), ents.end(), ksample::before);
        for (uint32_t t = 0; t < NC; ++t) {
          uint32_t e[2] = {kNoId, bitsf(neg_inf())};
          if (t < ents.size()) { e[0] = ents[t].id; e[1] = bitsf(ents[t].v); }
          std::memcpy(&wlb[((size_t(col) * nwg + g) * NC + t) * 8], e, 8);
        }
        top_v[g] = ents.empty() ? neg_inf() : ents[0].v;
        top_i[g] = ents.empty() ? kNoId : ents[0].id;
        const uint32_t wt[2] = {top_i[g], bitsf(top_v[g])};
        std::memcpy(&wgtop[(size_t(col) * nwg + g) * 8], wt, 8);
        taus[g] = B == 0 ? neg_inf() : unokey((B & 0xFFFFFC00u) | 0x3FFu);
        std::memcpy(&tau[(size_t(col) * nwg + g) * 4], &taus[g], 4);
      }
      // L_A = the Kp-th largest winner value (-inf when fewer); Lk = the Kp-th largest value of ALL the candidates when at most 256 candidates reach L_A (else L_A)
      std::vector<float> wv2;
      for (uint32_t g = 0; g < nwg; ++g) wv2.push_back(top_i[g] != kNoId ? top_v[g] : neg_inf());
      std::sort(wv2.begin(), wv2.end(), std::greater<float>());
      const uint32_t Kp = r.K + r.nD;
      const float LA = (Kp - 1 < wv2.size()) ? wv2[Kp - 1] : neg_inf();
      float Lk = LA;
      if (LA != neg_inf()) {
        std::vector<float> pool;
        for (uint32_t g = 0; g < nwg; ++g)
          for (uint32_t t = 0; t < std::min<uint32_t>(NC, 8u); ++t) {
            uint32_t e[2];
            std::memcpy(e, &wlb[((size_t(col) * nwg + g) * NC + t) * 8], 8);
            const float v = fbits(e[1]);
            if (e[0] != kNoId && v >= LA && v != neg_inf()) pool.push_back(v);
          }
        std::sort(pool.begin(), pool.end(), std::greater<float>());
        if (pool.size() <= 256 && pool.size() >= Kp && Kp >= 1) Lk = pool[Kp - 1];
      }
      const float xn = xnorm_ref(xc);
      uint32_t total = 0;
      for (uint32_t g = 0; g < nwg; ++g) {
        const float ka = (*kappa_)[g] * r.lip();
        const float th0 = std::fmaf(ka, xn, taus[g]);
        const float th = th0 + 0.002f;
        const bool unsafe = !std::isinf(taus[g]) && !std::isnan(taus[g]) && th >= Lk;
        const uint32_t uf = unsafe ? 1u : 0u;
        std::memcpy(&uflag[(size_t(col) * nwg + g) * 4], &uf, 4);
        if (unsafe) { const uint32_t pr = (col << 16) | g; std::memcpy(&pairs[(size_t(col) * nwg + total++) * 4], &pr, 4); }
      }
      std::memcpy(&cnt_b[size_t(col) * 4], &total, 4);
      std::memcpy(&kthrb[size_t(col) * 16], &Lk, 4);
      std::memcpy(&kthrb[size_t(col) * 16 + 4], &xn, 4);
    }
    out.expected[5] = wgtop; out.expected[6] = tau; out.expected[9] = uflag; out.expected[10] = pairs; out.expected[11] = cnt_b;
    out.expected[16] = sqb; out.expected[17] = wlb; out.expected[18] = kthrb;
    for (size_t i : {5, 6, 9, 10, 11, 16, 17, 18}) if (out.expected[i].size() < p.bufs[i].bytes) out.expected[i].resize(p.bufs[i].bytes, 0xCD);   // tiny buffers are padded to 16 bytes
    // the kthr buffer is compared in words 0 and 1 of every column only
    for (uint32_t col = 0; col < ncols; ++col) std::memset(&out.expected[18][size_t(col) * 16 + 8], 0xCD, 8);
  };
  // words 2 and 3 of kthr are never written: poison
  return p;
}
}  // namespace

RUE_KERNEL(head_front_k) {
  k.doc = "K-list head front (head_pre KM_BUILD): penalised preselector scores, sorted exact candidate lists, threshold of the Kp-th best, unsafe workgroups";
  k.shader = "head_pre_k";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8}, 1);
  k.spec_axis("nc", 2, {16, 32}, 16);
  k.spec_axis("pb", 3, {2}, 2);
  k.spec_axis("rpw", 5, {4}, 4);
  k.spec_axis("fuse", 6, {1}, 1);
  k.spec_axis("ncw", 7, {8, 16}, 8);
  k.spec_axis("ld", 11, {1}, 1);
  k.spec_axis("il", 10, {0, 1}, 0);
  k.spec_axis("red", 12, {1}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return 8 * v.get("ncw") >= v.get("nc"); };
  k.parity_shapes = {Params{{"rows", 1}, {"kap", 2}}, Params{{"rows", 33}, {"kap", 1}}, Params{{"rows", 1000}, {"kap", 0}}, Params{{"rows", 1025}, {"kap", 2}},
                     Params{{"rows", 3000}, {"kap", 2}}, Params{{"rows", 3000}, {"kap", 1}}, Params{{"rows", 9000}, {"kap", 2}}};
  k.bench_shapes = {Params{{"rows", 248320}, {"kap", 0}}};
  k.generate = [](const GenCtx& c) {
    // adversarial activations (a few huge values, many zeros: ties, heavy cancellation) over real-looking rows: an adversarial row alone can reach 1e15 and the penalty of such a value is not a logit any more
    const bool adv = c.kind == "adversarial";
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), false);
    std::vector<Act32> x;
    for (int i = 0; i < 8; ++i) x.push_back(random_act(c.rng, adv));
    return build_frontk(c, split_q6k(q6.data(), c.shape.u32("rows")), x, adv ? "adversarial activations" : "random");
  };
}

// =====================================================================================================================================================
// head_pen: rue_pen_exact (include/head_pen.glsl) against ksample::penalise on many values: the division by the repetition penalty is the IEEE one
// =====================================================================================================================================================
namespace {
struct PenPC {
  uint64_t z, cnt, out;
  uint32_t n;
  float rep, inv_rep, freq, pres;
  uint32_t pad0;
};
}  // namespace

static void def_pen(KernelDef& k, const char* shader) {
  k.doc = "penalties of the K-list head (rue_pen_exact: Markstein division by the repetition penalty, count * frequency + presence) against the CPU's IEEE arithmetic, bit for bit";
  k.shader = shader;
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"n", 1000}}, Params{{"n", 100003}}, Params{{"n", 2000003}}, Params{{"n", 8000000}}};
  k.bench_shapes = {Params{{"n", 2000000}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n");
    const bool adv = c.kind == "adversarial";
    Rng& rng = c.rng;
    std::vector<float> z(n);
    std::vector<uint32_t> cnt(n);
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t m = rng.below(8);
      double v;
      if (adv) v = m == 0 ? std::ldexp(1.0 + rng.uniform(), int(rng.below(12)) - 6) : m == 1 ? -std::ldexp(1.0 + rng.uniform(), int(rng.below(12)) - 6) : rng.uniform(-90.0, 90.0);
      else v = rng.uniform(-40.0, 40.0);
      z[i] = float(v);
      if (m == 7) z[i] = std::round(z[i] * 4.0f) / 4.0f;
      cnt[i] = rng.below(3) == 0 ? 0 : 1 + rng.below(adv ? 5000 : 40);
    }
    // a repetition penalty of the usual kind or a random float, so that many reciprocals are tested over the problems
    const float reps[] = {1.0f, 1.05f, 1.1f, 1.2f, 1.3f, 1.5f, 0.9f, 0.8f, 2.0f};
    float rep = rng.below(3) == 0 ? reps[rng.below(9)] : float(rng.uniform(0.4, 2.5));
    if (adv) rep = std::nextafter(1.0f, 2.0f);
    const float freq = float(rng.uniform(-0.3, 0.9)), pres = float(rng.uniform(-0.5, 2.0));
    const float inv_rep = 1.0f / rep;
    Problem p;
    p.bufs = {mkb("z", Role::Input, size_t(n) * 4, rawv(z)), mkb("cnt", Role::Input, size_t(n) * 4, rawv(cnt)), mkb("out", Role::Output, size_t(n) * 4)};
    p.checks = {Check{2, Elem::U32, 0, 0}};
    p.note = strf("%u values, rep %.9g freq %.4f pres %.4f", n, rep, freq, pres);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PenPC{a[0], a[1], a[2], n, rep, inv_rep, freq, pres, 0}, (n + 255) / 256)}; };
    auto z_ = std::make_shared<std::vector<float>>(z);
    auto cnt_ = std::make_shared<std::vector<uint32_t>>(cnt);
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      ksample::Params kp;
      kp.rep = rep; kp.freq = freq; kp.pres = pres;
      std::vector<float> o(n);
      for (uint32_t i = 0; i < n; ++i) o[i] = ksample::penalise((*z_)[i], (*cnt_)[i], kp);
      out.expected[2] = rawv(o);
    };
    return p;
  };
}

RUE_KERNEL(head_pen) { def_pen(k, "head_pen_test"); }
RUE_KERNEL(head_pen_b) { def_pen(k, "head_pen_test_b"); k.doc = "head_pen, residual fma(rep, -q, v)"; }
RUE_KERNEL(head_pen_c) { def_pen(k, "head_pen_test_c"); k.doc = "head_pen, residual -fma(rep, q, -v)"; }
RUE_KERNEL(head_pen_nb) { def_pen(k, "head_pen_test_nb"); k.doc = "head_pen, nearest-of-three division, residual fma(rep, -q, v)"; }
RUE_KERNEL(head_pen_n) { def_pen(k, "head_pen_test_n"); k.doc = "head_pen with the nearest-of-three division (RUE_PEN_DIV_NEAREST)"; }
