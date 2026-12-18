// The DFlash2 drafter: inject (taps -> K/V of committed rows) and forecast (the 8-row block, the selector walk).
// Source of the computation: llama.cpp b344b48 (MIT) src/models/dflash.cpp (build_inject, build_layers, build_logits),
// src/models/dflash2.cpp (build_dflash2_conv, build_dflash2_selector), common/speculative.cpp (draft_dflash2). See README-dflash2.md.
#pragma GCC optimize("fp-contract=off")
#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/common.hpp"
#include "draft/dflash2.hpp"
#include "draft/dflash2_ops.hpp"
#include "quant/quant.hpp"
#include "ref/ggml_math.hpp"
#include "ref/ops.hpp"
#include "ref/threads.hpp"

namespace rue::draft {

namespace gm = rue::ref::gm;

struct Dflash2::Impl {
  Dflash2Options opt;
  mutable rue::ref::ThreadPool pool;
  explicit Impl(const Dflash2Options& o) : opt(o), pool(o.threads) {}
};

Dflash2::Dflash2(const Dflash2Weights& w, const Dflash2Options& o) : w_(w), p_(new Impl(o)) {}
Dflash2::~Dflash2() = default;

Dflash2State Dflash2::new_state() const {
  Dflash2State st;
  const auto& c = w_.cfg;
  st.ring = c.window;
  st.k.assign(c.n_layer, std::vector<float>(static_cast<size_t>(st.ring) * c.n_kv * c.head_dim, 0.0f));
  st.v = st.k;
  st.n_pos = 0;
  return st;
}

namespace {
inline void round_f16_inplace(float* x, size_t n) {
  for (size_t i = 0; i < n; ++i) x[i] = gm::round_f16(x[i]);
}
void embed_row(const Dflash2Weights& w, int tok, float* dst) {
  if (tok < 0 || tok >= w.cfg.n_vocab) fail("dflash2: token id %d outside the vocabulary", tok);
  quant::dequantize(w.embd.type, w.embd.data + static_cast<size_t>(tok) * w.embd.row_bytes, dst, static_cast<size_t>(w.cfg.n_embd));
}
}  // namespace

void Dflash2::inject(Dflash2State& st, const float* taps, int n, int64_t pos0, ForecastDebug* dbg) {
  const auto& c = w_.cfg;
  if (pos0 != st.n_pos) fail("dflash2: inject at position %lld but %lld rows are committed", static_cast<long long>(pos0), static_cast<long long>(st.n_pos));
  if (n <= 0) return;
  const int D = c.n_embd, hd = c.head_dim, kvw = c.n_kv * hd;
  auto mm = [&](const Mat& W, const float* x, int rows, float* y) { ops::matmul(W, x, rows, y, &p_->pool, p_->opt.bf16_act); };
  std::vector<float> u(static_cast<size_t>(n) * D), g(static_cast<size_t>(n) * D), kk(static_cast<size_t>(n) * kvw), vv(static_cast<size_t>(n) * kvw);
  mm(w_.fc, taps, n, u.data());
  ops::rms_rows(u.data(), g.data(), n, D, c.eps, w_.enc_norm.data());
  if (p_->opt.noise_g != 0.0f) {
    uint64_t x = 88172645463325252ull + static_cast<uint64_t>(pos0);
    for (auto& e : g) {
      x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      e *= 1.0f + p_->opt.noise_g * (static_cast<float>(static_cast<double>(x >> 11) / 9007199254740992.0) * 2.0f - 1.0f);
    }
  }
  if (dbg) dbg->nodes0["inp_g_embeddings"] = g;
  for (int l = 0; l < c.n_layer; ++l) {
    const Dflash2Layer& L = w_.layers[l];
    mm(L.wk, g.data(), n, kk.data());
    mm(L.wv, g.data(), n, vv.data());
    // K: RMS norm per head (gamma k_norm), RoPE at the row's position; V: raw
    ops::rms_rows(kk.data(), kk.data(), n * c.n_kv, hd, c.eps, L.k_norm.data());
    for (int r = 0; r < n; ++r) ops::rope_heads(kk.data() + static_cast<size_t>(r) * kvw, c.n_kv, hd, pos0 + r, c.rope_base);
    if (dbg) {
      dbg->nodes0[strf("Kcur_injected-%d", l)] = kk;
      dbg->nodes0[strf("Vcur_injected-%d", l)] = vv;
    }
    for (int r = 0; r < n; ++r) {
      float* kr = kk.data() + static_cast<size_t>(r) * kvw;
      float* vr = vv.data() + static_cast<size_t>(r) * kvw;
      if (p_->opt.kv_f16) { round_f16_inplace(kr, kvw); round_f16_inplace(vr, kvw); }
      const size_t slot = static_cast<size_t>((pos0 + r) % st.ring);
      std::memcpy(st.k[l].data() + slot * kvw, kr, kvw * 4);
      std::memcpy(st.v[l].data() + slot * kvw, vr, kvw * 4);
    }
  }
  st.n_pos = pos0 + n;
}

Forecast Dflash2::forecast(const Dflash2State& st, int anchor, int64_t pos, ForecastDebug* dbg) const {
  if (pos != st.n_pos) fail("dflash2: forecast at position %lld but %lld rows are committed", static_cast<long long>(pos), static_cast<long long>(st.n_pos));
  ForecastOpts o;
  o.block_pos = pos;
  return forecast_multi(st, anchor, o, {}, nullptr, dbg).front();
}

HeadSet HeadSet::gather(const Mat& head, std::vector<int32_t> ids) {
  HeadSet h;
  h.ids = std::move(ids);
  h.mat = head;
  h.mat.n = static_cast<int64_t>(h.ids.size());
  h.store.resize(h.ids.size() * head.row_bytes);
  for (size_t i = 0; i < h.ids.size(); ++i) std::memcpy(h.store.data() + i * head.row_bytes, head.data + static_cast<size_t>(h.ids[i]) * head.row_bytes, head.row_bytes);
  h.mat.data = h.store.data();
  return h;
}

std::vector<Forecast> Dflash2::forecast_multi(const Dflash2State& st, int anchor, const ForecastOpts& o, const std::vector<const uint8_t*>& masks, Rewalk* rewalk,
                                              ForecastDebug* dbg) const {
  const auto& c = w_.cfg;
  const int64_t pos = o.block_pos >= 0 ? o.block_pos : st.n_pos;   // position of the anchor row
  const int64_t ctx_end = st.n_pos;                                // committed cells 0 .. ctx_end - 1
  const int R = o.rows > 0 ? o.rows : c.block_size, D = c.n_embd, hd = c.head_dim, nh = c.n_head, nkv = c.n_kv, kvw = nkv * hd, qw = nh * hd;
  if (R < 2 || R > kMaxBlock) fail("dflash2: %d block rows (2 .. %d)", R, kMaxBlock);
  const int proj = 2 * c.conv_kernel * (D / c.conv_group);
  auto& pool = p_->pool;
  auto mm = [&](const Mat& W, const float* x, int rows, float* y) { ops::matmul(W, x, rows, y, &pool, p_->opt.bf16_act); };
  const size_t RD = static_cast<size_t>(R) * D;
  if (o.blk_kv) o.blk_kv->assign(static_cast<size_t>(2) * c.n_layer * R * kvw, 0.0f);

  std::vector<float> h(RD), nn(RD), nc(RD), dyn(static_cast<size_t>(R) * proj), q(static_cast<size_t>(R) * qw), k(static_cast<size_t>(R) * kvw),
      v(static_cast<size_t>(R) * kvw), ao(static_cast<size_t>(R) * qw), a(RD), a2(RD), h1(RD), m(RD), m2(RD), dyn2(static_cast<size_t>(R) * proj),
      up(static_cast<size_t>(R) * c.n_ff), gt(static_cast<size_t>(R) * c.n_ff), sw(static_cast<size_t>(R) * c.n_ff), f(RD), f2(RD);
  embed_row(w_, anchor, h.data());
  embed_row(w_, c.mask_token, h.data() + D);
  for (int r = 2; r < R; ++r) std::memcpy(h.data() + static_cast<size_t>(r) * D, h.data() + D, D * 4);
  if (dbg) dbg->layer_out.assign(static_cast<size_t>(c.n_layer) * RD, 0.0f);
  auto keep0 = [&](int l, const char* name, const std::vector<float>& v) { if (dbg && l == 0) dbg->nodes0[name] = v; };
  if (dbg) dbg->nodes0["inp_noise_embd"] = h;

  const float kq_scale = 1.0f / std::sqrt(static_cast<float>(hd));
  for (int l = 0; l < c.n_layer; ++l) {
    const Dflash2Layer& L = w_.layers[l];
    ops::rms_rows(h.data(), nn.data(), R, D, c.eps, L.attn_norm.data());
    mm(L.attn_conv_proj, nn.data(), R, dyn.data());
    ops::dyn_conv(nn.data(), dyn.data(), L.attn_conv_base.data(), 0, R, D, c.conv_kernel, c.conv_group, nc.data());
    keep0(l, "noise_norm-0", nn);
    keep0(l, "attn_conv_in-0", nc);
    mm(L.wq, nc.data(), R, q.data());
    mm(L.wk, nc.data(), R, k.data());
    mm(L.wv, nc.data(), R, v.data());
    ops::rms_rows(q.data(), q.data(), R * nh, hd, c.eps, L.q_norm.data());
    ops::rms_rows(k.data(), k.data(), R * nkv, hd, c.eps, L.k_norm.data());
    for (int r = 0; r < R; ++r) {
      ops::rope_heads(q.data() + static_cast<size_t>(r) * qw, nh, hd, pos + r, c.rope_base);
      ops::rope_heads(k.data() + static_cast<size_t>(r) * kvw, nkv, hd, pos + r, c.rope_base);
    }
    keep0(l, "Qcur-0", q);
    keep0(l, "Kcur-0", k);
    keep0(l, "Vcur-0", v);
    if (p_->opt.kv_f16) { round_f16_inplace(k.data(), k.size()); round_f16_inplace(v.data(), v.size()); }   // the cache stores F16
    if (o.blk_kv) {
      std::memcpy(o.blk_kv->data() + (static_cast<size_t>(l) * R) * kvw, k.data(), static_cast<size_t>(R) * kvw * 4);
      std::memcpy(o.blk_kv->data() + (static_cast<size_t>(c.n_layer + l) * R) * kvw, v.data(), static_cast<size_t>(R) * kvw * 4);
    }
    // attention: row r attends the committed ring cells inside the window and the block rows 0..r (causal)
    const size_t units = static_cast<size_t>(R) * nh;
    pool.parallel_for(units, 1, [&](size_t b, size_t e) {
      std::vector<const float*> kp, vp;
      for (size_t u = b; u < e; ++u) {
        const int r = static_cast<int>(u / nh), hq = static_cast<int>(u % nh), kvh = hq / (nh / nkv);
        const int64_t qpos = pos + r;
        const int64_t lo = std::max<int64_t>(0, qpos - c.window + 1);
        kp.clear(); vp.clear();
        for (int64_t p = lo; p < ctx_end; ++p) {
          const size_t slot = static_cast<size_t>(p % st.ring);
          kp.push_back(st.k[l].data() + slot * kvw + static_cast<size_t>(kvh) * hd);
          vp.push_back(st.v[l].data() + slot * kvw + static_cast<size_t>(kvh) * hd);
        }
        const int last = c.causal ? r : R - 1;
        for (int j = 0; j <= last; ++j) {
          if (pos + j < lo) continue;
          kp.push_back(k.data() + static_cast<size_t>(j) * kvw + static_cast<size_t>(kvh) * hd);
          vp.push_back(v.data() + static_cast<size_t>(j) * kvw + static_cast<size_t>(kvh) * hd);
        }
        ops::attn_head(q.data() + static_cast<size_t>(r) * qw + static_cast<size_t>(hq) * hd, kp.data(), vp.data(), static_cast<int>(kp.size()), hd,
                       kq_scale, ao.data() + static_cast<size_t>(r) * qw + static_cast<size_t>(hq) * hd);
      }
    });
    mm(L.wo, ao.data(), R, a.data());
    keep0(l, "kqv_out-0", a);
    ops::dyn_conv(a.data(), dyn.data(), L.attn_conv_base.data(), 1, R, D, c.conv_kernel, c.conv_group, a2.data());
    keep0(l, "attn_conv_out-0", a2);
    for (size_t i = 0; i < RD; ++i) h1[i] = a2[i] + h[i];
    keep0(l, "ffn_inp-0", h1);
    ops::rms_rows(h1.data(), m.data(), R, D, c.eps, L.ffn_norm.data());
    keep0(l, "ffn_norm-0", m);
    mm(L.ffn_conv_proj, m.data(), R, dyn2.data());
    ops::dyn_conv(m.data(), dyn2.data(), L.ffn_conv_base.data(), 0, R, D, c.conv_kernel, c.conv_group, m2.data());
    keep0(l, "ffn_conv_in-0", m2);
    mm(L.up, m2.data(), R, up.data());
    mm(L.gate, m2.data(), R, gt.data());
    for (int r = 0; r < R; ++r)
      gm::swiglu_vec(gt.data() + static_cast<size_t>(r) * c.n_ff, up.data() + static_cast<size_t>(r) * c.n_ff, sw.data() + static_cast<size_t>(r) * c.n_ff,
                     static_cast<size_t>(c.n_ff));
    keep0(l, "ffn_up-0", up);
    keep0(l, "ffn_gate-0", gt);
    keep0(l, "ffn_swiglu-0", sw);
    mm(L.down, sw.data(), R, f.data());
    keep0(l, "ffn_out-0", f);
    ops::dyn_conv(f.data(), dyn2.data(), L.ffn_conv_base.data(), 1, R, D, c.conv_kernel, c.conv_group, f2.data());
    keep0(l, "ffn_conv_out-0", f2);
    for (size_t i = 0; i < RD; ++i) h[i] = f2[i] + h1[i];
    if (dbg) std::memcpy(dbg->layer_out.data() + static_cast<size_t>(l) * RD, h.data(), RD * 4);
  }
  std::vector<float> hn(RD);
  ops::rms_rows(h.data(), hn.data(), R, D, c.eps, w_.out_norm.data());
  if (dbg) dbg->hn = hn;

  // logits of rows 1..R-1 with the target's output head; the selector gate; top-k candidates
  const int NR = R - 1, K = c.top_k, V = c.n_vocab, rank = c.rank;
  std::vector<float> gate(static_cast<size_t>(NR) * rank);
  mm(w_.sel_hidden, hn.data() + D, NR, gate.data());

  // candidate lists, one set per variant
  struct Cands { int32_t id[kMaxBlock][kMaxTopK]; float lg[kMaxBlock][kMaxTopK]; };
  std::vector<Cands> cands;
  auto topk_pairs = [&](std::vector<std::pair<float, int32_t>>& pr, Cands& cs, int r) {
    auto better = [](const std::pair<float, int32_t>& x, const std::pair<float, int32_t>& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); };
    const int kk = std::min<int>(K, static_cast<int>(pr.size()));
    std::partial_sort(pr.begin(), pr.begin() + kk, pr.end(), better);
    for (int b = 0; b < kk; ++b) { cs.id[r][b] = pr[b].second; cs.lg[r][b] = pr[b].first; }
    for (int b = kk; b < K; ++b) { cs.id[r][b] = pr[0].second; cs.lg[r][b] = -INFINITY; }   // (never reached with a real shortlist)
  };
  if (!o.head) {
    std::vector<float> logits(static_cast<size_t>(NR) * V);
    mm(w_.head, hn.data() + D, NR, logits.data());
    if (masks.empty()) {
      cands.resize(1);
      int32_t idx[kMaxTopK];
      for (int r = 1; r < R; ++r) {
        const float* lg = logits.data() + static_cast<size_t>(r - 1) * V;
        rue::ref::ops::topk_desc(lg, V, K, idx);
        for (int b = 0; b < K; ++b) { cands[0].id[r][b] = idx[b]; cands[0].lg[r][b] = lg[idx[b]]; }
      }
    } else {
      cands.resize(masks.size());
      for (size_t mi = 0; mi < masks.size(); ++mi) {
        std::vector<int32_t> ids;
        for (int i = 0; i < V; ++i) if (masks[mi][i]) ids.push_back(i);
        std::vector<std::pair<float, int32_t>> pr(ids.size());
        for (int r = 1; r < R; ++r) {
          const float* lg = logits.data() + static_cast<size_t>(r - 1) * V;
          for (size_t j = 0; j < ids.size(); ++j) pr[j] = {lg[ids[j]], ids[j]};
          topk_pairs(pr, cands[mi], r);
        }
      }
    }
  } else {
    const HeadSet& hs = *o.head;
    const size_t ns = hs.ids.size();
    std::vector<float> ls(static_cast<size_t>(NR) * ns);
    mm(hs.mat, hn.data() + D, NR, ls.data());
    std::vector<float> le;
    const size_t ne = o.extra_ids.size();
    if (ne) {
      std::vector<uint8_t> eb(ne * w_.head.row_bytes);
      for (size_t i = 0; i < ne; ++i) std::memcpy(eb.data() + i * w_.head.row_bytes, w_.head.data + static_cast<size_t>(o.extra_ids[i]) * w_.head.row_bytes, w_.head.row_bytes);
      Mat em = w_.head;
      em.n = static_cast<int64_t>(ne);
      em.data = eb.data();
      le.resize(static_cast<size_t>(NR) * ne);
      mm(em, hn.data() + D, NR, le.data());
    }
    cands.resize(1);
    std::vector<std::pair<float, int32_t>> pr(ns + ne);
    for (int r = 1; r < R; ++r) {
      for (size_t j = 0; j < ns; ++j) pr[j] = {ls[static_cast<size_t>(r - 1) * ns + j], hs.ids[j]};
      for (size_t j = 0; j < ne; ++j) pr[ns + j] = {le[static_cast<size_t>(r - 1) * ne + j], o.extra_ids[j]};
      topk_pairs(pr, cands[0], r);
    }
  }

  // pair scores: score[r][a][b] = dot(succ[cand[r][b]], pred[pred_id_a] .* gate_r) + logit[r][b]
  std::vector<Forecast> outs(cands.size());
  std::vector<float> succ(static_cast<size_t>(K) * rank), pred(static_cast<size_t>(K) * rank), cond(rank), predx(rank);
  for (size_t vi = 0; vi < cands.size(); ++vi) {
    Forecast& out = outs[vi];
    const Cands& cs = cands[vi];
    for (int r = 1; r < R; ++r) for (int b = 0; b < K; ++b) { out.cand[r][b] = cs.id[r][b]; out.logit[r][b] = cs.lg[r][b]; }
    std::vector<float> rw_first;   // [a][b] first re-walked row of the rewalk
    if (vi == 0 && rewalk && o.truth) rw_first.assign(static_cast<size_t>(R) * K, 0.0f);
    for (int r = 1; r < R; ++r) {
      for (int b = 0; b < K; ++b)
        quant::dequantize(w_.sel_succ.type, w_.sel_succ.data + static_cast<size_t>(out.cand[r][b]) * w_.sel_succ.row_bytes, succ.data() + static_cast<size_t>(b) * rank,
                          static_cast<size_t>(rank));
      const int n_pred = r == 1 ? 1 : K;
      for (int a = 0; a < n_pred; ++a) {
        const int pid = r == 1 ? anchor : out.cand[r - 1][a];
        quant::dequantize(w_.sel_pred.type, w_.sel_pred.data + static_cast<size_t>(pid) * w_.sel_pred.row_bytes, pred.data() + static_cast<size_t>(a) * rank,
                          static_cast<size_t>(rank));
      }
      const float* gr = gate.data() + static_cast<size_t>(r - 1) * rank;
      for (int a = 0; a < K; ++a) {
        const int pa = r == 1 ? 0 : a;
        for (int i = 0; i < rank; ++i) cond[i] = pred[static_cast<size_t>(pa) * rank + i] * gr[i];
        for (int b = 0; b < K; ++b) {
          if (r == 1 && a > 0) { out.score[r][a][b] = out.score[r][0][b]; continue; }
          out.score[r][a][b] = gm::dot_f32(succ.data() + static_cast<size_t>(b) * rank, cond.data(), static_cast<size_t>(rank)) + out.logit[r][b];
        }
      }
      if (!rw_first.empty() && r >= 2) {   // a = r - 2 accepted proposals; the next token is truth[a + 1] = truth[r - 1] (the anchor of the next round)
        quant::dequantize(w_.sel_pred.type, w_.sel_pred.data + static_cast<size_t>(o.truth[r - 2]) * w_.sel_pred.row_bytes, predx.data(), static_cast<size_t>(rank));
        for (int i = 0; i < rank; ++i) cond[i] = predx[i] * gr[i];
        for (int b = 0; b < K; ++b) rw_first[static_cast<size_t>(r - 2) * K + b] = gm::dot_f32(succ.data() + static_cast<size_t>(b) * rank, cond.data(), static_cast<size_t>(rank)) + out.logit[r][b];
      }
    }
    ops::selector_walk(&out.cand[0][0], &out.score[0][0][0], R, K, out.choice, out.token, out.conf);
    if (!rw_first.empty()) {
      for (int a = 0; a + 2 < R; ++a) {
        int pr = 0;
        for (int r = a + 2; r < R; ++r) {
          const float* s = r == a + 2 ? rw_first.data() + static_cast<size_t>(a) * K : &out.score[r][pr][0];
          int best = 0;
          for (int b = 1; b < K; ++b) if (s[b] > s[best]) best = b;
          float sum = 0.0f;
          for (int b = 0; b < K; ++b) sum += std::exp(s[b] - s[best]);
          rewalk->token[a][r] = out.cand[r][best];
          rewalk->conf[a][r] = 1.0f / sum;
          pr = best;
        }
      }
    }
  }
  return outs;
}

}  // namespace rue::draft
