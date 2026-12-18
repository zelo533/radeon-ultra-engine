// rue-dflash2-study: the acceptance studies of DFlash2 on a capture (CPU, the reference drafter). For every selected anchor P it runs ONE drafter forecast and
// writes, as plain binary arrays for numpy, everything the replay needs:
//   tok / conf / cand / logit / score / choice      the forecast (rows - 1 proposals; the card's head by default: 32,768-row shortlist + ring of 4,096 recent tokens)
//   rewalk                                          the selector walk redone for every possible end of a round (see Rewalk in dflash2.hpp)
//   copy                                            the copy drafter's match length and first 32 proposed tokens at this anchor (suffix automaton over prompt + text so far)
//   var_tok / var_conf                              (--masks) the proposals under other head shortlists / recent rings, from the SAME transformer pass
//   blk2                                            (--second) a second block run on the first block's own output ("gap": committed cells only; "kv": plus the first block's own K/V cells)
//   noisy                                           (--noisy T,K,P,PRES,SEED) proposals drawn with the keyed noise of the target's rule on the drafter's own pair scores (4 variants)
// Taps: tap A of the capture, or (--taps SPEC --xtap FILE) any mix of blocks' hc_attn.x ("L21") and the trunk residual after block 39 ("Rm" = mean of the 4 streams, "R0".."R3").
//   rue-dflash2-study --capture F.d2cap --drafter G.gguf --out DIR [--threads T] [--stride S] [--rows R] [--head card|full] [--window W] [--masks] [--second]
//                     [--noisy T,K,P,PRES,SEED] [--taps SPEC --xtap FILE] [--max-anchors N]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <vector>
#include <sys/stat.h>

#include "common/common.hpp"
#include "draft/dflash2.hpp"
#include "draft/dflash2_trace.hpp"
#include "draft/suffix.hpp"
#include "kernels/head_ksample.hpp"

using namespace rue;
using namespace rue::draft;

namespace {

struct Variant {
  std::string name;
  uint32_t n_static;   // static shortlist rows (specials + ids from 0)
  uint32_t ring;       // recent-token ring capacity (0 = none; UINT32_MAX = unbounded)
};

// the card's static list: the 320 special ids at the end of the vocabulary, then ids in id order up to n rows
std::vector<uint8_t> static_mask(uint32_t n, uint32_t V) {
  std::vector<uint8_t> m(V, 0);
  uint32_t cnt = 0;
  for (uint32_t id = V - 320; id < V && cnt < n; ++id) { m[id] = 1; ++cnt; }
  for (uint32_t id = 0; id < V && cnt < n; ++id) if (!m[id]) { m[id] = 1; ++cnt; }
  return m;
}

// the recent-token ring: a token that is not on the static list and not in the ring gets the next slot; the oldest leaves when full (DrafterGpu::note_token)
struct RingMask {
  std::vector<uint8_t> stat, mask, in_ring;
  uint32_t cap;
  std::deque<int32_t> fifo;
  RingMask(uint32_t n_static, uint32_t cap_, uint32_t V) : stat(static_mask(n_static, V)), mask(stat), in_ring(V, 0), cap(cap_) {}
  void note(int32_t id) {
    if (cap == 0 || stat[id] || in_ring[id]) return;
    if (cap != UINT32_MAX && fifo.size() == cap) {
      const int32_t old = fifo.front();
      fifo.pop_front();
      in_ring[old] = 0;
      mask[old] = 0;
    }
    fifo.push_back(id);
    in_ring[id] = 1;
    mask[id] = 1;
  }
};

struct Out {
  std::string dir;
  std::map<std::string, FILE*> f;
  void open(const std::string& name) {
    const std::string p = dir + "/" + name + ".bin";
    FILE* fp = std::fopen(p.c_str(), "wb");
    if (!fp) fail("cannot write %s", p.c_str());
    f[name] = fp;
  }
  template <class T> void put(const std::string& name, const T* v, size_t n) {
    if (!f.count(name)) open(name);
    std::fwrite(v, sizeof(T), n, f[name]);
  }
  void close() { for (auto& kv : f) std::fclose(kv.second); }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string cap_path, drafter, out_dir, head_mode = "card", noisy, taps_spec, xtap_path;
    int threads = 16, stride = 1, rows = 8, window = 0, max_anchors = 1 << 30;
    bool do_masks = false, do_second = false;
    std::string anchors_file;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--capture") cap_path = need();
      else if (a == "--drafter") drafter = need();
      else if (a == "--out") out_dir = need();
      else if (a == "--threads") threads = std::atoi(need().c_str());
      else if (a == "--stride") stride = std::atoi(need().c_str());
      else if (a == "--rows") rows = std::atoi(need().c_str());
      else if (a == "--head") head_mode = need();
      else if (a == "--window") window = std::atoi(need().c_str());
      else if (a == "--masks") do_masks = true;
      else if (a == "--second") do_second = true;
      else if (a == "--noisy") noisy = need();
      else if (a == "--taps") taps_spec = need();
      else if (a == "--xtap") xtap_path = need();
      else if (a == "--max-anchors") max_anchors = std::atoi(need().c_str());
      else if (a == "--anchors") anchors_file = need();   // only these anchor positions (one per line)
      else fail("unknown option %s", a.c_str());
    }
    if (cap_path.empty() || drafter.empty() || out_dir.empty()) fail("usage: rue-dflash2-study --capture F --drafter G --out DIR [options, see the header of the source]");
    const Capture cap = read_capture(cap_path);
    if (!cap.has_a) fail("the capture has no tap A");
    const std::string model = env_str("RUE_MODEL");
    if (model.empty()) fail("RUE_MODEL not set");
    auto w = Dflash2Weights::load(drafter, model);
    if (window > 0) w->cfg.window = window;
    const int V = w->cfg.n_vocab, K = kMaxTopK, NP = rows - 1;
    Dflash2Options opt;
    opt.threads = threads;
    Dflash2 d(*w, opt);
    Dflash2State st = d.new_state();
    const int T = kTapLayers * kTapDim;
    const int64_t n_tok = static_cast<int64_t>(cap.tokens.size());
    const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1;
    const int64_t p_last = n_tok - 1 - NP;   // the last anchor whose truth tokens exist
    if (p_last < p0) fail("capture too short");

    // ---- the tap rows (A of the capture, or a mix from the xtap file) ----
    std::vector<float> custom;
    const float* taps = cap.tap_a.data();
    if (!taps_spec.empty()) {
      if (xtap_path.empty()) fail("--taps needs --xtap");
      FILE* xf = std::fopen(xtap_path.c_str(), "rb");
      if (!xf) fail("cannot read %s", xtap_path.c_str());
      char mg[8];
      uint32_t h[5];
      if (std::fread(mg, 1, 8, xf) != 8 || std::fread(h, 4, 5, xf) != 5 || std::memcmp(mg, "D2XTAP01", 8) != 0) fail("not a d2xtap file");
      const size_t nr = h[0], nl = h[1], l0 = h[2];
      if (nr < cap.n_rows) fail("xtap has %zu rows, capture %u", nr, cap.n_rows);
      std::vector<float> xl(nr * nl * kTapDim), xr(nr * 4 * kTapDim);
      if (std::fread(xl.data(), 4, xl.size(), xf) != xl.size() || std::fread(xr.data(), 4, xr.size(), xf) != xr.size()) fail("truncated xtap");
      std::fclose(xf);
      std::vector<std::string> sp;
      { size_t b = 0; for (;;) { size_t e = taps_spec.find(',', b); sp.push_back(taps_spec.substr(b, e == std::string::npos ? e : e - b)); if (e == std::string::npos) break; b = e + 1; } }
      if (sp.size() != kTapLayers) fail("--taps needs five entries");
      custom.assign(static_cast<size_t>(cap.n_rows) * T, 0.0f);
      for (size_t r = 0; r < cap.n_rows; ++r)
        for (int k = 0; k < kTapLayers; ++k) {
          float* dst = custom.data() + r * T + static_cast<size_t>(k) * kTapDim;
          const std::string& s = sp[k];
          if (s[0] == 'L') {
            const int l = std::atoi(s.c_str() + 1);
            if (l < static_cast<int>(l0) || l >= static_cast<int>(l0 + nl)) fail("layer %d not in the xtap file (%zu..%zu)", l, l0, l0 + nl - 1);
            std::memcpy(dst, xl.data() + (r * nl + (l - l0)) * kTapDim, kTapDim * 4);
          } else if (s == "Rm") {
            const float* x = xr.data() + r * 4 * kTapDim;
            for (int j = 0; j < kTapDim; ++j) { float t = x[j]; t = t + x[kTapDim + j]; t = t + x[2 * kTapDim + j]; t = t + x[3 * kTapDim + j]; dst[j] = t * 0.25f; }
          } else if (s[0] == 'R') {
            std::memcpy(dst, xr.data() + (r * 4 + (s[1] - '0')) * kTapDim, kTapDim * 4);
          } else if (s == "Z") {
          } else if (s == "A") {   // the capture's own tap in this slot (A)
            std::memcpy(dst, cap.tap_a.data() + r * T + static_cast<size_t>(k) * kTapDim, kTapDim * 4);
          } else fail("bad tap spec %s", s.c_str());
        }
      taps = custom.data();
    }

    // ---- the card's head: static list + ring ----
    const Variant card{"card", 32768, 4096};
    RingMask card_ring(card.n_static, card.ring, V);
    HeadSet card_head;
    if (head_mode == "card") {
      std::vector<int32_t> ids;
      for (int i = 0; i < V; ++i) if (card_ring.stat[i]) ids.push_back(i);
      card_head = HeadSet::gather(w->head, ids);
    } else if (head_mode != "full") fail("--head card|full");
    std::vector<Variant> vars;
    std::vector<RingMask> rings;
    if (do_masks) {
      vars = {{"card", 32768, 4096}, {"s32k_r0", 32768, 0}, {"s32k_r1k", 32768, 1024}, {"s32k_r16k", 32768, 16384}, {"s32k_rinf", 32768, UINT32_MAX},
              {"s8k_r4k", 8192, 4096}, {"s16k_r4k", 16384, 4096}, {"s16k_r0", 16384, 0}, {"s65k_r4k", 65536, 4096}, {"s65k_r0", 65536, 0},
              {"s98k_r4k", 98304, 4096}, {"full", static_cast<uint32_t>(V), 0}};
      for (const auto& v : vars) rings.emplace_back(v.n_static, v.ring, V);
    }
    // noisy variants
    ksample::Params sp_params;
    uint64_t seed = 0;
    const bool do_noisy = !noisy.empty();
    if (do_noisy) {
      double Tm = 1, topp = 1, pres = 0;
      long topk = 0;
      unsigned long long sd = 0;
      if (std::sscanf(noisy.c_str(), "%lf,%ld,%lf,%lf,%llu", &Tm, &topk, &topp, &pres, &sd) != 5) fail("--noisy needs T,TOPK,TOPP,PRESENCE,SEED");
      sp_params.inv_t = 1.0f / static_cast<float>(Tm);
      sp_params.top_k = static_cast<uint32_t>(topk);
      sp_params.top_p = static_cast<float>(topp);
      sp_params.pres = static_cast<float>(pres);
      seed = sd;
    }

    std::vector<uint8_t> want;   // by position
    if (!anchors_file.empty()) {
      want.assign(static_cast<size_t>(n_tok) + 1, 0);
      FILE* af = std::fopen(anchors_file.c_str(), "r");
      if (!af) fail("cannot read %s", anchors_file.c_str());
      long long v;
      while (std::fscanf(af, "%lld", &v) == 1) if (v >= 0 && v < n_tok) want[static_cast<size_t>(v)] = 1;
      std::fclose(af);
    }
    mkdir(out_dir.c_str(), 0755);
    Out out;
    out.dir = out_dir;
    SuffixAutomaton sa(static_cast<size_t>(n_tok) + 16);
    std::vector<uint32_t> counts(V, 0);   // tokens generated in this call (positions >= n_prompt), up to the anchor
    int64_t noted = 0;                    // tokens noted into rings / automaton / counts: 0 .. noted - 1
    std::vector<int32_t> copy_out;
    const double t0 = now_s();
    for (int64_t r = 0; r < p0; r += 64) d.inject(st, taps + static_cast<size_t>(r) * T, static_cast<int>(std::min<int64_t>(64, p0 - r)), r);
    long n_done = 0;
    for (int64_t P = p0; P <= p_last; ++P) {
      while (noted <= P) {
        const int32_t t = cap.tokens[noted];
        card_ring.note(t);
        for (auto& rg : rings) rg.note(t);
        sa.extend(t);
        if (noted >= static_cast<int64_t>(cap.n_prompt)) ++counts[t];
        ++noted;
      }
      if (((P - p0) % stride) == 0 && n_done < max_anchors && (want.empty() || want[static_cast<size_t>(P)])) {
        const int anchor = cap.tokens[P];
        ForecastOpts o;
        o.rows = rows;
        o.truth = cap.tokens.data() + P + 1;
        std::vector<float> blk;
        if (do_second) o.blk_kv = &blk;
        Rewalk rw;
        std::vector<Forecast> fcs;
        std::vector<int32_t> extra(card_ring.fifo.begin(), card_ring.fifo.end());
        std::sort(extra.begin(), extra.end());
        if (do_masks) {
          std::vector<const uint8_t*> mk;
          for (const auto& rg : rings) mk.push_back(rg.mask.data());
          fcs = d.forecast_multi(st, anchor, o, mk, &rw);   // variant 0 = the card's head
          // the rewalk belongs to variant 0 (filled only for the first)
        } else if (head_mode == "card") {
          o.head = &card_head;
          o.extra_ids = extra;
          fcs = d.forecast_multi(st, anchor, o, {}, &rw);
        } else {
          fcs = d.forecast_multi(st, anchor, o, {}, &rw);
        }
        const Forecast& f = fcs[0];
        int32_t pi[2] = {static_cast<int32_t>(P), anchor};
        out.put("pos_anchor", pi, 2);
        std::vector<int32_t> tk(NP), ch(NP), cd(static_cast<size_t>(NP) * K);
        std::vector<float> cf(NP), lg(static_cast<size_t>(NP) * K), sc(static_cast<size_t>(NP) * K * K);
        for (int j = 1; j <= NP; ++j) {
          tk[j - 1] = f.token[j]; ch[j - 1] = f.choice[j]; cf[j - 1] = f.conf[j];
          for (int b = 0; b < K; ++b) { cd[(j - 1) * K + b] = f.cand[j][b]; lg[(j - 1) * K + b] = f.logit[j][b]; }
          for (int a2 = 0; a2 < K; ++a2) for (int b = 0; b < K; ++b) sc[(static_cast<size_t>(j - 1) * K + a2) * K + b] = f.score[j][a2][b];
        }
        out.put("tok", tk.data(), tk.size());
        out.put("choice", ch.data(), ch.size());
        out.put("conf", cf.data(), cf.size());
        out.put("cand", cd.data(), cd.size());
        out.put("logit", lg.data(), lg.size());
        if (rows <= 16) out.put("score", sc.data(), sc.size());
        // rewalk[a][r] for a = 0 .. NP-2 (accepted a proposals), rows r = a + 2 .. NP: token and conf, 0 elsewhere
        std::vector<int32_t> rt(static_cast<size_t>(NP) * NP, 0);
        std::vector<float> rc(static_cast<size_t>(NP) * NP, 0.0f);
        for (int a2 = 0; a2 + 2 <= NP; ++a2) for (int r = a2 + 2; r <= NP; ++r) { rt[static_cast<size_t>(a2) * NP + (r - 1)] = rw.token[a2][r]; rc[static_cast<size_t>(a2) * NP + (r - 1)] = rw.conf[a2][r]; }
        out.put("rewalk_tok", rt.data(), rt.size());
        out.put("rewalk_conf", rc.data(), rc.size());
        // copy drafter
        {
          const auto& mt = sa.match();
          std::vector<int32_t> cp(34, 0);
          cp[0] = mt.len;
          sa.propose(1, 32, copy_out, true);
          cp[1] = static_cast<int32_t>(copy_out.size());
          for (size_t i = 0; i < copy_out.size() && i < 32; ++i) cp[2 + i] = copy_out[i];
          out.put("copy", cp.data(), cp.size());
        }
        if (do_masks) {
          std::vector<int32_t> vt(vars.size() * NP);
          std::vector<float> vc(vars.size() * NP);
          for (size_t vi = 0; vi < vars.size(); ++vi)
            for (int j = 1; j <= NP; ++j) { vt[vi * NP + j - 1] = fcs[vi].token[j]; vc[vi * NP + j - 1] = fcs[vi].conf[j]; }
          out.put("var_tok", vt.data(), vt.size());
          out.put("var_conf", vc.data(), vc.size());
        }
        if (do_second) {
          // second block anchored at the last proposal of the first, positions P + NP ..: "gap" (committed cells only) and "kv" (plus the first block's own K/V cells)
          std::vector<int32_t> b2t(2 * NP, 0);
          std::vector<float> b2c(2 * NP, 0.0f);
          ForecastOpts o2;
          o2.rows = rows;
          o2.block_pos = P + NP;
          if (head_mode == "card") { o2.head = &card_head; o2.extra_ids = extra; }
          const int anchor2 = f.token[NP];
          {
            auto g = d.forecast_multi(st, anchor2, o2);
            for (int j = 1; j <= NP; ++j) { b2t[j - 1] = g[0].token[j]; b2c[j - 1] = g[0].conf[j]; }
          }
          {
            Dflash2State st2 = st;
            const int kvw = w->cfg.n_kv * w->cfg.head_dim, L = w->cfg.n_layer;
            for (int l = 0; l < L; ++l)
              for (int j = 0; j < NP; ++j) {   // block rows 0 .. NP - 1 sit at positions P .. P + NP - 1
                const size_t slot = static_cast<size_t>((P + j) % st2.ring);
                std::memcpy(st2.k[l].data() + slot * kvw, blk.data() + (static_cast<size_t>(l) * rows + j) * kvw, kvw * 4);
                std::memcpy(st2.v[l].data() + slot * kvw, blk.data() + (static_cast<size_t>(L + l) * rows + j) * kvw, kvw * 4);
              }
            st2.n_pos = P + NP;
            auto g = d.forecast_multi(st2, anchor2, o2);
            for (int j = 1; j <= NP; ++j) { b2t[NP + j - 1] = g[0].token[j]; b2c[NP + j - 1] = g[0].conf[j]; }
          }
          out.put("blk2_tok", b2t.data(), b2t.size());
          out.put("blk2_conf", b2c.data(), b2c.size());
        }
        if (do_noisy) {
          // four proposals per row: 0 = the rule on the pair scores (penalties, top-p, noise), 1 = noise only (temperature) on the pair scores, 2 = penalties only (greedy), 3 = the rule on the raw head logit (no selector)
          const int NV = 4;
          std::vector<int32_t> nz(static_cast<size_t>(NV) * NP, 0);
          std::vector<float> nconf(static_cast<size_t>(NP), 0.0f);
          for (int vv = 0; vv < NV; ++vv) {
            std::vector<int32_t> run_counts_tok;   // drafted tokens so far in this walk
            int pred = 0;
            for (int j = 1; j <= NP; ++j) {
              std::vector<ksample::Entry> ent(K);
              for (int b = 0; b < K; ++b) {
                float v = vv == 3 ? f.logit[j][b] : f.score[j][pred][b];
                uint32_t cnt = counts[f.cand[j][b]];
                for (int32_t t : run_counts_tok) if (t == f.cand[j][b]) ++cnt;
                if (vv == 0 || vv == 2 || vv == 3) v = ksample::penalise(v, cnt, sp_params);
                ent[b] = {ksample::canon(v), static_cast<uint32_t>(f.cand[j][b])};
              }
              // index of every entry in the candidate order (to follow the walk)
              std::vector<int> order(K);
              for (int b = 0; b < K; ++b) order[b] = b;
              std::sort(order.begin(), order.end(), [&](int x, int y) { return ksample::before(ent[x], ent[y]); });
              std::vector<ksample::Entry> sorted(K);
              for (int b = 0; b < K; ++b) sorted[b] = ent[order[b]];
              int pick_idx;
              if (vv == 2) {
                pick_idx = order[0];
              } else {
                ksample::Params pp = sp_params;
                if (vv == 1) { pp.top_p = 1.0f; pp.top_k = 0; pp.pres = 0; }
                const auto pk = ksample::pick_from_list(sorted.data(), K, pp, seed, static_cast<uint32_t>(P + j));
                pick_idx = order[pk.idx];
              }
              nz[static_cast<size_t>(vv) * NP + j - 1] = f.cand[j][pick_idx];
              run_counts_tok.push_back(f.cand[j][pick_idx]);
              pred = pick_idx;
            }
          }
          out.put("noisy_tok", nz.data(), nz.size());
        }
        ++n_done;
        if (n_done % 50 == 0) std::fprintf(stderr, "study[%s]: %ld anchors, %.1f s\n", out_dir.c_str(), n_done, now_s() - t0);
      }
      if (P < static_cast<int64_t>(cap.n_rows)) d.inject(st, taps + static_cast<size_t>(P) * T, 1, P);
      if (n_done >= max_anchors) break;
    }
    out.close();
    FILE* mf = std::fopen((out_dir + "/meta.json").c_str(), "w");
    std::fprintf(mf, "{\"capture\":\"%s\",\"n\":%ld,\"rows\":%d,\"np\":%d,\"k\":%d,\"stride\":%d,\"p0\":%lld,\"n_prompt\":%u,\"n_tok\":%lld,\"head\":\"%s\",\"window\":%d,\"taps\":\"%s\",\"masks\":%d,\"second\":%d,\"noisy\":\"%s\",\"vars\":[",
                 cap_path.c_str(), n_done, rows, NP, K, stride, static_cast<long long>(p0), cap.n_prompt, static_cast<long long>(n_tok), do_masks ? "masks" : head_mode.c_str(),
                 window ? window : w->cfg.window, taps_spec.c_str(), do_masks, do_second, noisy.c_str());
    for (size_t i = 0; i < vars.size(); ++i) std::fprintf(mf, "%s\"%s\"", i ? "," : "", vars[i].name.c_str());
    std::fprintf(mf, "],\"seconds\":%.1f}\n", now_s() - t0);
    std::fclose(mf);
    std::fprintf(stderr, "study[%s]: %ld anchors, %.1f s\n", out_dir.c_str(), n_done, now_s() - t0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-study: %s\n", e.what());
    return 1;
  }
}
