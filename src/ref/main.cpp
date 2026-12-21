// rue-ref: the CPU reference as a program.
//
//   rue-ref run      --tokens FILE --out DIR [--taps REGEX] [--positions LIST|all|last|none] [--mode float|ggml|act32]
//                    [--threads N] [--model F] [--ngram F] [--a32-rndbf MASK]
//                    [--state-out DIR --state-at LIST]  write a snapshot of the sequence state BEFORE the step of each listed
//                                         position to DIR/pNNNNNN/ (state_io.hpp): everything a block needs to start there
//                    [--state-in DIR]     resume from such a snapshot (the tokens file is the WHOLE sequence; tokens before the
//                                         snapshot's position are skipped, dumps start at that position)
//                    [--feed ORACLE_DIR]  replace the residual at every block boundary of every position the oracle dump holds by
//                                         the oracle's (isolates the error of each block; other positions run normally)
//   rue-ref compare  ORACLE_DIR OUR_DIR [--thr 1e-5] [--taps REGEX] [--positions LIST] [--all] [--ple-layer N]
//   rue-ref logits   --tokens FILE --out DIR [--mode ...]          top-64 of every position (like oracle_logits --mode single)
//   rue-ref kl       ORACLE_TOP64 OUR_TOP64
//   rue-ref generate --tokens FILE -n N [--mode ...] [--out DIR] [--ref GEN_JSON]   greedy continuation
//   rue-ref draft    --tokens FILE --out DIR [--taps REGEX] [--positions LIST] [--h-file F]   MTP block fed with the trunk's h
//                    (the trunk of this reference, or the h rows of an oracle run when --h-file is given)
//
// The model files come from --model / --ngram or $RUE_MODEL / $RUE_NGRAM.
//
// Mistral 5 Nano (a model file of architecture nemochonk; no n-gram file): run, logits, generate and draft go to the
// nemochonk reference (nc_ref.hpp) with the same options plus
//                    [--attn-threads N]   the oracle's thread count (split-KV chunks of the attention, default 16)
//                    [--n-ctx N]          the oracle's context (default 4096)
//                    [--feed ORACLE_DIR]  replaces the streams after every block (LN.l_out) by the oracle's
//   draft (nemochonk) reports how often the MTP head's guess equals the trunk's next argmax.
//   compare converts an oracle_acts dump of the nemochonk graph to tap names first (nc_dump.hpp; written to OUR_DIR/oracle_taps).
#include <sys/resource.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "common/common.hpp"
#include "ref/dump.hpp"
#include "gguf/gguf.hpp"
#include "gguf/model_kind.hpp"
#include "ref/ggml_math.hpp"
#include "ref/nc_dump.hpp"
#include "ref/nc_ref.hpp"
#include "ref/ops.hpp"
#include "ref/ref.hpp"
#include "ref/state_io.hpp"

using namespace rue;
using namespace rue::ref;
namespace gm = rue::ref::gm;

namespace {

struct Args {
  std::vector<std::string> pos;                // positional
  std::map<std::string, std::string> opt;
  bool has(const std::string& k) const { return opt.count(k) > 0; }
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = opt.find(k);
    return it == opt.end() ? d : it->second;
  }
};

Args parse_args(int argc, char** argv, int from, const std::set<std::string>& flags) {
  Args a;
  for (int i = from; i < argc; ++i) {
    std::string s = argv[i];
    if (s.size() > 1 && s[0] == '-') {
      std::string key = s.size() > 2 && s[1] == '-' ? s.substr(2) : s.substr(1);
      if (flags.count(key)) {
        a.opt[key] = "1";
      } else {
        if (i + 1 >= argc) fail("rue-ref: option %s needs a value", s.c_str());
        a.opt[key] = argv[++i];
      }
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}

std::vector<int> parse_list(const std::string& s, int n_tokens) {
  std::set<int> r;
  if (s == "all") {
    for (int i = 0; i < n_tokens; ++i) r.insert(i);
  } else if (s == "last") {
    if (n_tokens > 0) r.insert(n_tokens - 1);
  } else if (s == "none" || s.empty()) {
  } else {
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty()) continue;
      size_t dash = item.find('-', 1);
      if (dash != std::string::npos) {
        int a = std::atoi(item.substr(0, dash).c_str()), b = std::atoi(item.substr(dash + 1).c_str());
        for (int i = a; i <= b; ++i) r.insert(i);
      } else {
        r.insert(std::atoi(item.c_str()));
      }
    }
  }
  return std::vector<int>(r.begin(), r.end());
}

long rss_anon_kb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  long v = 0;
  while (std::getline(f, line)) {
    if (std::sscanf(line.c_str(), "RssAnon: %ld kB", &v) == 1) return v;
  }
  return 0;
}
long peak_rss_kb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  long v = 0;
  while (std::getline(f, line)) {
    if (std::sscanf(line.c_str(), "VmHWM: %ld kB", &v) == 1) return v;
  }
  return 0;
}

std::unique_ptr<Reference> load_ref(const Args& a) {
  std::string model = a.get("model", env_str("RUE_MODEL"));
  std::string ngram = a.get("ngram", env_str("RUE_NGRAM"));
  if (model.empty() || ngram.empty()) fail("rue-ref: set RUE_MODEL and RUE_NGRAM (or --model / --ngram)");
  Options o;
  o.mode = parse_mode(a.get("mode", "ggml"));
  o.threads = static_cast<int>(a.has("threads") ? std::atol(a.get("threads").c_str()) : env_long("RUE_REF_THREADS", 16));
  if (a.has("expert-cache-gb")) o.expert_cache_gb = std::atof(a.get("expert-cache-gb").c_str());
  if (a.has("a32-rndbf")) o.a32_rndbf = static_cast<unsigned>(std::strtoul(a.get("a32-rndbf").c_str(), nullptr, 0));
  double t0 = now_s();
  auto r = Reference::load(model, ngram, o);
  std::fprintf(stderr, "rue-ref: loaded in %.1f s (mode %s, %d threads)\n", now_s() - t0, mode_name(o.mode), o.threads);
  return r;
}

std::string meta_json(const Args& a, const char* cmd, int n_tokens, double secs, const Reference& r) {
  char b[1024];
  std::snprintf(b, sizeof b,
                "{\n \"tool\": \"rue-ref %s\",\n \"mode\": \"%s\",\n \"n_tokens\": %d,\n \"seconds\": %.3f,\n \"tokens_per_second\": %.4f,\n "
                "\"rss_anon_kb\": %ld,\n \"peak_rss_kb\": %ld,\n \"resident_float_bytes\": %zu,\n \"tokens_file\": \"%s\"\n}",
                cmd, mode_name(r.options().mode), n_tokens, secs, secs > 0 ? n_tokens / secs : 0.0, rss_anon_kb(), peak_rss_kb(),
                r.resident_float_bytes(), a.get("tokens").c_str());
  return b;
}

// feeds the residual of an oracle dump into the step (see Feed in ref.hpp)
struct OracleFeed : Feed {
  OracleReader reader;
  int pos = 0;
  std::vector<float> buf;
  explicit OracleFeed(const std::string& dir) : reader(dir) {}
  bool fill(const std::string& tap, float* dst, size_t n) override {
    if (!reader.get(pos, tap, buf) || buf.size() != n) return false;
    std::memcpy(dst, buf.data(), n * 4);
    return true;
  }
};

// ---- run / logits ---------------------------------------------------------------------------------------------------
int cmd_run(const Args& a, bool logits_only) {
  const auto toks = read_token_file(a.get("tokens"));
  if (toks.empty() || !a.has("out")) fail("usage: rue-ref %s --tokens FILE --out DIR [...]", logits_only ? "logits" : "run");
  auto ref = load_ref(a);
  const int N = static_cast<int>(toks.size());
  const auto dump_pos = logits_only ? std::vector<int>{} : parse_list(a.get("positions", "last"), N);
  const std::set<int> dumpset(dump_pos.begin(), dump_pos.end());
  DumpWriter w(a.get("out"));
  State st = ref->new_state();
  int i0 = 0;
  if (a.has("state-in")) {
    st = load_state(a.get("state-in"));
    i0 = st.n_pos;
    if (i0 > N) fail("rue-ref: the snapshot is at position %d but the token file has only %d tokens", i0, N);
    for (int i = 0; i < i0; ++i)
      if (st.tokens[i] != toks[i]) fail("rue-ref: the snapshot's token %d (%d) differs from the token file's (%d)", i, st.tokens[i], toks[i]);
    std::fprintf(stderr, "rue-ref: resumed from %s at position %d\n", a.get("state-in").c_str(), i0);
  }
  const auto state_at = a.has("state-out") ? parse_list(a.get("state-at", "none"), N) : std::vector<int>{};
  const std::set<int> stateset(state_at.begin(), state_at.end());
  std::vector<float> logits(kVocab);
  const std::string filter = a.get("taps");
  std::unique_ptr<OracleFeed> feed;
  if (a.has("feed")) feed = std::make_unique<OracleFeed>(a.get("feed"));
  const double t_all = now_s();
  for (int i = i0; i < N; ++i) {
    if (stateset.count(i)) {
      char sub[32];
      std::snprintf(sub, sizeof sub, "/p%06d", i);
      save_state(st, a.get("state-out") + sub);
      std::fprintf(stderr, "rue-ref: state before position %d written to %s%s\n", i, a.get("state-out").c_str(), sub);
    }
    const bool dump = dumpset.count(i) > 0;
    Taps taps(filter);
    const double t0 = now_s();
    if (feed) {
      feed->pos = i;
      ref->step(st, toks[i], logits.data(), dump ? &taps : nullptr, nullptr, feed.get());
    } else {
      ref->step(st, toks[i], logits.data(), dump ? &taps : nullptr);
    }
    const double dt = now_s() - t0;
    TopKRow row = top_k_row(logits.data(), kVocab, 64);
    row.pos = i;
    row.token = toks[i];
    w.top64(row);
    if (dump) w.write_logits(i, logits.data(), kVocab);
    w.position(i, toks[i], dump ? &taps : nullptr, row.argmax, dt);
    if (i % 16 == 0 || i == N - 1)
      std::fprintf(stderr, "rue-ref: pos %d/%d  %.2f s/token  (%.2f tok/s overall)  anon RSS %.1f GB\n", i + 1, N, dt,
                   (i + 1 - i0) / (now_s() - t_all), rss_anon_kb() / 1048576.0);
  }
  const double secs = now_s() - t_all;
  w.write_meta(meta_json(a, logits_only ? "logits" : "run", N - i0, secs, *ref));
  std::fprintf(stderr, "rue-ref: %d tokens in %.1f s = %.2f tok/s, peak RSS %.1f GB (anonymous now %.1f GB)\n", N - i0, secs, (N - i0) / secs,
               peak_rss_kb() / 1048576.0, rss_anon_kb() / 1048576.0);
  return 0;
}

// ---- generate --------------------------------------------------------------------------------------------------------
std::vector<int32_t> json_int_array(const std::string& path, const std::string& key) {
  std::ifstream f(path);
  if (!f) fail("rue-ref: cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  size_t k = s.find("\"" + key + "\"");
  if (k == std::string::npos) fail("rue-ref: %s has no \"%s\"", path.c_str(), key.c_str());
  k = s.find('[', k);
  const size_t e = s.find(']', k);
  std::vector<int32_t> out;
  const char* p = s.c_str() + k + 1;
  const char* end = s.c_str() + e;
  while (p < end) {
    while (p < end && !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-')) ++p;
    if (p >= end) break;
    char* q = nullptr;
    out.push_back(static_cast<int32_t>(std::strtol(p, &q, 10)));
    p = q;
  }
  return out;
}

int cmd_generate(const Args& a) {
  auto toks = read_token_file(a.get("tokens"));
  const int n_gen = std::atoi(a.get("n", "64").c_str());
  auto ref = load_ref(a);
  State st = ref->new_state();
  std::vector<float> logits(kVocab);
  const double t0 = now_s();
  for (size_t i = 0; i + 1 < toks.size(); ++i) ref->step(st, toks[i], nullptr);
  const double t_prompt = now_s() - t0;
  std::vector<int32_t> gen;
  std::vector<TopKRow> rows;
  int cur = toks.back();
  const double t1 = now_s();
  for (int i = 0; i < n_gen; ++i) {
    ref->step(st, cur, logits.data());
    TopKRow r = top_k_row(logits.data(), kVocab, 64);
    r.pos = st.n_pos - 1;
    r.token = cur;
    rows.push_back(r);
    cur = r.argmax;
    gen.push_back(cur);
  }
  const double t_gen = now_s() - t1;
  std::printf("generated:");
  for (auto g : gen) std::printf(" %d", g);
  std::printf("\n");
  std::fprintf(stderr, "rue-ref: prompt %zu tokens in %.1f s, %d generated in %.1f s (%.2f tok/s)\n", toks.size(), t_prompt, n_gen, t_gen,
               n_gen / t_gen);
  if (a.has("out")) {
    DumpWriter w(a.get("out"));
    for (auto& r : rows) w.top64(r);
    std::ostringstream js;
    js << "{\n \"mode\": \"" << mode_name(ref->options().mode) << "\",\n \"prompt_ids\": [";
    for (size_t i = 0; i < toks.size(); ++i) js << (i ? "," : "") << toks[i];
    js << "],\n \"generated_ids\": [";
    for (size_t i = 0; i < gen.size(); ++i) js << (i ? "," : "") << gen[i];
    js << "]\n}";
    w.write_meta(js.str());
  }
  if (a.has("ref")) {
    const auto ref_gen = json_int_array(a.get("ref"), "generated_ids");
    size_t m = 0;
    while (m < gen.size() && m < ref_gen.size() && gen[m] == ref_gen[m]) ++m;
    std::printf("match with %s: %zu of %zu tokens identical", a.get("ref").c_str(), m, std::min(gen.size(), ref_gen.size()));
    if (m < gen.size() && m < ref_gen.size()) {
      const TopKRow& r = rows[m];
      float l_ours = r.val[0], l_ref = -INFINITY;
      for (size_t i = 0; i < r.ids.size(); ++i)
        if (r.ids[i] == ref_gen[m]) l_ref = r.val[i];
      std::printf("; first difference at generated index %zu: ours %d (logit %.4f), llama.cpp %d (our logit %.4f), our margin %.4f\n", m,
                  gen[m], l_ours, ref_gen[m], l_ref, l_ours - l_ref);
    } else {
      std::printf("\n");
    }
  }
  return 0;
}

// ---- kl ---------------------------------------------------------------------------------------------------------------
int cmd_kl(const Args& a) {
  if (a.pos.size() != 2) fail("usage: rue-ref kl ORACLE_TOP64 OUR_TOP64   (the top64.tsv files, or their directories)");
  auto path = [](std::string p) {
    if (p.size() < 4 || p.substr(p.size() - 4) != ".tsv") p += "/top64.tsv";
    return p;
  };
  auto o = read_top64(path(a.pos[0]));
  auto u = read_top64(path(a.pos[1]));
  std::vector<double> per;
  KlStats k = kl_from_top64(o, u, &per);
  std::sort(per.begin(), per.end());
  std::printf("positions %d: mean KL %.5f  max KL %.5f (pos %d)  median %.5f  p90 %.5f | top-1 agreement %.2f %% (%d of %d differ)\n", k.n,
              k.mean_kl, k.max_kl, k.max_kl_pos, per.empty() ? 0.0 : per[per.size() / 2], per.empty() ? 0.0 : per[std::min(per.size() - 1, per.size() * 9 / 10)],
              100.0 * k.top1_agree, k.top1_mismatch, k.n);
  return 0;
}

// ---- compare ----------------------------------------------------------------------------------------------------------
int cmd_compare(const Args& a) {
  if (a.pos.size() != 2) fail("usage: rue-ref compare ORACLE_DIR OUR_DIR [--thr X] [--taps REGEX] [--positions LIST] [--all]");
  CompareOptions o;
  o.thr = std::atof(a.get("thr", "1e-5").c_str());
  o.taps = a.get("taps");
  o.all = a.has("all");
  o.ple_layer = std::atoi(a.get("ple-layer", "1").c_str());
  if (a.has("positions")) o.positions = parse_list(a.get("positions"), 1 << 30);
  std::string oracle = a.pos[0];
  if (nc::is_nc_oracle_dump(oracle)) {
    const std::string conv = a.pos[1] + "/oracle_taps";
    const int n = nc::oracle_to_taps(oracle, conv, o.positions);
    std::fprintf(stderr, "rue-ref: nemochonk oracle dump: %d nodes converted to tap names in %s\n", n, conv.c_str());
    oracle = conv;
  }
  compare_dirs(oracle, a.pos[1], o);
  return 0;
}

// ---- check-index: the QSA selection on the oracle's own inputs ----------------------------------------------------------
// For every attention layer of the oracle dump: our indexer scoring applied to the oracle's query and pooled keys must give
// the oracle's scores, the oracle's selected block set and its cell list.
int cmd_check_index(const Args& a) {
  if (a.pos.size() != 1) fail("usage: rue-ref check-index ORACLE_DIR --positions LIST");
  OracleReader rd(a.pos[0]);
  const auto poss = parse_list(a.get("positions"), 1 << 30);
  int bad = 0, checked = 0;
  for (int pos : poss) {
    const int nv = (pos + 1) / 4;
    std::printf("position %d: %d complete blocks visible (%s)\n", pos, nv, nv > 512 ? "sparse: 512 of them are selected" : "dense: all selected");
    for (int il = 3; il < 40; il += 4) {
      const std::string pre = "L" + std::to_string(il) + ".attn.";
      std::vector<float> q, pool, score_o;
      std::vector<int32_t> top_o, cells_o;
      if (!rd.get(pos, pre + "idx.q", q) || !rd.get(pos, pre + "idx.pool", pool) || !rd.get(pos, pre + "idx.score", score_o) ||
          !rd.get_i32(pos, pre + "idx.top", top_o) || !rd.get_i32(pos, pre + "cells", cells_o)) {
        std::printf("  L%-2d: oracle nodes missing\n", il);
        continue;
      }
      ++checked;
      std::vector<float> sc(nv);
      ops::index_scores(q.data(), pool.data(), nv, sc.data());
      double mx = 0, ref = 0;
      for (int b = 0; b < nv; ++b) {
        mx = std::max(mx, static_cast<double>(std::fabs(sc[b] - score_o[b])));
        ref = std::max(ref, static_cast<double>(std::fabs(score_o[b])));
      }
      // oracle selection: the visible entries of its top-k
      std::vector<int32_t> sel_o;
      for (int32_t id : top_o)
        if (id >= 0 && id < nv && score_o[id] > -INFINITY) sel_o.push_back(id);
      std::sort(sel_o.begin(), sel_o.end());
      const auto picks_ours = ops::select_blocks(sc.data(), nv, 512);                 // our scores, our rule
      const auto picks_rule = ops::select_blocks(score_o.data(), nv, 512);            // the oracle's scores, our rule
      std::vector<int32_t> cells_x;
      for (int32_t c : cells_o)
        if (c >= 0) cells_x.push_back(c);
      const auto cells_ours = ops::attended_cells(picks_rule, nv, pos);
      const bool same_rule = picks_rule == sel_o, same_ours = picks_ours == sel_o, same_cells = cells_ours == cells_x;
      size_t diff = 0;
      for (int32_t b : picks_ours) diff += !std::binary_search(sel_o.begin(), sel_o.end(), b);
      std::printf("  L%-2d scores: max |d| %.2e (rel %.2e)   blocks: oracle rule on oracle scores %s, our scores %s (%zu of %zu differ)   cell list %s\n", il, mx,
                  mx / std::max(ref, 1e-30), same_rule ? "IDENTICAL" : "DIFFERENT", same_ours ? "identical" : "different", diff, sel_o.size(),
                  same_cells ? "IDENTICAL (order and tail)" : "DIFFERENT");
      bad += !(same_rule && same_cells);
    }
  }
  std::printf("check-index: %d layer checks, %d with a rule/list mismatch\n", checked, bad);
  return bad ? 1 : 0;
}

// ---- check-attn: the attention operator alone, on the oracle's own q, K, V and cell list ----------------------------------
// For every attention layer and position: K and V caches are built from the oracle's roped keys and values of positions
// 0..p (rounded to F16 as the cache stores them), the query is the oracle's, the cells are the oracle's list; our
// flash-attention loop must reproduce the oracle's pre-gate attention output.
int cmd_check_attn(const Args& a) {
  if (a.pos.size() != 1) fail("usage: rue-ref check-attn ORACLE_DIR --positions LIST   (positions 0..max must be in the dump)");
  OracleReader rd(a.pos[0]);
  const auto poss = parse_list(a.get("positions"), 1 << 30);
  const int last = poss.empty() ? 0 : poss.back();
  double worst = 0;
  for (int il = 3; il < 40; il += 4) {
    const std::string pre = "L" + std::to_string(il) + ".attn.";
    std::vector<uint16_t> K(static_cast<size_t>(last + 1) * 512), V(static_cast<size_t>(last + 1) * 512);
    bool ok = true;
    for (int p = 0; p <= last && ok; ++p) {
      std::vector<float> k, v;
      if (!rd.get(p, pre + "k", k) || !rd.get(p, pre + "v", v) || k.size() != 512 || v.size() != 512) { ok = false; break; }
      for (int i = 0; i < 512; ++i) {
        K[static_cast<size_t>(p) * 512 + i] = gm::f32_to_f16(k[i]);
        V[static_cast<size_t>(p) * 512 + i] = gm::f32_to_f16(v[i]);
      }
    }
    if (!ok) {
      std::printf("L%-2d: oracle k/v of positions 0..%d not all in the dump\n", il, last);
      continue;
    }
    std::printf("L%-2d", il);
    for (int p : poss) {
      std::vector<float> q, pre_o;
      std::vector<int32_t> cells;
      if (!rd.get(p, pre + "q", q) || !rd.get(p, pre + "pregate", pre_o) || !rd.get_i32(p, pre + "cells", cells)) {
        std::printf("  p%d: missing", p);
        continue;
      }
      std::vector<int32_t> cl;
      for (int32_t c : cells)
        if (c >= 0) cl.push_back(c);
      std::vector<float> out(4096);
      for (int h = 0; h < 16; ++h)
        ops::flash_head(q.data() + h * 256, K.data(), V.data(), h / 8, cl.data(), static_cast<int>(cl.size()), 1.0f / std::sqrt(256.0f), out.data() + h * 256);
      double mx = 0, ref = 0;
      for (int i = 0; i < 4096; ++i) {
        mx = std::max(mx, static_cast<double>(std::fabs(out[i] - pre_o[i])));
        ref = std::max(ref, static_cast<double>(std::fabs(pre_o[i])));
      }
      worst = std::max(worst, mx / std::max(ref, 1e-30));
      std::printf("  p%d %.1e", p, mx / std::max(ref, 1e-30));
    }
    std::printf("\n");
  }
  std::printf("check-attn: worst relative error of the attention output (max|d| / max|ref|) %.2e\n", worst);
  return 0;
}

// ---- draft (MTP) --------------------------------------------------------------------------------------------------------
int cmd_draft(const Args& a) {
  const auto toks = read_token_file(a.get("tokens"));
  auto ref = load_ref(a);
  const int N = static_cast<int>(toks.size());
  const auto dump_pos = parse_list(a.get("positions", "last"), N);
  const std::set<int> dumpset(dump_pos.begin(), dump_pos.end());
  DumpWriter w(a.get("out", "mtp_out"));
  State st = ref->new_state();
  MtpState ms = ref->new_mtp_state();
  std::vector<float> logits(kVocab), dl(kVocab), h_prev(kHcDim, 0.0f), h_cur(kHcDim), h_out(kHcDim);
  // --h-file: the trunk residuals h_nextn of an oracle run (N rows of 8192 floats, oracle_mtp writes h_nextn.f32); without it
  // the trunk of this reference is run and its own h is used
  std::vector<float> h_file;
  if (a.has("h-file")) {
    auto b = read_file_bytes(a.get("h-file"));
    h_file.resize(b.size() / 4);
    std::memcpy(h_file.data(), b.data(), b.size());
    if (h_file.size() < static_cast<size_t>(N) * kHcDim) fail("rue-ref: %s holds fewer than %d rows", a.get("h-file").c_str(), N);
  }
  for (int i = 0; i < N; ++i) {
    if (h_file.empty()) {
      ref->step(st, toks[i], logits.data(), nullptr, h_cur.data());
    } else {
      std::memcpy(h_cur.data(), h_file.data() + static_cast<size_t>(i) * kHcDim, kHcDim * 4);
    }
    // MTP row at position i consumes token x_i and the trunk residual of position i-1 (zeros before the start)
    Taps taps(a.get("taps"));
    const bool dump = dumpset.count(i) > 0;
    ref->draft_step(ms, toks[i], h_prev.data(), dl.data(), h_out.data(), dump ? &taps : nullptr);
    TopKRow row = top_k_row(dl.data(), kVocab, 64);
    row.pos = i;
    row.token = toks[i];
    w.top64(row);
    if (dump) w.write_logits(i, dl.data(), kVocab);
    w.position(i, toks[i], dump ? &taps : nullptr, row.argmax, 0.0);
    h_prev = h_cur;
  }
  return 0;
}


// ---- Mistral 5 Nano (nemochonk) -----------------------------------------------------------------------------------------
std::string model_path(const Args& a) { return a.get("model", env_str("RUE_MODEL")); }

bool is_nc_model(const Args& a) {
  const std::string m = model_path(a);
  if (m.empty()) return false;
  return gguf::detect_model_kind(gguf::File::open(m)) == ModelKind::NemoChonk;
}

std::unique_ptr<nc::Reference> load_nc(const Args& a) {
  nc::Options o;
  o.mode = parse_mode(a.get("mode", "ggml"));
  o.threads = static_cast<int>(a.has("threads") ? std::atol(a.get("threads").c_str()) : env_long("RUE_REF_THREADS", 16));
  o.attn_threads = std::atoi(a.get("attn-threads", "16").c_str());
  o.n_ctx = std::atoi(a.get("n-ctx", "4096").c_str());
  const double t0 = now_s();
  auto r = nc::Reference::load(model_path(a), o);
  std::fprintf(stderr, "rue-ref: nemochonk loaded in %.1f s (mode %s, %d threads, attention split as for %d threads, n_ctx %d)\n%s\n",
               now_s() - t0, mode_name(o.mode), o.threads, o.attn_threads, o.n_ctx, r->config().describe().c_str());
  return r;
}

// the streams after every block from a (converted) oracle dump
struct NcFeed : Feed {
  std::map<std::pair<int, std::string>, std::string> files;
  std::string dir;
  int pos = 0;
  explicit NcFeed(const std::string& oracle_dir, const std::string& work) {
    dir = oracle_dir;
    if (nc::is_nc_oracle_dump(oracle_dir)) {
      dir = work;
      nc::oracle_to_taps(oracle_dir, dir);
    }
    for (const auto& r : read_index(dir))
      if (r.file != "-") files[{r.pos, r.name}] = r.file;
  }
  bool fill(const std::string& tap, float* dst, size_t n) override {
    auto it = files.find({pos, tap});
    if (it == files.end()) return false;
    const auto b = read_file_bytes(dir + "/" + it->second);
    if (b.size() != n * 4) return false;
    std::memcpy(dst, b.data(), n * 4);
    return true;
  }
};

std::string nc_meta(const char* cmd, const nc::Reference& r, int n_tokens, double secs, const std::string& tokens) {
  char b[1024];
  std::snprintf(b, sizeof b,
                "{\n \"tool\": \"rue-ref %s\",\n \"model\": \"nemochonk\",\n \"mode\": \"%s\",\n \"threads\": %d,\n \"attn_threads\": %d,\n "
                "\"n_ctx\": %d,\n \"n_tokens\": %d,\n \"seconds\": %.3f,\n \"tokens_per_second\": %.4f,\n \"rss_anon_kb\": %ld,\n "
                "\"peak_rss_kb\": %ld,\n \"tokens_file\": \"%s\"\n}",
                cmd, mode_name(r.options().mode), r.options().threads, r.options().attn_threads, r.options().n_ctx, n_tokens, secs,
                secs > 0 ? n_tokens / secs : 0.0, rss_anon_kb(), peak_rss_kb(), tokens.c_str());
  return b;
}

int nc_cmd_run(const Args& a, bool logits_only) {
  const auto toks = read_token_file(a.get("tokens"));
  if (toks.empty() || !a.has("out")) fail("usage: rue-ref %s --tokens FILE --out DIR [...]", logits_only ? "logits" : "run");
  auto ref = load_nc(a);
  const int N = static_cast<int>(toks.size()), V = ref->config().n_vocab;
  const auto dump_pos = logits_only ? std::vector<int>{} : parse_list(a.get("positions", "last"), N);
  const std::set<int> dumpset(dump_pos.begin(), dump_pos.end());
  DumpWriter w(a.get("out"));
  nc::State st = ref->new_state();
  std::vector<float> logits(V);
  const std::string filter = a.get("taps");
  std::unique_ptr<NcFeed> feed;
  if (a.has("feed")) feed = std::make_unique<NcFeed>(a.get("feed"), a.get("out") + "/feed_taps");
  const double t_all = now_s();
  for (int i = 0; i < N; ++i) {
    const bool dump = dumpset.count(i) > 0;
    Taps taps(filter);
    const double t0 = now_s();
    if (feed) feed->pos = i;
    ref->step(st, toks[i], logits.data(), dump ? &taps : nullptr, nullptr, feed.get());
    const double dt = now_s() - t0;
    TopKRow row = top_k_row(logits.data(), V, 64);
    row.pos = i;
    row.token = toks[i];
    w.top64(row);
    if (dump) w.write_logits(i, logits.data(), V);
    w.position(i, toks[i], dump ? &taps : nullptr, row.argmax, dt);
    if (i % 16 == 0 || i == N - 1)
      std::fprintf(stderr, "rue-ref: pos %d/%d  %.2f s/token  (%.2f tok/s overall)  anon RSS %.2f GB\n", i + 1, N, dt, (i + 1) / (now_s() - t_all),
                   rss_anon_kb() / 1048576.0);
  }
  const double secs = now_s() - t_all;
  w.write_meta(nc_meta(logits_only ? "logits" : "run", *ref, N, secs, a.get("tokens")));
  std::fprintf(stderr, "rue-ref: %d tokens in %.1f s = %.3f tok/s, peak RSS %.2f GB (anonymous now %.2f GB)\n", N, secs, N / secs,
               peak_rss_kb() / 1048576.0, rss_anon_kb() / 1048576.0);
  return 0;
}

int nc_cmd_generate(const Args& a) {
  const auto toks = read_token_file(a.get("tokens"));
  if (toks.empty()) fail("usage: rue-ref generate --tokens FILE -n N [...]");
  const int n_gen = std::atoi(a.get("n", "64").c_str());
  auto ref = load_nc(a);
  const int V = ref->config().n_vocab;
  nc::State st = ref->new_state();
  std::vector<float> logits(V);
  for (size_t i = 0; i + 1 < toks.size(); ++i) ref->step(st, toks[i], nullptr);
  int cur = toks.back();
  std::vector<int32_t> gen;
  const double t1 = now_s();
  for (int i = 0; i < n_gen; ++i) {
    ref->step(st, cur, logits.data());
    cur = top_k_row(logits.data(), V, 1).argmax;
    gen.push_back(cur);
  }
  std::printf("generated:");
  for (auto g : gen) std::printf(" %d", g);
  std::printf("\n");
  std::fprintf(stderr, "rue-ref: %d generated in %.1f s\n", n_gen, now_s() - t1);
  if (a.has("ref")) {
    const auto ref_gen = json_int_array(a.get("ref"), "generated_ids");
    size_t m = 0;
    while (m < gen.size() && m < ref_gen.size() && gen[m] == ref_gen[m]) ++m;
    std::printf("match with %s: %zu of %zu tokens identical\n", a.get("ref").c_str(), m, std::min(gen.size(), ref_gen.size()));
  }
  return 0;
}

// MTP self-check: the draft head at row i reads token i+1 and the trunk's result_norm of position i; its argmax is compared
// with the trunk's argmax at position i+1 (both predict token i+2).
int nc_cmd_draft(const Args& a) {
  const auto toks = read_token_file(a.get("tokens"));
  if (toks.size() < 3) fail("usage: rue-ref draft --tokens FILE [--out DIR] [...] (at least 3 tokens)");
  auto ref = load_nc(a);
  const int V = ref->config().n_vocab, E = ref->config().n_embd, N = static_cast<int>(toks.size());
  nc::State st = ref->new_state();
  nc::MtpState mt = ref->new_mtp_state();
  std::vector<float> logits(V), dl(V), h(E), hd(E);
  std::vector<int> trunk_arg(N), draft_arg(N, -1);
  std::unique_ptr<DumpWriter> w;
  if (a.has("out")) w = std::make_unique<DumpWriter>(a.get("out"));
  for (int i = 0; i < N; ++i) {
    ref->step(st, toks[i], logits.data(), nullptr, h.data());
    trunk_arg[i] = top_k_row(logits.data(), V, 1).argmax;
    if (i + 1 < N) {
      ref->draft_step(mt, toks[i + 1], h.data(), dl.data(), hd.data());
      TopKRow row = top_k_row(dl.data(), V, 64);
      row.pos = i + 1;
      row.token = toks[i + 1];
      draft_arg[i + 1] = row.argmax;
      if (w) w->top64(row);
    }
  }
  int agree = 0, n = 0;
  for (int i = 1; i < N; ++i) {
    ++n;
    if (draft_arg[i] == trunk_arg[i]) ++agree;
  }
  std::printf("MTP draft vs trunk argmax (both predict the token after the next): %d of %d agree (%.1f %%)\n", agree, n, 100.0 * agree / n);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::fprintf(stderr,
                   "usage: rue-ref run|compare|logits|kl|generate|draft ...   (see the header of src/ref/main.cpp)\n");
      return 2;
    }
    const std::string cmd = argv[1];
    const std::set<std::string> flags = {"all", "help"};
    Args a = parse_args(argc, argv, 2, flags);
    const bool loads_model = cmd == "run" || cmd == "logits" || cmd == "generate" || cmd == "draft";
    if (loads_model && is_nc_model(a)) {
      if (cmd == "run") return nc_cmd_run(a, false);
      if (cmd == "logits") return nc_cmd_run(a, true);
      if (cmd == "generate") return nc_cmd_generate(a);
      return nc_cmd_draft(a);
    }
    if (cmd == "run") return cmd_run(a, false);
    if (cmd == "logits") return cmd_run(a, true);
    if (cmd == "compare") return cmd_compare(a);
    if (cmd == "kl") return cmd_kl(a);
    if (cmd == "generate") return cmd_generate(a);
    if (cmd == "draft") return cmd_draft(a);
    if (cmd == "check-index") return cmd_check_index(a);
    if (cmd == "check-attn") return cmd_check_attn(a);
    std::fprintf(stderr, "rue-ref: unknown command '%s'\n", cmd.c_str());
    return 2;
  } catch (const rue::Error& e) {
    std::fprintf(stderr, "rue-ref: error: %s\n", e.what());
    return 1;
  }
}
