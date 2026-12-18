// rue-roundtest: exactness tests and measurements of the round loop.
//
//   --mode basic   token streams of the plain engine vs rounds with every drafter and with scripted / garbage proposals; greedy and sampled (T = 1, seed 7); the state
//                  after the run is compared with the plain state by the logits (bit for bit) of 64 further teacher-forced steps          [--prompt code|think|both]
//   --mode stops   stop token inside a round, max_tokens inside a round, context full inside a round, cancel inside a round (stream prefix + state)
//   --mode engine  through Engine / Session (make_gpu_engine): draft none vs draft all: streams (greedy, sampled, top-k 20, penalties), prefix reuse after a drafted
//                  generation (live, divergent), cancel and continue
//   --mode acc     acceptance by depth and tokens per round of the MTP drafter on the card (fixed depth, gate on / off, policy), JSON to --out
//   --mode cost    cost of every part of a round with the sequential verifier + the window projection; CostTable JSON to --out
//
// Reference ("plain"): GpuCore::step one token at a time with the head of the request (the loop of gpu_engine.cpp), no drafters involved.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>

#include "common/common.hpp"
#include "engine/copy_drafter.hpp"
#include "engine/dflash2_drafter.hpp"
#include "engine/gpu_core.hpp"
#include "engine/mtp_drafter.hpp"
#include "engine/round_loop.hpp"
#include "engine/verify_seq.hpp"
#include "engine/window_verify.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
std::vector<long> json_array(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("key %s not found", key);
  size_t a = s.find('[', k), b = s.find(']', a);
  std::vector<long> v;
  for (size_t i = a + 1; i < b;) {
    if (s[i] >= '0' && s[i] <= '9') {
      long x = 0;
      while (i < b && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}
std::vector<int32_t> load_prompt(const std::string& which) {
  std::string path = which;
  if (which == "code" || which == "think") {
    std::string dir = env_str("RUE_SRC").empty() ? std::string(RUE_MTP_DATA_DIR) : env_str("RUE_SRC") + "/src/engine/data";
    path = dir + "/mtp_" + which + "_gen.json";
  }
  std::vector<int32_t> p;
  for (long v : json_array(slurp(path), "prompt_ids")) p.push_back(static_cast<int32_t>(v));
  return p;
}

uint64_t fnv(const void* d, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* p = static_cast<const uint8_t*>(d);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
uint64_t hash_tokens(const std::vector<int32_t>& v) { return fnv(v.data(), v.size() * 4); }
long first_diff(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i)
    if (a[i] != b[i]) return static_cast<long>(i);
  return a.size() == b.size() ? -1 : static_cast<long>(n);
}

int g_fail = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

// ---- the proposals of the tests: the true continuation with errors, or garbage --------------------------------------------------------------------
class ScriptedDrafter final : public Drafter {
 public:
  ScriptedDrafter(const std::vector<int32_t>* truth, double p_err, uint64_t seed, double p_stop = 0.0, int32_t stop_id = 248046)
      : truth_(truth), p_err_(p_err), rng_(seed), p_stop_(p_stop), stop_id_(stop_id) {}
  std::string name() const override { return "scripted"; }
  uint32_t max_proposals() const override { return 127; }
  void commit(uint32_t, std::span<const uint32_t>, const RowFeatures&) override {}
  void truncate(uint32_t) override {}
  Proposal propose(uint32_t, uint32_t pos, uint32_t k, const SamplingParams&) override {
    Proposal p;
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> any(0, 248000);
    for (uint32_t j = 0; j < k; ++j) {
      const size_t at = static_cast<size_t>(pos) + 1 + j;
      uint32_t t;
      if (at < truth_->size() && u(rng_) >= p_err_) t = static_cast<uint32_t>((*truth_)[at]);
      else t = any(rng_);
      if (u(rng_) < p_stop_) t = static_cast<uint32_t>(stop_id_);
      p.tokens.push_back(t);
    }
    p.match_len = 64;
    return p;
  }
 private:
  const std::vector<int32_t>* truth_;
  double p_err_;
  std::mt19937_64 rng_;
  double p_stop_;
  int32_t stop_id_;
};

// --window-rows N: the widest verification window of the rig and of the engines of mode engine (0 = RUE_WINDOW_ROWS, else the verifier's default of 8)
int g_window_rows = 0;
uint32_t window_rows_of_rig() {
  const long n = g_window_rows > 0 ? g_window_rows : env_long("RUE_WINDOW_ROWS", WindowOptions{}.max_width);
  if (n < 1 || n > static_cast<long>(kMaxCols)) fail("window rows %ld: 1..%u are built", n, kMaxCols);
  return static_cast<uint32_t>(n);
}

// ---- the rig: card, verifier, drafters, loop -----------------------------------------------------------------------------------------------------
struct Rig {
  std::unique_ptr<GpuCore> core;
  std::unique_ptr<Verifier> ver;          // WindowVerifier (default) or SequentialVerifier (RUE_VERIFIER=seq: the oracle)
  bool window = false;
  std::unique_ptr<MtpDrafter> mtp;
  std::unique_ptr<Dflash2Drafter> d2;       // null when there is no drafter file (the DFlash2 configurations are skipped)
  std::unique_ptr<CopyDrafter> copy;
  std::unique_ptr<RoundLoop> loop;
  std::function<bool(int32_t)> stop_fn = [](int32_t) { return false; };
  std::vector<int32_t> content;

  explicit Rig(uint32_t kv, bool with_mtp = true) {
    GpuCoreOptions go;
    go.kv_cells = kv;
    go.features = true;
    core = std::make_unique<GpuCore>(go);
    window = env_str("RUE_VERIFIER", "window") != "seq";
    if (window) {
      WindowOptions wo;
      wo.max_width = window_rows_of_rig();
      auto w = std::make_unique<WindowVerifier>(*core, wo);
      w->warm();
      ver = std::move(w);
    } else {
      ver = std::make_unique<SequentialVerifier>(*core);
    }
    if (with_mtp) {
      MtpDrafterOptions mo;
      mo.verbose = false;
      mtp = std::make_unique<MtpDrafter>(*core, mo);
      mtp->warm();
    }
    if (!dflash2_default_file().empty()) {
      Dflash2DrafterOptions d2o;
      d2o.verbose = false;
      d2 = std::make_unique<Dflash2Drafter>(*core, d2o);
      d2->warm();
    }
    copy = std::make_unique<CopyDrafter>();
    RoundOptions ro;
    RoundLoop::Hooks h;
    h.is_stop = [this](int32_t t) { return stop_fn(t); };
    h.think_open = 248068;    // the reasoning markers of the vocabulary (the engine finds them with the tokenizer): the regime rule of "auto" needs them
    h.think_close = 248069;
    loop = std::make_unique<RoundLoop>(*ver, mtp.get(), d2.get(), copy.get(), ro, make_window_cost_table(ro), std::move(h));
  }

  // what GpuSession::set_prompt does (no prefix reuse)
  void read_prompt(const std::vector<int32_t>& prompt, bool with_kit) {
    core->reset_state();
    loop->truncate(0);
    std::vector<uint32_t> fed;
    uint32_t p0 = 0;
    for (size_t i = 0; i + 1 < prompt.size(); ++i) {
      core->set_feature_slot(static_cast<uint32_t>(fed.size()));
      core->step(static_cast<uint32_t>(prompt[i]), HeadMode::None);
      fed.push_back(static_cast<uint32_t>(prompt[i]));
      if (fed.size() == 32) {
        if (with_kit) loop->commit_rows(p0, fed);
        p0 += 32;
        fed.clear();
      }
    }
    if (with_kit && !fed.empty()) loop->commit_rows(p0, fed);
    content = prompt;
  }
};

// kind 0: greedy; 1: keyed sampling over the whole vocabulary (T = 1, seed 7); 2: the server's reasoning defaults (T 1, top-k 20, top-p 0.95); 3: its non-reasoning defaults (T 0.7, top-k 20,
// top-p 0.8, presence 1.5); 4: top-k 5 with frequency and repetition penalties (T 1.2)
std::vector<int> g_kinds = {0, 1};
const char* kind_name(int kind) {
  static const char* n[] = {"greedy", "sampled T=1 seed 7", "T=1 top-k 20 top-p 0.95 seed 7", "T=0.7 top-k 20 top-p 0.8 presence 1.5 seed 7", "T=1.2 top-k 5 freq 0.3 rep 1.1 seed 7"};
  return n[kind];
}
SamplingParams sampling_of(int kind) {
  SamplingParams s;
  if (kind >= 1) {
    s.temperature = 1.0f;
    s.seed = 7;
    s.top_k = 0;
    s.top_p = 1.0f;
  }
  if (kind == 2) { s.top_k = 20; s.top_p = 0.95f; }
  if (kind == 3) { s.temperature = 0.7f; s.top_k = 20; s.top_p = 0.8f; s.presence_penalty = 1.5f; }
  if (kind == 4) { s.temperature = 1.2f; s.top_k = 5; s.frequency_penalty = 0.3f; s.repetition_penalty = 1.1f; }
  return s;
}

struct Plain {
  std::vector<int32_t> stream;     // generated tokens
  std::vector<uint64_t> hq;        // hq[q - (n - 1)] = hash of the logits after feeding the token at absolute position q
  std::vector<int32_t> prompt;
  int32_t tok_at(size_t q) const { return q < prompt.size() ? prompt[q] : stream[q - prompt.size()]; }
};

// the plain loop with the head of the request, no drafters
void plain_stream(Rig& rig, const std::vector<int32_t>& prompt, const SamplingParams& sp, int n, Plain& out) {
  out.prompt = prompt;
  rig.read_prompt(prompt, false);
  const HeadChoice hc = choose_head(sp);
  rig.core->set_sampling(hc.hs);
  rig.core->pen_reset();
  out.stream.clear();
  std::vector<int32_t> content = prompt;
  for (int i = 0; i < n; ++i) {
    rig.core->set_feature_slot(0);
    const int32_t t = static_cast<int32_t>(plain_token(*rig.core, static_cast<uint32_t>(content.back()), hc));
    content.push_back(t);
    out.stream.push_back(t);
  }
}

uint64_t logits_hash(Rig& rig) {
  const std::vector<float> l = rig.core->read_logits();
  return fnv(l.data(), l.size() * 4);
}

// teacher-forced fingerprints of the plain states
void fingerprints(Rig& rig, Plain& pl) {
  rig.read_prompt(pl.prompt, false);
  rig.core->set_sampling(HeadSampling{});
  pl.hq.clear();
  const size_t n = pl.prompt.size();
  for (size_t q = n - 1; q < n - 1 + pl.stream.size(); ++q) {
    rig.core->set_feature_slot(0);
    rig.core->step(static_cast<uint32_t>(pl.tok_at(q)), HeadMode::Logits);
    pl.hq.push_back(logits_hash(rig));
  }
}

// the state of the card equals the plain state: 64 teacher-forced steps give the same logits bit for bit
bool state_equals(Rig& rig, const Plain& pl, int steps = 64) {
  rig.core->set_sampling(HeadSampling{});
  const size_t n = pl.prompt.size();
  const uint32_t P = rig.core->pos();
  int bad = 0;
  for (int i = 0; i < steps; ++i) {
    const size_t q = P + static_cast<size_t>(i);
    if (q - (n - 1) >= pl.hq.size()) break;
    rig.core->set_feature_slot(0);
    rig.core->step(static_cast<uint32_t>(pl.tok_at(q)), HeadMode::Logits);
    if (logits_hash(rig) != pl.hq[q - (n - 1)]) ++bad;
  }
  return bad == 0;
}

struct RunOut {
  GenerateResult res;
  RoundStats st;
  double wall_s = 0;
};
RunOut run_rounds(Rig& rig, const std::vector<int32_t>& prompt, const SamplingParams& sp, int n, int ctx, const std::function<bool(std::span<const int32_t>)>& cb = {}) {
  rig.read_prompt(prompt, true);
  rig.loop->reset_stats();
  const double t0 = now_s();
  RunOut o;
  rig.core->pen_reset();
  o.res = rig.loop->generate(sp, n, rig.content, ctx, cb);
  o.wall_s = now_s() - t0;
  o.st = rig.loop->stats();
  return o;
}

std::vector<int32_t> delivered(const Rig& rig, size_t n_prompt) { return std::vector<int32_t>(rig.content.begin() + static_cast<std::ptrdiff_t>(n_prompt), rig.content.end()); }

// ---------------------------------------------------------------------------------------------------------------------------------
int mode_basic(Rig& rig, const std::string& which, int ntok) {
  std::vector<std::string> prompts = which == "both" ? std::vector<std::string>{"code", "think"} : std::vector<std::string>{which};
  for (const std::string& pn : prompts) {
    const std::vector<int32_t> prompt = load_prompt(pn);
    for (int sampled : g_kinds) {
      const SamplingParams sp = sampling_of(sampled);
      std::printf("== prompt %s (%zu tokens), %s, %d tokens\n", pn.c_str(), prompt.size(), kind_name(sampled), ntok);
      Plain pl;
      const double t0 = now_s();
      plain_stream(rig, prompt, sp, ntok + 70, pl);
      fingerprints(rig, pl);
      std::vector<int32_t> ref(pl.stream.begin(), pl.stream.begin() + ntok);
      std::printf("  plain: %d tokens in %.1f s (+ fingerprints), fnv %016llx\n", ntok + 70, now_s() - t0, (unsigned long long)hash_tokens(ref));
      struct Cfg { const char* name; const char* draft; int fixed_k; bool gate; Drafter* copy_slot; const char* rule = ""; double d2_cut = 0.0; };
      // the scripted drafters are built with the stream of the PROMPT of this loop: the truth vector must hold prompt + stream (positions are absolute)
      std::vector<int32_t> truth = prompt;
      truth.insert(truth.end(), pl.stream.begin(), pl.stream.end());
      ScriptedDrafter s_oracle(&truth, 0.0, 1), s_flaky(&truth, 0.3, 2, 0.01), s_garbage(&truth, 1.0, 3, 0.02), s_mixed(&truth, 0.1, 4, 0.002);
      const Cfg cfgs[] = {
          {"mtp policy", "mtp", 0, true, nullptr},
          {"mtp k=3", "mtp", 3, true, nullptr},
          {"mtp k=4 no gate", "mtp", 4, false, nullptr},
          {"copy k=8 (suffix)", "copy", 8, true, nullptr},
          {"scripted exact k=8", "copy", 8, true, &s_oracle},
          {"scripted exact policy (wide)", "copy", 0, true, &s_oracle},
          {"scripted 30% wrong k=6", "copy", 6, true, &s_flaky},
          {"scripted garbage k=5", "copy", 5, true, &s_garbage},
          {"scripted 10% wrong policy", "copy", 0, true, &s_mixed},
          {"mtp + copy(suffix) policy", "all", 0, true, nullptr, "mtp"},
          // the DFlash2 drafter (skipped without a drafter file)
          {"dflash2 policy", "dflash2", 0, true, nullptr},
          {"dflash2 k=7", "dflash2", 7, true, nullptr},
          {"dflash2 k=3", "dflash2", 3, true, nullptr},
          {"dflash2 cut 0.5 policy", "dflash2", 0, true, nullptr, "", 0.5},
          {"auto (mtp think / dflash2 answer + copy)", "auto", 0, true, nullptr},
          {"all alternate mtp / dflash2 + copy", "all", 0, true, nullptr, "alternate"},
          {"all alternate k=5", "all", 5, true, nullptr, "alternate"},
          {"dflash2 + scripted 10% wrong (hybrid)", "all", 0, true, &s_mixed, "dflash2"},
      };
      for (const Cfg& c : cfgs) {
        if (!rig.d2 && (std::string(c.name).find("dflash2") != std::string::npos || std::string(c.draft) == "auto" || std::string(c.rule) == "alternate")) continue;   // no drafter file
        rig.loop->options().model_rule = c.rule;
        rig.loop->options().d2_cut = c.d2_cut;
        rig.mtp->set_gate(c.gate);
        rig.loop->options().draft = c.draft;
        rig.loop->options().fixed_k = c.fixed_k;
        rig.loop->set_drafter(draft::kCopy, c.copy_slot ? c.copy_slot : static_cast<Drafter*>(rig.copy.get()));
        RunOut o = run_rounds(rig, prompt, sp, ntok, 1 << 20);
        const std::vector<int32_t> got = delivered(rig, prompt.size());
        const long fd = first_diff(got, ref);
        const bool st = state_equals(rig, pl);
        std::printf("  %-30s tokens %zu fnv %016llx first diff %ld | rounds %llu tok/round %.2f drafts %llu acc %llu | state %s | %.1f s\n", c.name, got.size(), (unsigned long long)hash_tokens(got), fd,
                    (unsigned long long)o.st.rounds, o.st.tokens_per_round(), (unsigned long long)o.st.drafts_verified, (unsigned long long)o.st.drafts_accepted, st ? "equal" : "DIFFERENT", o.wall_s);
        check(fd < 0 && got.size() == ref.size() && st, strf("%s %s %s: stream and state equal plain", pn.c_str(), sampled ? "sampled" : "greedy", c.name));
        rig.loop->set_drafter(draft::kCopy, rig.copy.get());
        rig.loop->options().model_rule = "";
        rig.loop->options().d2_cut = 0.0;
        if (o.st.rounds_by_drafter[draft::kDflash2] || o.st.rounds_by_drafter[draft::kMtp]) {   // acceptance by depth (all drafters of the run), rows per verify
          std::printf("      by depth (offered/accepted):");
          for (int d = 1; d <= 8; ++d)
            if (o.st.offered_at[d]) std::printf(" %d:%llu/%llu", d, (unsigned long long)o.st.offered_at[d], (unsigned long long)o.st.accepted_at[d]);
          std::printf(" | rounds by drafter mtp %llu dflash2 %llu copy %llu\n", (unsigned long long)o.st.rounds_by_drafter[draft::kMtp], (unsigned long long)o.st.rounds_by_drafter[draft::kDflash2],
                      (unsigned long long)o.st.rounds_by_drafter[draft::kCopy]);
        }
      }
      rig.mtp->set_gate(true);
    }
  }
  return g_fail ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
int mode_stops(Rig& rig) {
  const std::vector<int32_t> prompt = load_prompt("code");
  const SamplingParams sp = sampling_of(false);
  Plain pl;
  plain_stream(rig, prompt, sp, 160, pl);
  fingerprints(rig, pl);
  std::vector<int32_t> truth = prompt;
  truth.insert(truth.end(), pl.stream.begin(), pl.stream.end());
  const size_t np = prompt.size();
  struct Cfg { const char* name; const char* draft; int k; double err; };
  std::vector<Cfg> cfgs = {{"scripted exact k=8", "copy", 8, 0.0}, {"scripted exact wide", "copy", 0, 0.0}, {"scripted 30% wrong k=6", "copy", 6, 0.3}, {"mtp k=3", "mtp", 3, 0.0}};
  if (rig.d2) {   // stop / max_tokens / context / cancel inside a DFlash2 round (its own proposals, the policy's cut and a fixed one)
    cfgs.push_back({"dflash2 k=7", "dflash2", 7, 0.0});
    cfgs.push_back({"dflash2 policy", "dflash2", 0, 0.0});
    cfgs.push_back({"dflash2 k=4", "dflash2", 4, 0.0});
  }
  auto setup = [&](const Cfg& c, ScriptedDrafter& sd) {
    rig.loop->options().draft = c.draft;
    rig.loop->options().fixed_k = c.k;
    rig.loop->options().model_rule = "";
    rig.loop->set_drafter(draft::kCopy, std::string(c.draft) == "copy" ? static_cast<Drafter*>(&sd) : rig.copy.get());
  };
  for (const Cfg& c : cfgs) {
    ScriptedDrafter sd(&truth, c.err, 11);
    std::printf("== %s\n", c.name);
    // 1. stop token inside a round: X = a token whose first occurrence in the stream is at m
    for (size_t m : {0u, 1u, 5u, 33u, 100u}) {
      size_t mm = m;
      while (mm < pl.stream.size() && std::find(pl.stream.begin(), pl.stream.begin() + static_cast<std::ptrdiff_t>(mm), pl.stream[mm]) != pl.stream.begin() + static_cast<std::ptrdiff_t>(mm)) ++mm;
      const int32_t X = pl.stream[mm];
      rig.stop_fn = [X](int32_t t) { return t == X; };
      setup(c, sd);
      RunOut o = run_rounds(rig, prompt, sp, 150, 1 << 20);
      const std::vector<int32_t> got = delivered(rig, np);
      const std::vector<int32_t> want(pl.stream.begin(), pl.stream.begin() + static_cast<std::ptrdiff_t>(mm));
      check(got == want && o.res.reason == StopReason::StopToken && o.res.stop_token == X && o.res.n_tokens == static_cast<int>(mm) && state_equals(rig, pl),
            strf("%s: stop token at %zu (round-internal): %zu tokens, reason %d, state", c.name, mm, got.size(), static_cast<int>(o.res.reason)));
      rig.stop_fn = [](int32_t) { return false; };
    }
    // 2. max_tokens inside a round
    for (int n : {1, 2, 3, 7, 8, 9, 33}) {
      setup(c, sd);
      RunOut o = run_rounds(rig, prompt, sp, n, 1 << 20);
      const std::vector<int32_t> got = delivered(rig, np);
      const std::vector<int32_t> want(pl.stream.begin(), pl.stream.begin() + n);
      check(got == want && o.res.reason == StopReason::MaxTokens && o.res.n_tokens == n && state_equals(rig, pl), strf("%s: max_tokens %d: %zu tokens, state", c.name, n, got.size()));
    }
    // 3. context full inside a round
    for (int extra : {1, 2, 5, 9, 40}) {
      setup(c, sd);
      const int ctx = static_cast<int>(np) + extra;
      RunOut o = run_rounds(rig, prompt, sp, 150, ctx);
      const std::vector<int32_t> got = delivered(rig, np);
      const std::vector<int32_t> want(pl.stream.begin(), pl.stream.begin() + extra);
      check(got == want && o.res.reason == StopReason::ContextFull && state_equals(rig, pl), strf("%s: context %d (+%d): %zu tokens, reason %d, state", c.name, ctx, extra, got.size(), static_cast<int>(o.res.reason)));
    }
    // 4. cancel: the callback says stop after the call number k; everything delivered so far is the plain prefix, the state is the plain state
    for (int kcall : {1, 2, 4}) {
      setup(c, sd);
      int calls = 0;
      RunOut o = run_rounds(rig, prompt, sp, 150, 1 << 20, [&](std::span<const int32_t>) { return ++calls < kcall; });
      const std::vector<int32_t> got = delivered(rig, np);
      const std::vector<int32_t> want(pl.stream.begin(), pl.stream.begin() + static_cast<std::ptrdiff_t>(got.size()));
      check(got == want && !got.empty() && o.res.reason == StopReason::Cancelled && o.res.n_tokens == static_cast<int>(got.size()) && state_equals(rig, pl),
            strf("%s: cancel after call %d: %zu tokens delivered, state", c.name, kcall, got.size()));
    }
  }
  rig.loop->set_drafter(draft::kCopy, rig.copy.get());
  return g_fail ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
std::vector<int32_t> gen_engine(Session& s, const SamplingParams& sp, int n, int* drafted = nullptr, int* accepted = nullptr) {
  std::vector<int32_t> out;
  s.generate(sp, n, [&](std::span<const int32_t> t) {
    out.insert(out.end(), t.begin(), t.end());
    return true;
  });
  if (drafted) *drafted = s.stats().draft_tokens;
  if (accepted) *accepted = s.stats().draft_accepted;
  return out;
}

struct EngineRuns {
  std::map<std::string, std::vector<int32_t>> out;
  std::map<std::string, std::pair<int, int>> drafts;
};

void engine_flows(Engine& eng, EngineRuns& R, bool tag_drafts) {
  const std::vector<int32_t> code = load_prompt("code"), think = load_prompt("think");
  std::unique_ptr<Session> s = eng.new_session();
  auto rec = [&](const std::string& k, const std::vector<int32_t>& v, int d, int a) {
    R.out[k] = v;
    if (tag_drafts) R.drafts[k] = {d, a};
  };
  // generate and record in one go (the draft counters are read after the call, not while the arguments are evaluated)
  auto gen_rec = [&](const std::string& k, const SamplingParams& sp, int n) {
    int d = 0, a = 0;
    std::vector<int32_t> v = gen_engine(*s, sp, n, &d, &a);
    rec(k, v, d, a);
    return v;
  };
  struct S { const char* name; SamplingParams sp; int n; };
  SamplingParams topk;
  topk.temperature = 0.8f; topk.top_k = 20; topk.top_p = 0.95f; topk.seed = 3;
  SamplingParams pen = sampling_of(true);
  pen.presence_penalty = 1.5f;
  const S flows[] = {{"greedy", sampling_of(false), 400}, {"sampled", sampling_of(true), 400}, {"topk20", topk, 300}, {"penalty", pen, 150},
                   {"reasoning-defaults", sampling_of(2), 400}, {"nonreasoning-defaults", sampling_of(3), 400}, {"k5-freq-rep", sampling_of(4), 300}};
  for (const auto& pr : {std::make_pair("code", &code), std::make_pair("think", &think)}) {
    for (const S& f : flows) {
      s->set_prompt(*pr.second, false, {});
      gen_rec(std::string(pr.first) + "/" + f.name, f.sp, f.n);
    }
  }
  // prefix reuse after a drafted generation: live continuation, then a divergent prompt
  {
    s->set_prompt(code, false, {});
    std::vector<int32_t> g1 = gen_rec("reuse/turn1", sampling_of(false), 120);
    std::vector<int32_t> p2 = code;
    p2.insert(p2.end(), g1.begin(), g1.end());
    // turn 2 = the live sequence itself (cached = everything but the pending token): the drafters hold exactly this sequence
    s->set_prompt(p2, true, {});
    R.out["reuse/cached2"] = {s->stats().cached_tokens};
    gen_rec("reuse/turn2", sampling_of(false), 120);
    std::vector<int32_t> p3(p2.begin(), p2.begin() + static_cast<std::ptrdiff_t>(code.size() + 50));   // cut inside the answer, other continuation (the checkpoint / full read path)
    p3.insert(p3.end(), think.begin() + 50, think.begin() + 70);
    s->set_prompt(p3, true, {});
    R.out["reuse/cached3"] = {s->stats().cached_tokens};
    gen_rec("reuse/turn3", sampling_of(false), 120);
    // back to the first prompt (checkpoint or full read)
    s->set_prompt(code, true, {});
    R.out["reuse/cached4"] = {s->stats().cached_tokens};
    gen_rec("reuse/turn4", sampling_of(true), 120);
  }
  // cancel and continue without a new prompt
  {
    s->set_prompt(think, false, {});
    std::vector<int32_t> out;
    int calls = 0;
    s->generate(sampling_of(false), 200, [&](std::span<const int32_t> t) {
      out.insert(out.end(), t.begin(), t.end());
      return ++calls < 5;
    });
    std::vector<int32_t> rest = gen_engine(*s, sampling_of(false), 200 - static_cast<int>(out.size()));
    out.insert(out.end(), rest.begin(), rest.end());
    rec("cancel/continue", out, 0, 0);
  }
}

int mode_engine(uint32_t ctx, const std::string& draft_mode) {
  EngineRuns plain, drafted;
  {
    EngineOptions o;
    o.context = static_cast<int>(ctx);
    o.window_rows = g_window_rows;
    o.draft = "none";
    auto eng = make_gpu_engine(o);
    engine_flows(*eng, plain, false);
  }
  {
    EngineOptions o;
    o.context = static_cast<int>(ctx);
    o.window_rows = g_window_rows;
    o.draft = draft_mode;
    auto eng = make_gpu_engine(o);
    RoundLoop* rl = gpu_engine_rounds(*eng);
    check(rl != nullptr, "engine --draft " + draft_mode + " has a round loop");
    engine_flows(*eng, drafted, true);
    if (rl) std::printf("  rounds %llu tokens %llu (%.2f per round) drafts %llu accepted %llu plain rounds %llu\n", (unsigned long long)rl->stats().rounds, (unsigned long long)rl->stats().tokens,
                        rl->stats().tokens_per_round(), (unsigned long long)rl->stats().drafts_verified, (unsigned long long)rl->stats().drafts_accepted, (unsigned long long)rl->stats().plain_rounds);
  }
  for (const auto& kv : plain.out) {
    const auto it = drafted.out.find(kv.first);
    const bool eq = it != drafted.out.end() && it->second == kv.second;
    const long fd = it == drafted.out.end() ? -2 : first_diff(it->second, kv.second);
    const auto dr = drafted.drafts.count(kv.first) ? drafted.drafts[kv.first] : std::pair<int, int>{0, 0};
    check(eq, strf("engine %-16s %4zu tokens fnv %016llx first diff %ld (drafts %d, accepted %d)", kv.first.c_str(), kv.second.size(), (unsigned long long)hash_tokens(kv.second), fd, dr.first, dr.second));
  }
  return g_fail ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// measurements
// ---------------------------------------------------------------------------------------------------------------------------------
std::string stats_json(const RoundStats& s) {
  std::string j = strf("{\"rounds\":%llu,\"tokens\":%llu,\"tokens_per_round\":%.4f,\"plain_rounds\":%llu,\"drafts_verified\":%llu,\"drafts_accepted\":%llu,\"by_depth\":[", (unsigned long long)s.rounds,
                       (unsigned long long)s.tokens, s.tokens_per_round(), (unsigned long long)s.plain_rounds, (unsigned long long)s.drafts_verified, (unsigned long long)s.drafts_accepted);
  bool first = true;
  for (int d = 1; d <= 8; ++d) {
    if (!s.offered_at[d]) continue;
    j += strf("%s{\"depth\":%d,\"seen\":%llu,\"accepted\":%llu,\"cond\":%.4f}", first ? "" : ",", d, (unsigned long long)s.offered_at[d], (unsigned long long)s.accepted_at[d],
              double(s.accepted_at[d]) / double(s.offered_at[d]));
    first = false;
  }
  return j + "]}";
}

int mode_acc(Rig& rig, int ntok, const std::string& out_path) {
  std::string json = "[";
  bool firstrec = true;
  for (const std::string pn : {"code", "think"}) {
    const std::vector<int32_t> prompt = load_prompt(pn);
    {   // the CPU reference's greedy text (the text the CPU acceptance numbers were measured on) against the card's plain greedy text
      std::string dir = env_str("RUE_SRC").empty() ? std::string(RUE_MTP_DATA_DIR) : env_str("RUE_SRC") + "/src/engine/data";
      std::vector<int32_t> cpu;
      for (long v : json_array(slurp(dir + "/mtp_" + pn + "_gen.json"), "generated_ids")) cpu.push_back(static_cast<int32_t>(v));
      Plain pl;
      plain_stream(rig, prompt, sampling_of(false), ntok, pl);
      cpu.resize(std::min<size_t>(cpu.size(), static_cast<size_t>(ntok)));
      std::printf("%-5s card plain greedy vs the CPU reference text: first difference at token %ld of %d\n", pn.c_str(), first_diff(pl.stream, cpu), ntok);
    }
    for (int sampled = 0; sampled < 2; ++sampled) {
      const SamplingParams sp = sampling_of(sampled);
      struct Cfg { const char* name; int depth; bool gate; int fixed; };
      const Cfg cfgs[] = {{"mtp d2 nogate", 2, false, 2}, {"mtp d3 nogate", 3, false, 3}, {"mtp d4 nogate", 4, false, 4}, {"mtp d3 gate", 3, true, 3}, {"mtp d4 gate", 4, true, 4}, {"mtp policy", 0, true, 0}};
      for (int noise = 0; noise <= sampled; ++noise)
      for (const Cfg& c : cfgs) {
        rig.mtp->set_gate(c.gate);
        rig.mtp->set_noise(noise != 0);
        rig.loop->options().draft = "mtp";
        rig.loop->options().fixed_k = c.fixed;
        rig.loop->options().mtp_depth = c.depth;
        RunOut o = run_rounds(rig, prompt, sp, ntok, 1 << 20);
        std::printf("%-5s %-13s %-14s rounds %4llu tok/round %.3f drafts %4llu acc %4llu (%.3f)  cond:", pn.c_str(), sampled ? (noise ? "sampled+noise" : "sampled") : "greedy", c.name, (unsigned long long)o.st.rounds, o.st.tokens_per_round(),
                    (unsigned long long)o.st.drafts_verified, (unsigned long long)o.st.drafts_accepted, o.st.drafts_verified ? double(o.st.drafts_accepted) / double(o.st.drafts_verified) : 0.0);
        for (int d = 1; d <= 4; ++d)
          if (o.st.offered_at[d]) std::printf(" %.3f(%llu)", double(o.st.accepted_at[d]) / double(o.st.offered_at[d]), (unsigned long long)o.st.offered_at[d]);
        std::printf("\n");
        json += strf("%s{\"prompt\":\"%s\",\"sampling\":\"%s\",\"config\":\"%s\",\"stats\":%s}", firstrec ? "" : ",\n", pn.c_str(), sampled ? (noise ? "sampled+noise" : "sampled") : "greedy", c.name, stats_json(o.st).c_str());
        firstrec = false;
      }
    }
  }
  json += "]\n";
  rig.mtp->set_gate(true);
  rig.mtp->set_noise(false);
  rig.loop->options().mtp_depth = 0;
  rig.loop->options().fixed_k = 0;
  if (!out_path.empty()) std::ofstream(out_path) << json;
  return 0;
}

int mode_cost(Rig& rig, int ntok, double row_ms, const std::string& out_path) {
  // plain step cost (the sequential verifier is plain steps): median of one-row verifies
  const std::vector<int32_t> code = load_prompt("code"), think = load_prompt("think");
  std::string json = "{\n";
  double plain_us_code = 0, plain_ms_code = 0;
  struct PartRow { std::string name; double plain_ms, verify_ms, catchup_ms, propose_ms, host_ms; double rounds, toks, rows_run; double wall_per_round; };
  std::vector<PartRow> rows_out;
  for (const std::string pn : {"code", "think"}) {
    const std::vector<int32_t>& prompt = pn == "code" ? code : think;
    // plain: draft none, one row per round
    rig.loop->options().draft = "none";
    rig.loop->options().fixed_k = 0;
    RunOut op = run_rounds(rig, prompt, sampling_of(false), 200, 1 << 20);
    const double plain_ms = op.st.verify_us / double(std::max<uint64_t>(op.st.rounds, 1)) / 1000.0;
    if (pn == "code") { plain_us_code = plain_ms * 1000.0; plain_ms_code = plain_ms; }
    std::printf("%-5s plain rounds: %llu, verify %.3f ms/round, whole loop %.3f ms/round (loop overhead %.1f us/round: decide %.1f, deliver %.1f, commit %.1f)\n", pn.c_str(), (unsigned long long)op.st.rounds,
                plain_ms, op.st.total_us / double(op.st.rounds) / 1000.0, (op.st.total_us - op.st.verify_us) / double(op.st.rounds), op.st.decide_us / double(op.st.rounds), op.st.deliver_us / double(op.st.rounds),
                (op.st.commit_us[0] + op.st.commit_us[2]) / double(op.st.rounds));
    for (int kk : {3, 0}) {
      rig.loop->options().draft = "mtp";
      rig.loop->options().fixed_k = kk;
      rig.loop->options().mtp_depth = 3;
      rig.mtp->reset_timing();
      RunOut o = run_rounds(rig, prompt, sampling_of(false), ntok, 1 << 20);
      const RoundStats& s = o.st;
      const double R = double(std::max<uint64_t>(s.rounds, 1));
      const MtpDrafter::Timing& mt = rig.mtp->timing();
      std::printf("%-5s mtp %s: rounds %llu tok/round %.3f drafts %llu acc %llu | per round (us): verify %.0f (gpu %.0f), mtp commit %.1f (gpu %.1f), copy commit %.1f, propose %.1f (gpu %.1f, bind %.1f), decide %.1f, deliver %.1f, total %.0f\n",
                  pn.c_str(), kk ? "fixed k=3" : "policy", (unsigned long long)s.rounds, s.tokens_per_round(), (unsigned long long)s.drafts_verified, (unsigned long long)s.drafts_accepted, s.verify_us / R,
                  s.verify_gpu_us / R, s.commit_us[0] / R, mt.commit_gpu_us / R, s.commit_us[2] / R, s.propose_us[0] / R, mt.propose_gpu_us / R, mt.propose_bind_us / R, s.decide_us / R, s.deliver_us / R, s.total_us / R);
      // the loop's own cost = everything but verify; per generated token
      const double loop_us = (s.total_us - s.verify_us) / double(std::max<uint64_t>(s.tokens, 1));
      // window projection: every round costs plain + row_ms (rows - 1), plus what the loop spent outside verify (measured)
      for (double p : {plain_ms, 4.0, 3.5}) {
        double win_us = 0;
        for (int w = 1; w <= 33; ++w) win_us += double(s.rows_hist[w]) * (p * 1000.0 + row_ms * 1000.0 * (w - 1));
        win_us += s.total_us - s.verify_us;
        const double tps = double(s.tokens) / (win_us * 1e-6);
        std::printf("      window model p=%.2f ms, %.2f ms/row: %.1f tok/s (sequential measured: %.1f tok/s, plain %.1f)\n", p, row_ms, tps, double(s.tokens) / (s.total_us * 1e-6), 1000.0 / plain_ms);
        json += strf("%s\"proj_%s_%s_p%.2f\": %.2f", json.size() > 2 ? ",\n" : "", pn.c_str(), kk ? "k3" : "policy", p, tps);
      }
      PartRow pr{pn + (kk ? " k3" : " policy"), plain_ms, s.verify_us / R / 1000.0, s.commit_us[0] / R / 1000.0, s.propose_us[0] / R / 1000.0, (s.decide_us + s.deliver_us + s.commit_us[2]) / R / 1000.0, R, double(s.tokens), 0, s.total_us / R / 1000.0};
      rows_out.push_back(pr);
      std::printf("      loop outside verify: %.1f us per emitted token\n", loop_us);
    }
  }
  // chain depth fit: propose wall per round at depth 1..4 (code prompt, fixed depth, no gate): intercept + slope per step
  double fit_c0 = 0, fit_c1 = 0, commit_mean_us = 0;
  {
    std::vector<double> xs, ys, cs;
    for (int d = 1; d <= 4; ++d) {
      rig.loop->options().draft = "mtp";
      rig.loop->options().fixed_k = d;
      rig.mtp->set_gate(false);
      RunOut o = run_rounds(rig, code, sampling_of(false), 160, 1 << 20);
      const double R = double(std::max<uint64_t>(o.st.rounds, 1));
      xs.push_back(d); ys.push_back(o.st.propose_us[0] / R); cs.push_back(o.st.commit_us[0] / R);
      std::printf("depth %d: propose %.1f us/round, mtp commit %.1f us/round, %llu rounds\n", d, ys.back(), cs.back(), (unsigned long long)o.st.rounds);
    }
    rig.mtp->set_gate(true);
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (size_t i = 0; i < xs.size(); ++i) { sx += xs[i]; sy += ys[i]; sxx += xs[i] * xs[i]; sxy += xs[i] * ys[i]; }
    const double n = double(xs.size());
    fit_c1 = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    fit_c0 = (sy - fit_c1 * sx) / n;
    for (double c : cs) commit_mean_us += c / n;
    std::printf("chain fit: %.1f us fixed + %.1f us per step; catch-up round %.1f us\n", fit_c0, fit_c1, commit_mean_us);
  }
  // long context: plain step and chain / catch-up past 2,051 cells (band 2-16K)
  double plain_b1_ms = plain_ms_code;
  {
    std::vector<int32_t> long_prompt;
    while (long_prompt.size() < 2200) long_prompt.insert(long_prompt.end(), code.begin(), code.end());
    long_prompt.resize(2200);
    rig.loop->options().draft = "none";
    rig.loop->options().fixed_k = 0;
    RunOut op = run_rounds(rig, long_prompt, sampling_of(false), 100, 1 << 20);
    plain_b1_ms = op.st.verify_us / double(std::max<uint64_t>(op.st.rounds, 1)) / 1000.0;
    rig.loop->options().draft = "mtp";
    rig.loop->options().fixed_k = 3;
    rig.mtp->reset_timing();
    RunOut o = run_rounds(rig, long_prompt, sampling_of(false), 120, 1 << 20);
    const RoundStats& s = o.st;
    const double R = double(std::max<uint64_t>(s.rounds, 1));
    std::printf("long (2,200-token prompt, sparse plans): plain step %.3f ms; mtp k=3 rounds %llu tok/round %.2f verify %.0f us/round, mtp commit %.1f, propose %.1f us/round\n", plain_b1_ms,
                (unsigned long long)s.rounds, s.tokens_per_round(), s.verify_us / R, s.commit_us[0] / R, s.propose_us[0] / R);
    json += strf(",\n\"plain_ms_band1\": %.4f,\n\"long_verify_us_per_round\": %.1f,\n\"long_mtp_commit_us\": %.1f,\n\"long_mtp_propose_us\": %.1f", plain_b1_ms, s.verify_us / R, s.commit_us[0] / R, s.propose_us[0] / R);
  }
  json += strf(",\n\"mtp_chain_fixed_us\": %.2f,\n\"mtp_chain_step_us\": %.2f,\n\"mtp_commit_us\": %.2f,\n\"plain_ms_band0\": %.4f", fit_c0, fit_c1, commit_mean_us, plain_ms_code);
  json += "\n}\n";
  rig.loop->options().fixed_k = 0;
  rig.loop->options().mtp_depth = 0;
  // the CostTable the policy and the replay read: window model with the measured plain step; MTP draft parts measured (catch-up of ~3 rows, per chain step)
  RoundOptions ro;
  ro.measured = false;   // this writes the MODEL (measured plain step + per-row cost); the measured window table is tools/window/cost_table.py's
  ro.plain_ms = plain_us_code / 1000.0;
  ro.per_row_ms = row_ms;
  ro.mtp_catchup_ms = (commit_mean_us + fit_c0) / 1000.0;   // the catch-up of the committed rows plus the fixed part of the chain (first step's extra)
  ro.mtp_step_ms = fit_c1 / 1000.0;
  for (int b = 1; b < 4; ++b) ro.band_extra_ms[b] = std::max(0.0, plain_b1_ms - plain_ms_code);
  if (!out_path.empty()) {
    std::ofstream(out_path + ".parts.json") << json;
    std::ofstream(out_path) << make_window_cost_table(ro).to_json() << "\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mode = "basic", prompt = "both", out, draft_mode = "all";
  int ntok = 700;
  uint32_t kv = 4096;
  double row_ms = 0.75;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) fail("missing value after %s", a.c_str());
      return argv[++i];
    };
    if (a == "--kinds") {
      g_kinds.clear();
      const std::string v = next();
      for (char ch : v) if (ch >= '0' && ch <= '4') g_kinds.push_back(ch - '0');
    } else if (a == "--mode") mode = next();
    else if (a == "--prompt") prompt = next();
    else if (a == "--tokens") ntok = std::atoi(next().c_str());
    else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(next().c_str()));
    else if (a == "--row-ms") row_ms = std::atof(next().c_str());
    else if (a == "--out") out = next();
    else if (a == "--draft") draft_mode = next();
    else if (a == "--rule") setenv("RUE_DRAFT_RULE", next().c_str(), 1);
    else if (a == "--window-rows") g_window_rows = std::atoi(next().c_str());
    else fail("usage: rue-roundtest --mode basic|stops|engine|acc|cost [--prompt code|think|both] [--tokens N] [--kv CELLS] [--row-ms X] [--out FILE] [--draft MODE] [--rule RULE] [--window-rows N]");
  }
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("rue-roundtest: RUE_MODEL / RUE_NGRAM not set, skipped\n");
      return 77;
    }
    int rc = 0;
    if (mode == "engine") {
      rc = mode_engine(kv > 4096 ? kv : 4096, draft_mode);
    } else {
      Rig rig(kv);
      if (mode == "basic") rc = mode_basic(rig, prompt, ntok);
      else if (mode == "stops") rc = mode_stops(rig);
      else if (mode == "acc") rc = mode_acc(rig, ntok, out);
      else if (mode == "cost") rc = mode_cost(rig, ntok, row_ms, out);
      else fail("unknown mode %s", mode.c_str());
    }
    std::printf("%s (%d checks failed)\n", rc || g_fail ? "FAILED" : "PASSED", g_fail);
    return rc || g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-roundtest: %s\n", e.what());
    return 2;
  }
}
