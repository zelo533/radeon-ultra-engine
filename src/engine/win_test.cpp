// rue-wintest: the exactness and cost tool of the verification window (src/engine/window_verify.hpp, docs/DESIGN-windows.md section 6).
//
//   rue-wintest --mode cases     (a) the 35 accept cases: W = 2..8, n_acc = 0..W-1, drafts made from the plain greedy continuation; window, then 8 plain steps; logits of every committed row and of the 8
//                                    following steps, and a hash of the whole sequence state (recurrent state after the flush, rings, K / V cells, pooled keys) against the all-plain run;
//                                    BOTH forms: the logits form (full head, all logits bit-compared) and the production form (fused head, accept walk on the card)
//   rue-wintest --mode chain     (b) chained windows with random draft patterns (acceptance 0.3 .. 0.95, garbage drafts) for N tokens on a campaign prompt, greedy or keyed-sampled:
//                                    the token stream and the final state equal plain decode  (--prompt code|think|bench --tokens N [--temp T --seed S])
//   rue-wintest --mode cross     (c) logits-form windows across position 2,051 (--p0 2030) or at --p0 8000 (long context: --kv 8448): committed rows' logits against plain steps
//   rue-wintest --mode features  (d) the row features (r_final, taps) of committed rows against the parity executor's plain step
//                                    --wmin 9 --wmax 16: the wide windows (every accept count, or --sparse-nacc: 0, 1, W/2, W-2, W-1); --at P: the windows start at position P of a long context
//                                    (2,030 / 2,040 = windows cut at 2,051, 2,051 = the first sparse window, 8,000); a K-list head is served only up to 8 rows (WindowVerifier::kKlistRows)
//   rue-wintest --mode cost      cost of verify(W), W = 1..16 (--wmin / --wmax), at --ctx positions (all drafts accepted and none accepted), JSON in the policy's cost-table format (--json FILE)
//   rue-wintest --mode profile   stage-group profile of a pass of width W = 1..16
//   rue-wintest --mode warm      start-up: plans and pipelines of every width up to --wmax, time and workspace bytes
// Exit code 0 only when every check passed. Everything needs the card (label gpu;model).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>

#include <execinfo.h>
#include <unistd.h>

#include <csignal>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/verify_seq.hpp"
#include "engine/window_verify.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

const char* kBenchText =
    "The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. Neil Armstrong and Buzz Aldrin spent about two and a half hours "
    "outside the lunar module while Michael Collins orbited above. In C++, a vector stores its elements contiguously, so iterating over it is fast. "
    "Photosynthesis converts light energy into chemical energy stored in glucose. The capital of France is Paris, and the river Seine flows through";

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<uint32_t> json_ids(const std::string& js, const char* key) {
  const size_t k = js.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("no key %s", key);
  const size_t a = js.find('[', k), b = js.find(']', a);
  std::vector<uint32_t> v;
  for (size_t i = a + 1; i < b;) {
    if (js[i] >= '0' && js[i] <= '9') {
      uint32_t x = 0;
      while (i < b && js[i] >= '0' && js[i] <= '9') x = x * 10 + (js[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}

std::string data_dir() {
  const std::string src = env_str("RUE_SRC");
  return (src.empty() ? std::string("src/engine/data") : src + "/src/engine/data");
}

struct Prompt {
  std::string name;
  std::vector<uint32_t> ids;       // the prompt
  std::vector<uint32_t> extra;     // generated ids of the file (long contexts)
};

Prompt load_prompt(const std::string& name, GpuCore& core) {
  Prompt p;
  p.name = name;
  if (name == "bench") {
    tok::Tokenizer tk = tok::Tokenizer::load(core.weights_file());
    for (int32_t t : tk.encode(kBenchText, false)) p.ids.push_back(static_cast<uint32_t>(t));
    return p;
  }
  const std::string js = slurp(data_dir() + "/mtp_" + name + "_gen.json");
  p.ids = json_ids(js, "prompt_ids");
  p.extra = json_ids(js, "generated_ids");
  return p;
}

// ---- hashing of the whole sequence state (small range, K / V cells and pooled keys below `pos`) --------------------------------------------------------
struct StateHash {
  std::vector<std::pair<std::string, uint64_t>> parts;
  bool operator==(const StateHash& o) const { return parts == o.parts; }
};

uint64_t fnv(const uint8_t* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
  size_t nw = n / 8;
  for (size_t i = 0; i < nw; ++i) h = (h ^ w[i]) * 1099511628211ull;
  for (size_t i = nw * 8; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

StateHash hash_state(GpuCore& core, uint32_t pos) {
  SeqState& seq = core.seq();
  StateHash sh;
  std::vector<uint8_t> buf;
  auto part = [&](const std::string& name, const vk::Allocation& a, uint64_t off, uint64_t bytes) {
    buf.resize(static_cast<size_t>(bytes));
    a.download(buf.data(), buf.size(), static_cast<size_t>(off));
    sh.parts.push_back({name, fnv(buf.data(), buf.size())});
  };
  const uint64_t sbytes = uint64_t(dims::gdn_heads) * dims::gdn_head_dim * dims::gdn_head_dim * 4;
  for (uint32_t l = 0; l < dims::n_gdn; ++l) part(strf("gdn_state.%u", l), seq.gdn_state, l * sbytes, sbytes);
  const uint64_t cbytes = uint64_t(dims::gdn_conv_ring) * dims::gdn_channels * 4;
  for (uint32_t l = 0; l < dims::n_gdn; ++l) part(strf("gdn_conv.%u", l), seq.gdn_conv, l * cbytes, cbytes);
  part("ple_conv", seq.ple_conv, 0, seq.ple_conv.size);
  part("idx_raw", seq.idx_raw, 0, seq.idx_raw.size);
  const uint64_t nblocks = seq.config().kv_cells / 4;
  for (uint32_t l = 0; l < dims::n_attn; ++l) {
    if (seq.config().kv.compressed()) {   // a compressed cache: the stored words of the cells [0, pos) (values and scales), neighbours in the last block excluded
      for (int kv = 0; kv < 2; ++kv) {
        const std::vector<uint8_t> raw = kv_read_raw(kv ? seq.kv_v[l] : seq.kv_k[l], kv ? seq.config().kv.v : seq.config().kv.k, 0, pos);
        sh.parts.push_back({strf(kv ? "kv_v.%u" : "kv_k.%u", l), fnv(raw.data(), raw.size())});
      }
    } else {
      part(strf("kv_k.%u", l), seq.kv_k[l], 0, uint64_t(pos) * 1024);
      part(strf("kv_v.%u", l), seq.kv_v[l], 0, uint64_t(pos) * 1024);
    }
    part(strf("pooled.%u", l), seq.pooled_keys, l * nblocks * 256, uint64_t(pos / 4) * 256);
  }
  return sh;
}

std::string diff_hash(const StateHash& a, const StateHash& b) {
  std::string s;
  for (size_t i = 0; i < a.parts.size() && i < b.parts.size(); ++i)
    if (a.parts[i] != b.parts[i]) s += " " + a.parts[i].first;
  return s.empty() ? "(none)" : s;
}

uint32_t argmax(const float* l) {
  uint32_t b = 0;
  for (uint32_t i = 1; i < dims::vocab; ++i)
    if (l[i] > l[b]) b = i;
  return b;
}

SamplingParams greedy_params() { return SamplingParams{}; }
SamplingParams sampled_params(float t, uint64_t seed) {
  SamplingParams s;
  s.temperature = t;
  s.seed = seed;
  s.top_k = 0;
  s.top_p = 1.0f;
  return s;
}
// the command line's sampling: --temp --seed --top-k --top-p --pres --freq --rep
struct CliSampling { double temp = 0; uint64_t seed = 1; int top_k = 0; double top_p = 1.0, pres = 0, freq = 0, rep = 1.0; };
SamplingParams cli_params(const CliSampling& c) {
  SamplingParams s;
  s.temperature = static_cast<float>(c.temp);
  s.seed = c.seed;
  s.top_k = c.top_k;
  s.top_p = static_cast<float>(c.top_p);
  s.presence_penalty = static_cast<float>(c.pres);
  s.frequency_penalty = static_cast<float>(c.freq);
  s.repetition_penalty = static_cast<float>(c.rep);
  return s;
}

struct Rig {
  GpuCore core;
  std::unique_ptr<WindowVerifier> wv;
  explicit Rig(const GpuCoreOptions& o) : core(o) {}
  unsigned rec_threads = 1;
  double split_us = 0;
  uint32_t max_width = 8;
  uint32_t chain_wlo = 1, chain_whi = 8;   // widths of the windows of mode chain (uniform)
  void make_verifier(bool logits) {
    wv.reset();
    WindowOptions wo;
    wo.max_width = max_width;
    wo.logits = logits;
    wo.split_us = split_us;
    wo.record_threads = rec_threads;
    wv = std::make_unique<WindowVerifier>(core, wo);
  }
  // new sequence holding prompt[0 .. n-2]; the last prompt token is the anchor of the first window
  void start(const std::vector<uint32_t>& ids) {
    wv->reset();
    core.reset_state();
    for (size_t i = 0; i + 1 < ids.size(); ++i) core.step(ids[i], HeadMode::None);
  }
};

int g_failed = 0;
void check(bool ok, const std::string& what) {
  if (!ok) {
    ++g_failed;
    std::printf("  FAIL: %s\n", what.c_str());
    std::fflush(stdout);
  }
}

// A context of n tokens made of the two campaign prompts and their generated text, repeated.
std::vector<uint32_t> long_context(GpuCore& core, uint32_t n) {
  Prompt code = load_prompt("code", core), think = load_prompt("think", core);
  std::vector<uint32_t> ctx;
  while (ctx.size() < n) {
    for (const Prompt* q : {&code, &think}) {
      ctx.insert(ctx.end(), q->ids.begin(), q->ids.end());
      ctx.insert(ctx.end(), q->extra.begin(), q->extra.end());
    }
  }
  ctx.resize(n);
  return ctx;
}

// ---- (a) the 35 accept cases -----------------------------------------------------------------------------------------------------------------------
int mode_cases(Rig& rig, const Prompt& pr, bool production, const SamplingParams& sp = SamplingParams{}, uint32_t wlo = 2, uint32_t whi = 8, bool sparse_nacc = false) {
  GpuCore& core = rig.core;
  rig.make_verifier(!production);
  WindowVerifier& wv = *rig.wv;
  const uint32_t K = std::max<uint32_t>(16, whi + std::max<uint32_t>(8, whi - 1) + 1);   // the plain continuation: the widest window + the plain steps after it
  rig.start(pr.ids);
  const uint32_t anchor = pr.ids.back();
  const uint32_t p0 = core.seq().pos;
  Snapshot snap;
  core.seq().snapshot(snap);
  // the all-plain run: tokens, logits and state hashes after k steps
  std::vector<uint32_t> tok(K);
  std::vector<std::vector<float>> lg(K);
  std::vector<StateHash> hs(K + 1);
  hs[0] = hash_state(core, p0);
  uint32_t feed = anchor;
  // the sampled forms: the plain token is the CPU twin's token on the exact logits (rue::ksample, with the counts of the tokens so far); the greedy form: the argmax
  const HeadChoice hc = choose_head(sp);
  const bool kmode = production && hc.path == HeadChoice::Path::GumbelK;
  std::vector<float> tokv(K, 0.0f);
  std::vector<uint32_t> cnt(dims::vocab, 0);
  rue::ksample::Params kp;
  kp.inv_t = sp.temperature > 0 ? 1.0f / sp.temperature : 1.0f; kp.top_k = static_cast<uint32_t>(std::max(sp.top_k, 0)); kp.top_p = sp.top_p;
  kp.rep = sp.repetition_penalty; kp.freq = sp.frequency_penalty; kp.pres = sp.presence_penalty;
  for (uint32_t k = 0; k < K; ++k) {
    StepResult r = core.step(feed, HeadMode::Logits);
    lg[k] = core.read_logits();
    if (kmode) {
      const auto tw = rue::ksample::keyed_token(lg[k].data(), dims::vocab, kp.penalties() ? cnt.data() : nullptr, kp, sp.seed, p0 + k + 1);
      tok[k] = tw.token; tokv[k] = tw.v;
      ++cnt[tok[k]];
    } else {
      tok[k] = argmax(lg[k].data());
      check(tok[k] == r.token, strf("plain step %u: head_final token %u != argmax %u", k, r.token, tok[k]));
      tokv[k] = lg[k][tok[k]];
    }
    hs[k + 1] = hash_state(core, p0 + k + 1);
    feed = tok[k];
  }
  std::printf("[cases %s] prompt %s (%zu tokens, p0 = %u); plain continuation:", production ? "production head" : "logits form", pr.name.c_str(), pr.ids.size(), p0);
  for (uint32_t k = 0; k < 8; ++k) std::printf(" %u", tok[k]);
  std::printf("\n");
  std::mt19937_64 rng(12345);
  int cases = 0, ok_cases = 0, skipped = 0;
  for (uint32_t W = wlo; W <= whi; ++W) {
    for (uint32_t nacc = 0; nacc < W; ++nacc) {
      // sparse_nacc (wide windows): the accept counts that exercise every distinct situation: none, one, a middle, the last but one, all
      if (sparse_nacc && !(nacc == 0 || nacc == 1 || nacc == W / 2 || nacc + 2 == W || nacc + 1 == W)) continue;
      const int before = g_failed;
      if (W > wv.max_rows_for(kmode ? sp : greedy_params())) {   // cut by the dense / sparse boundary, or a K-list head (8 rows)
        ++skipped;
        break;
      }
      core.seq().restore(snap);
      wv.reset();
      core.pen_reset();
      std::vector<uint32_t> rows(W);
      rows[0] = anchor;
      for (uint32_t r = 0; r + 1 < W; ++r) {
        if (r < nacc) rows[r + 1] = tok[r];                                   // the draft equals the model's token after row r
        else if (r == nacc) rows[r + 1] = (tok[r] + 1 + rng() % 1000) % dims::vocab;   // the first wrong draft
        else rows[r + 1] = static_cast<uint32_t>(rng() % dims::vocab);          // garbage
      }
      VerifyResult res = wv.verify(rows, kmode || sp.temperature > 0 ? sp : greedy_params());
      const std::string tag = strf("W=%u n_acc=%u", W, nacc);
      check(res.committed == nacc + 1, tag + strf(": committed %u, expected %u", res.committed, nacc + 1));
      for (uint32_t r = 0; r < std::min<uint32_t>(res.committed, nacc + 1); ++r) check(res.tokens[r] == tok[r], tag + strf(": row %u token %u != plain %u", r, res.tokens[r], tok[r]));
      if (!production) {
        std::vector<float> wl = wv.logits();
        for (uint32_t r = 0; r <= nacc && r < W; ++r) {
          const bool same = std::memcmp(wl.data() + size_t(r) * dims::vocab, lg[r].data(), dims::vocab * 4) == 0;
          if (!same) {
            uint32_t nd = 0, first = 0;
            for (uint32_t i = 0; i < dims::vocab; ++i)
              if (std::memcmp(&wl[size_t(r) * dims::vocab + i], &lg[r][i], 4) != 0) {
                if (!nd) first = i;
                ++nd;
              }
            check(false, tag + strf(": logits of row %u differ in %u of %u words (first id %u: %.9g vs %.9g)", r, nd, dims::vocab, first, wl[size_t(r) * dims::vocab + first], lg[r][first]));
          }
        }
      } else {
        // the winning logit of every committed row: the fused head returns the exact logit of its token
        volatile const uint32_t* a = core.result_buffer().as<volatile uint32_t>(WindowVerifier::accept_offset());
        for (uint32_t r = 0; r <= nacc; ++r) {
          float want = tokv[r], got;
          uint32_t bits = a[2 + W + r];
          std::memcpy(&got, &bits, 4);
          check(std::memcmp(&want, &got, 4) == 0, tag + strf(": row %u logit %.9g vs plain %.9g", r, got, want));
        }
      }
      // plain steps after the window (the first one flushes the recurrent state): 8, and at least as many as it takes to rewrite the ring slots of the rejected rows (a window wider than
      // m + 8 leaves rows of a rejected suffix in slots that nobody reads, the state hash covers them)
      const uint32_t m = nacc + 1;
      const uint32_t nplain = std::max<uint32_t>(8, W - m);
      for (uint32_t j = 0; j < nplain; ++j) {
        const uint32_t k = m + j;
        core.step(tok[k - 1], HeadMode::Logits);
        std::vector<float> l = core.read_logits();
        if (std::memcmp(l.data(), lg[k].data(), dims::vocab * 4) != 0) {
          uint32_t nd = 0;
          for (uint32_t i = 0; i < dims::vocab; ++i) nd += std::memcmp(&l[i], &lg[k][i], 4) != 0;
          check(false, tag + strf(": plain step %u after the window: logits differ in %u words", j, nd));
        }
      }
      StateHash h = hash_state(core, p0 + m + nplain);
      check(h == hs[m + nplain], tag + strf(": sequence state differs after the window + %u plain steps in:", nplain) + diff_hash(h, hs[m + nplain]));
      ++cases;
      if (g_failed == before) ++ok_cases;
    }
  }
  std::printf("[cases %s] %d of %d cases bit-identical%s\n", production ? "production head" : "logits form", ok_cases, cases, skipped ? strf(" (%d widths not run: above the rows the verifier serves at p0 = %u for this sampling)", skipped, p0).c_str() : "");
  if (kmode) check(wv.max_rows_for(sp) <= WindowVerifier::kKlistRows, "the K-list head is offered windows of more than 8 rows");
  return 0;
}

// ---- (b) chained windows with random draft patterns ----------------------------------------------------------------------------------------------------
bool g_twin_check = false;   // --twin: the plain stream of a K-list setting is also compared with the CPU twin on the exact logits of every position
int mode_chain(Rig& rig, const Prompt& pr, uint32_t ntok, const SamplingParams& sp, uint64_t pat_seed, bool logits_form) {
  GpuCore& core = rig.core;
  rig.make_verifier(logits_form);
  WindowVerifier& wv = *rig.wv;
  rig.start(pr.ids);
  const uint32_t anchor = pr.ids.back();
  const uint32_t p0 = core.seq().pos;
  // the all-plain stream (production head: greedy or keyed Gumbel)
  HeadSampling hs = window_sampling(sp);
  core.set_sampling(hs);
  const HeadChoice hc = choose_head(sp);
  Snapshot snap;
  core.seq().snapshot(snap);
  std::vector<uint32_t> ref(ntok);
  double t0 = now_s();
  uint32_t feed = anchor;
  core.pen_reset();
  for (uint32_t i = 0; i < ntok; ++i) {
    ref[i] = plain_token(core, feed, hc);
    feed = ref[i];
  }
  core.pen_reset();
  const double plain_s = now_s() - t0;
  if (g_twin_check && hc.path == HeadChoice::Path::GumbelK) {
    // the same positions teacher-forced with exact logits: the twin's token at every position must be the card's token (the state at the end equals the plain run's)
    core.seq().restore(snap);
    ksample::Params kp;
    kp.inv_t = 1.0f / sp.temperature; kp.top_k = static_cast<uint32_t>(sp.top_k); kp.top_p = sp.top_p;
    kp.rep = sp.repetition_penalty; kp.freq = sp.frequency_penalty; kp.pres = sp.presence_penalty;
    std::vector<uint32_t> cnt(dims::vocab, 0);
    uint32_t bad = 0;
    uint32_t fd = anchor;
    for (uint32_t i = 0; i < ntok; ++i) {
      core.step(fd, HeadMode::Logits);
      const std::vector<float> lg = core.read_logits();
      const uint32_t tw = ksample::keyed_token(lg.data(), dims::vocab, kp.penalties() ? cnt.data() : nullptr, kp, sp.seed, p0 + i + 1).token;
      if (tw != ref[i] && ++bad <= 3) std::printf("  TWIN DIFFERENCE at stream position %u: twin %u, card %u\n", i, tw, ref[i]);
      ++cnt[ref[i]];
      fd = ref[i];
    }
    check(bad == 0, strf("the plain K-list stream differs from the CPU twin at %u of %u positions", bad, ntok));
    std::printf("[chain %s twin] the plain card stream equals the CPU twin on the exact logits at %u of %u positions\n", pr.name.c_str(), ntok - bad, ntok);
  }
  StateHash href = hash_state(core, p0 + ntok);
  // the window chain
  core.seq().restore(snap);
  wv.reset();
  std::mt19937_64 rng(pat_seed);
  const double alphas[] = {0.3, 0.5, 0.7, 0.9, 0.95, 0.0, 1.0};
  uint32_t windows = 0, emitted = 0, firstbad = 0xFFFFFFFF;
  std::map<uint32_t, uint32_t> wcount;
  double alpha = 0.7, gpu_sum = 0, wall_sum = 0;
  t0 = now_s();
  while (core.seq().pos < p0 + ntok) {
    const uint32_t p = core.seq().pos;
    if (windows % 25 == 0) alpha = alphas[rng() % 7];
    uint32_t W = std::min<uint32_t>(rig.chain_wlo + rng() % (rig.chain_whi - rig.chain_wlo + 1), wv.max_rows_for(sp));
    W = std::min<uint32_t>(W, p0 + ntok - p);
    std::vector<uint32_t> rows(W);
    rows[0] = p == p0 ? anchor : ref[p - p0 - 1];
    for (uint32_t r = 1; r < W; ++r) {
      const bool good = (rng() % 1000) < alpha * 1000;
      const uint32_t idx = p + r - 1 - p0;                                  // the model's token after row r - 1
      rows[r] = good ? ref[idx] : static_cast<uint32_t>(rng() % dims::vocab);
    }
    VerifyResult res = wv.verify(rows, sp);
    ++windows;
    ++wcount[W];
    gpu_sum += res.gpu_us;
    wall_sum += res.wall_us;
    for (uint32_t r = 0; r < res.committed; ++r) {
      const uint32_t idx = p + r - p0;
      emitted++;
      if (res.tokens[r] != ref[idx] && firstbad == 0xFFFFFFFF) {
        firstbad = p + r;
        std::printf("  FIRST DIFFERENCE at position %u (token after row %u of the window at p = %u, W = %u, committed %u): window %u, plain %u; rows:", p + r, r, p, W, res.committed, res.tokens[r], ref[idx]);
        for (uint32_t x : rows) std::printf(" %u", x);
        std::printf("\n");
      }
    }
    if (firstbad != 0xFFFFFFFF) break;
  }
  const double win_s = now_s() - t0;
  wv.flush();
  bool state_ok = true;
  if (firstbad == 0xFFFFFFFF) {
    StateHash h = hash_state(core, p0 + ntok);
    state_ok = h == href;
    if (!state_ok) std::printf("  state differs from the plain run in:%s\n", diff_hash(h, href).c_str());
  }
  std::printf("[chain %s %s %s] %u tokens in %u windows (%.2f tokens per window; widths:", pr.name.c_str(), logits_form ? "logits-form" : "production", sp.temperature > 0 ? "keyed-sampled" : "greedy", emitted, windows,
              double(emitted) / std::max(windows, 1u));
  for (auto& kv : wcount) std::printf(" %u:%u", kv.first, kv.second);
  std::printf(") plain %.2f s (%.1f tok/s), windows %.2f s (%.1f tok/s with garbage and true drafts mixed, mean GPU %.2f ms, wall %.2f ms)\n", plain_s, ntok / plain_s, win_s, ntok / win_s, gpu_sum / windows / 1e3,
              wall_sum / windows / 1e3);
  check(firstbad == 0xFFFFFFFF, "token stream differs from plain decode");
  check(state_ok, "final sequence state differs from the plain run");
  if (firstbad == 0xFFFFFFFF && state_ok) std::printf("  token stream and final state IDENTICAL to plain decode over %u tokens\n", ntok);
  core.set_sampling(HeadSampling{});
  return 0;
}

// ---- (c) windows across position 2,051 / at long context, logits form, every committed row against the plain step ---------------------------------------------
int mode_cross(Rig& rig, uint32_t p0, uint32_t ntok, uint64_t seed) {
  GpuCore& core = rig.core;
  std::vector<uint32_t> ctx = long_context(core, p0 + 1);
  rig.make_verifier(true);
  WindowVerifier& wv = *rig.wv;
  double t0 = now_s();
  rig.start(ctx);
  std::printf("[cross] context of %u tokens read in %.1f s\n", p0, now_s() - t0);
  const uint32_t anchor = ctx.back();
  Snapshot snap;
  core.seq().snapshot(snap);
  std::vector<uint32_t> tok(ntok);
  std::vector<std::vector<float>> lg(ntok);
  uint32_t feed = anchor;
  for (uint32_t k = 0; k < ntok; ++k) {
    core.step(feed, HeadMode::Logits);
    lg[k] = core.read_logits();
    tok[k] = argmax(lg[k].data());
    feed = tok[k];
  }
  StateHash href = hash_state(core, p0 + ntok);
  core.seq().restore(snap);
  wv.reset();
  std::mt19937_64 rng(seed);
  uint32_t windows = 0, rows_checked = 0, cut = 0;
  while (core.seq().pos < p0 + ntok) {
    const uint32_t p = core.seq().pos;
    const uint32_t wlo = std::max<uint32_t>(2, rig.chain_wlo), whi = std::max(wlo, rig.chain_whi);   // widths of the windows: 2..8, or --chain-wlo / --chain-whi
    uint32_t W = std::min<uint32_t>(wlo + rng() % (whi - wlo + 1), wv.max_rows());
    if (W < wlo + rng() % (whi - wlo + 1) && W < whi && p < 2051 && p + whi > 2051) ++cut;   // the width was cut by the dense / sparse boundary
    W = std::min<uint32_t>(W, p0 + ntok - p);
    std::vector<uint32_t> rows(W);
    rows[0] = p == p0 ? anchor : tok[p - p0 - 1];
    for (uint32_t r = 1; r < W; ++r) rows[r] = (rng() % 100) < 80 ? tok[p + r - 1 - p0] : static_cast<uint32_t>(rng() % dims::vocab);
    VerifyResult res = wv.verify(rows, greedy_params());
    std::vector<float> wl = wv.logits();
    for (uint32_t r = 0; r < res.committed; ++r) {
      const uint32_t idx = p + r - p0;
      const bool same = std::memcmp(wl.data() + size_t(r) * dims::vocab, lg[idx].data(), dims::vocab * 4) == 0;
      check(same, strf("position %u (row %u of the window at %u, W = %u): logits differ from the plain step", p + r, r, p, W));
      check(res.tokens[r] == tok[idx], strf("position %u: token %u != %u", p + r, res.tokens[r], tok[idx]));
      ++rows_checked;
    }
    ++windows;
  }
  wv.flush();
  StateHash h = hash_state(core, p0 + ntok);
  check(h == href, "final state differs from the plain run in:" + diff_hash(h, href));
  std::printf("[cross p0 = %u] %u windows, %u committed rows' logits compared bit for bit with the plain steps%s\n", p0, windows, rows_checked, g_failed ? "  (FAILURES)" : "  all identical, final state identical");
  return 0;
}

// ---- (d) features ----------------------------------------------------------------------------------------------------------------------------------
int mode_features(Rig& rig, const Prompt& pr) {
  GpuCore& core = rig.core;
  rig.make_verifier(false);
  WindowVerifier& wv = *rig.wv;
  rig.start(pr.ids);
  const uint32_t anchor = pr.ids.back(), p0 = core.seq().pos;
  Snapshot snap;
  core.seq().snapshot(snap);
  const uint32_t N = 8;
  // plain steps through the parity executor (one command buffer per stage, every buffer its own slot): R2 after block 39 and x of the attention read of the tapped blocks
  std::vector<uint32_t> tok(N);
  std::vector<std::vector<float>> rf(N), tp(N);
  {
    uint32_t feed = anchor;
    for (uint32_t k = 0; k < N; ++k) {
      DecodeExec& e = core.parity_exec(false, HeadMode::Greedy, false);
      core.write_step_row(feed);
      core.set_position(e, core.seq().pos);
      auto run = [&](int a, int b) {
        auto recs = e.ex->recorders(static_cast<size_t>(a), static_cast<size_t>(b));
        core.submitter().submit(recs, 0);
        core.submitter().wait_poll(0);
      };
      auto rd = [&](const char* name, size_t n) {
        std::vector<uint8_t> raw = e.ws->read(name);
        std::vector<float> v(n);
        std::memcpy(v.data(), raw.data(), n * 4);
        return v;
      };
      const int total = static_cast<int>(e.ex->stage_count());
      int done = 0;
      const int taps[5] = {20, 24, 28, 32, 36};
      for (int t = 0; t < 5; ++t) {
        int s = e.dp->stage_index(strf("L%d.hc_attn.up", taps[t]));   // the three-stage read ends in .up; the one-dispatch read (hc_read) is the single stage .norm
        if (s < 0) s = e.dp->stage_index(strf("L%d.hc_attn.norm", taps[t]));
        check(s >= 0, "features: no hyper-connection read stage found");
        run(done, s);
        done = s + 1;
        std::vector<float> x = rd("x", 2048);
        tp[k].insert(tp[k].end(), x.begin(), x.end());
      }
      run(done, total - 1);
      rf[k] = rd("R2", 8192);
      volatile const uint32_t* w = core.result_buffer().as<volatile uint32_t>();
      tok[k] = w[0];
      ++core.seq().pos;
      feed = tok[k];
    }
  }
  core.seq().restore(snap);
  wv.reset();
  std::vector<uint32_t> rows(N);
  rows[0] = anchor;
  for (uint32_t r = 1; r < N; ++r) rows[r] = tok[r - 1];
  VerifyResult res = wv.verify(rows, greedy_params());
  check(res.committed == N, strf("features: %u of %u rows committed", res.committed, N));
  RowFeatures f = wv.features();
  check(f.r_final != 0 && f.taps != 0, "features: no addresses");
  std::vector<float> wr(size_t(N) * 8192), wt(size_t(N) * 5 * 2048);
  core.seq().rfinal_ring.download(wr.data(), wr.size() * 4);
  core.seq().tap_ring.download(wt.data(), wt.size() * 4);
  int bad = 0;
  for (uint32_t r = 0; r < std::min(res.committed, N); ++r) {
    const bool a = std::memcmp(wr.data() + size_t(r) * 8192, rf[r].data(), 8192 * 4) == 0;
    const bool b = std::memcmp(wt.data() + size_t(r) * 10240, tp[r].data(), 10240 * 4) == 0;
    check(a, strf("features: r_final of row %u differs from the plain step", r));
    check(b, strf("features: taps of row %u differ from the plain step", r));
    bad += !a + !b;
  }
  std::printf("[features] %u rows: r_final and taps %s\n", N, bad ? "DIFFER" : "bit-identical to the plain steps (parity executor)");
  // the sequential verifier (plain steps; the feature stages of the plain plan write the SAME rings by slot): rows 0..N-1 give the same r_final and taps as the window's columns
  core.seq().restore(snap);
  wv.reset();
  {
    SequentialVerifier sv(core);
    VerifyResult rs = sv.verify(rows, greedy_params());
    check(rs.committed == N, strf("features: the sequential verifier committed %u of %u rows", rs.committed, N));
    RowFeatures fs = sv.features();
    check(fs.r_final == core.seq().rfinal_ring.address && fs.taps == core.seq().tap_ring.address && fs.taps_stride == 5 * 2048 * 4, "features: the sequential verifier reports the rings");
    std::vector<float> sr(size_t(N) * 8192), st(size_t(N) * 5 * 2048);
    core.seq().rfinal_ring.download(sr.data(), sr.size() * 4);
    core.seq().tap_ring.download(st.data(), st.size() * 4);
    int bad2 = 0;
    for (uint32_t r = 0; r < std::min(rs.committed, N); ++r) {
      const bool a = std::memcmp(sr.data() + size_t(r) * 8192, wr.data() + size_t(r) * 8192, 8192 * 4) == 0;
      const bool b = std::memcmp(st.data() + size_t(r) * 10240, wt.data() + size_t(r) * 10240, 10240 * 4) == 0;
      check(a, strf("features: r_final of row %u (sequential verifier) differs from the window's", r));
      check(b, strf("features: taps of row %u (sequential verifier) differ from the window's", r));
      bad2 += !a + !b;
    }
    std::printf("[features] sequential verifier, %u rows: r_final and taps %s\n", N, bad2 ? "DIFFER from the window's" : "bit-identical to the window's (same rings, slot = row)");
  }
  return 0;
}

// ---- cost ------------------------------------------------------------------------------------------------------------------------------------------
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : v[v.size() / 2];
}

struct CostRow {
  double gpu_all = 0, wall_all = 0, rec_all = 0, wr_all = 0, sub_all = 0, gpu_none = 0, wall_none = 0;
};

std::vector<CostRow> cost_table(Rig& rig, const std::vector<uint32_t>& ctx, int reps, uint32_t wmin, uint32_t wmax, const SamplingParams& sp) {
  GpuCore& core = rig.core;
  rig.make_verifier(false);
  WindowVerifier& wv = *rig.wv;
  rig.start(ctx);
  const uint32_t anchor = ctx.back(), p0 = core.seq().pos;
  Snapshot snap;
  core.seq().snapshot(snap);
  // the plain continuation, long enough for 8 rows x (reps + 3) windows
  const uint32_t N = kMaxCols * (reps + 4) + kMaxCols;
  std::vector<uint32_t> ref(N);
  uint32_t feed = anchor;
  const HeadChoice hc = choose_head(sp);
  core.set_sampling(hc.hs);
  core.pen_reset();
  for (uint32_t i = 0; i < N; ++i) {
    ref[i] = plain_token(core, feed, hc);
    feed = ref[i];
  }
  core.pen_reset();
  std::vector<CostRow> out(kMaxCols + 1);
  std::mt19937_64 rng(7);
  for (uint32_t W = wmin; W <= wmax; ++W) {
    for (int mode = 0; mode < 2; ++mode) {   // 0: true drafts (all accepted), 1: garbage (m = 1)
      core.seq().restore(snap);
      wv.reset();
      core.pen_reset();
      std::vector<double> gpu, wall, rec, wr, sub;
      for (int i = 0; i < reps + 3; ++i) {
        const uint32_t p = core.seq().pos;
        std::vector<uint32_t> rows(W);
        rows[0] = p == p0 ? anchor : ref[p - p0 - 1];   // the anchor is always the true last token
        for (uint32_t r = 1; r < W; ++r) rows[r] = mode == 0 ? ref[p + r - 1 - p0] : static_cast<uint32_t>(rng() % dims::vocab);
        VerifyResult res = wv.verify(rows, sp);
        if (i >= 3) {
          gpu.push_back(res.gpu_us);
          wall.push_back(res.wall_us);
          rec.push_back(wv.last_timing().record_us);
          wr.push_back(wv.last_timing().write_us);
          sub.push_back(wv.last_timing().submit_us);
        }
        (void)res;
      }
      if (mode == 0) { out[W].gpu_all = median(gpu); out[W].wall_all = median(wall); out[W].rec_all = median(rec); out[W].wr_all = median(wr); out[W].sub_all = median(sub); }
      else { out[W].gpu_none = median(gpu); out[W].wall_none = median(wall); }
    }
    std::printf("  W=%u  all accepted: GPU %.0f us, wall %.0f us (rows %.0f, record %.0f, submit %.0f us) | none accepted (m = 1): GPU %.0f us, wall %.0f us\n", W, out[W].gpu_all, out[W].wall_all, out[W].wr_all, out[W].rec_all, out[W].sub_all, out[W].gpu_none, out[W].wall_none);
    std::fflush(stdout);
  }
  core.seq().restore(snap);
  wv.reset();
  return out;
}

}  // namespace

namespace {
void crash_backtrace(int sig) {   // RUE_BACKTRACE=1: where a crash happened (offsets for addr2line -e rue-wintest -f -C)
  void* fr[48];
  const int n = backtrace(fr, 48);
  const char msg[] = "\nrue-wintest: fatal signal, backtrace:\n";
  if (write(2, msg, sizeof msg - 1) < 0) {}
  backtrace_symbols_fd(fr, n, 2);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_BACKTRACE") == "1") {
      std::setvbuf(stdout, nullptr, _IOLBF, 0);
      for (int sig : {SIGSEGV, SIGFPE, SIGABRT, SIGBUS}) std::signal(sig, crash_backtrace);
    }
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    std::string mode = "cases", prompt = "bench", json_out;
    uint32_t kv = 4096, ntok = 2000, p0 = 2030, ctx = 800;
    double temp = 0, split_us = 0;
    uint64_t seed = 1;
    CliSampling cs;
    int reps = 24;
    uint32_t wmin = 1, wmax = 8;
    bool logits_form = false, sparse_nacc = false;
    int forms = 3;
    uint32_t at = 0;   // cases: the windows start at this position of a long context (0 = the prompt's end)
    uint32_t chain_wlo = 1, chain_whi = 8;
    unsigned rec_threads_arg = 1;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--mode") mode = val();
      else if (a == "--prompt") prompt = val();
      else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--tokens") ntok = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--p0") p0 = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--ctx") ctx = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--temp") { temp = std::atof(val().c_str()); cs.temp = temp; }
      else if (a == "--seed") { seed = static_cast<uint64_t>(std::atoll(val().c_str())); cs.seed = seed; }
      else if (a == "--twin") g_twin_check = true;
      else if (a == "--top-k") cs.top_k = std::atoi(val().c_str());
      else if (a == "--top-p") cs.top_p = std::atof(val().c_str());
      else if (a == "--pres") cs.pres = std::atof(val().c_str());
      else if (a == "--freq") cs.freq = std::atof(val().c_str());
      else if (a == "--rep") cs.rep = std::atof(val().c_str());
      else if (a == "--reps") reps = std::atoi(val().c_str());
      else if (a == "--wmin") wmin = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--wmax") wmax = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--json") json_out = val();
      else if (a == "--sparse-nacc") sparse_nacc = true;
      else if (a == "--chain-wlo") chain_wlo = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--chain-whi") chain_whi = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--at") at = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--forms") forms = std::atoi(val().c_str());   // cases: 1 = logits form, 2 = production head, 3 = both (default)
      else if (a == "--split-us") split_us = std::atof(val().c_str());
      else if (a == "--logits") logits_form = true;
      else if (a == "--rec-threads") rec_threads_arg = static_cast<unsigned>(std::atoi(val().c_str()));
      else fail("unknown argument %s", a.c_str());
    }
    GpuCoreOptions go;
    go.kv_cells = kv;
    go.verbose = false;
    go.features = mode == "features" || mode == "all";   // the plain plan's feature copies (the sequential verifier's rows) are compared with the window's in mode features
    Rig rig(go);
    rig.rec_threads = rec_threads_arg;
    rig.split_us = split_us;
    rig.max_width = std::max<uint32_t>(std::max<uint32_t>(8, wmax), chain_whi);
    rig.chain_wlo = chain_wlo;
    rig.chain_whi = chain_whi;
    std::printf("rue-wintest: %s, kv %u cells\n", rig.core.report().device.c_str(), kv);
    if (mode == "cases" || mode == "all") {
      Prompt pr = load_prompt(prompt, rig.core);
      if (at > 0) {
        pr.name = strf("long context at %u", at);
        pr.ids = long_context(rig.core, at + 1);
      }
      const uint32_t wlo = std::max<uint32_t>(2, wmin);   // widths above 8 (--wmin 9 --wmax 16 --sparse-nacc): the accept counts that differ in kind, not all of them
      if (forms & 2) mode_cases(rig, pr, true, cli_params(cs), wlo, wmax, sparse_nacc);
      if (forms & 1) mode_cases(rig, pr, false, SamplingParams{}, wlo, wmax, sparse_nacc);
    }
    if (mode == "features" || mode == "all") mode_features(rig, load_prompt(prompt, rig.core));
    if (mode == "chain" || mode == "all") {
      const bool all = mode == "all";
      if (all) {
        for (const char* pn : {"code", "think"}) {
          Prompt pr = load_prompt(pn, rig.core);
          mode_chain(rig, pr, ntok, sampled_params(0.0f, 0), 1000 + 1, false);
          mode_chain(rig, pr, ntok, sampled_params(1.0f, 4242), 2000 + 1, false);
        }
      } else {
        Prompt pr = load_prompt(prompt, rig.core);
        mode_chain(rig, pr, ntok, temp > 0 ? cli_params(cs) : sampled_params(0.0f, 0), 1000 + seed, logits_form);
      }
    }
    if (mode == "cross") mode_cross(rig, p0, ntok, 99);
    if (mode == "warm") {   // start-up cost of the verifier: warm() builds the plans of every width up to --wmax (dense, sparse and K-list) and measures each once
      rig.make_verifier(false);
      const size_t pipes0 = rig.core.pipelines().pipeline_count();
      const auto t0 = std::chrono::steady_clock::now();
      rig.wv->warm();
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      uint32_t plans = 0;
      const uint64_t bytes = rig.wv->workspace_bytes(&plans);
      std::printf("[warm] widths 1..%u: %.2f s, %u plans, %zu pipelines (%.2f s of pipeline creation, total of the process), workspaces %.1f MiB\n", rig.max_width, s, plans,
                  rig.core.pipelines().pipeline_count() - pipes0, rig.core.pipelines().total_create_ms() / 1e3, bytes / 1048576.0);
    }
    if (mode == "cost") {
      Prompt pr = load_prompt("code", rig.core);
      std::vector<uint32_t> c = pr.ids;
      c.insert(c.end(), pr.extra.begin(), pr.extra.end());
      Prompt pt = load_prompt("think", rig.core);
      while (c.size() < ctx + 1) {
        c.insert(c.end(), pt.ids.begin(), pt.ids.end());
        c.insert(c.end(), pt.extra.begin(), pt.extra.end());
        c.insert(c.end(), pr.ids.begin(), pr.ids.end());
        c.insert(c.end(), pr.extra.begin(), pr.extra.end());
      }
      c.resize(ctx + 1);
      std::printf("[cost] context %u tokens, split %.0f us\n", ctx, split_us);
      std::vector<CostRow> t = cost_table(rig, c, reps, wmin, wmax, cs.temp > 0 ? cli_params(cs) : greedy_params());
      if (!json_out.empty()) {
        FILE* f = std::fopen(json_out.c_str(), "w");
        std::fprintf(f, "{\"ctx\": %u, \"gpu_all_accepted_ms\": [", ctx);
        for (uint32_t w = wmin; w <= wmax; ++w) std::fprintf(f, "%s%.4f", w > wmin ? ", " : "", t[w].gpu_all / 1e3);
        std::fprintf(f, "], \"gpu_none_accepted_ms\": [");
        for (uint32_t w = wmin; w <= wmax; ++w) std::fprintf(f, "%s%.4f", w > wmin ? ", " : "", t[w].gpu_none / 1e3);
        std::fprintf(f, "], \"wall_all_accepted_ms\": [");
        for (uint32_t w = wmin; w <= wmax; ++w) std::fprintf(f, "%s%.4f", w > wmin ? ", " : "", t[w].wall_all / 1e3);
        std::fprintf(f, "]}\n");
        std::fclose(f);
      }
    }
    if (mode == "profile") {
      Prompt pr = load_prompt("code", rig.core);
      std::vector<uint32_t> c = pr.ids;
      c.insert(c.end(), pr.extra.begin(), pr.extra.end());
      if (c.size() > ctx + 1) c.resize(ctx + 1);
      rig.make_verifier(false);
      rig.start(c);
      std::vector<uint32_t> plain;
      uint32_t feed = c.back();
      Snapshot snap;
      rig.core.seq().snapshot(snap);
      for (uint32_t i = 0; i < kMaxCols; ++i) {
        feed = rig.core.step(feed, HeadMode::Greedy).token;
        plain.push_back(feed);
      }
      rig.core.seq().restore(snap);
      rig.wv->reset();
      for (uint32_t W = wmin; W <= wmax; ++W) {
        std::vector<uint32_t> rows(W);
        rows[0] = c.back();
        for (uint32_t r = 1; r < W; ++r) rows[r] = plain[r - 1];
        std::vector<std::pair<std::string, double>> groups, stages;
        std::string tab = rig.wv->profile(W, rows, cs.temp > 0 ? cli_params(cs) : greedy_params(), &groups, &stages);
        std::sort(stages.begin(), stages.end(), [](auto& a, auto& b) { return a.second > b.second; });
        if (W == 2 || W == 8 || W == wmax) {
          std::printf("== slowest stages at W=%u:", W);
          for (size_t i = 0; i < 10 && i < stages.size(); ++i) std::printf(" %s %.0f;", stages[i].first.c_str(), stages[i].second);
          std::printf("\n");
        }
        double sum = 0;
        for (auto& g : groups) sum += g.second;
        std::printf("== profile W=%u (stage groups, us per pass, a timestamp before every stage; sum %.0f us)\n", W, sum);
        for (auto& g : groups) std::printf("   %-14s %8.1f\n", g.first.c_str(), g.second);
        std::fflush(stdout);
      }
    }
    std::printf("%s\n", g_failed ? "rue-wintest: FAILED" : "rue-wintest: all checks passed");
    return g_failed ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-wintest: %s\n", e.what());
    return 1;
  }
}
