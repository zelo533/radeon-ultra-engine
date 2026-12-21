// rue-gpuparity: bring-up and regression tool of the GPU decode assembly (label gpu + model).
//
// Runs a short token sequence through the CPU reference (src/ref, float mode by default) with taps and through the GPU decode plan in PARITY
// mode (one command buffer per stage, every workspace buffer readable and writable), and compares:
//
//   feed mode     at every block boundary the GPU's residual is REPLACED by the reference's (an injection into the workspace buffer), the
//                 block's stages run, and the residual after the attention half and after the FFN half is compared with the reference taps
//                 L<l>.res.after_attn / L<l>.res.after_ffn (the PLE injection: L1.res.after_ple). Errors are per block ALONE: an integration
//                 bug gives order-one errors, activation rounding (act32 versus float products) 1-3 %. The recurrent state, the conv rings and
//                 the KV cache are the GPU's own (they evolve from its own outputs).
//   chained mode  no injection: the GPU runs the whole token, the residual after every block is compared (error growth), then the logits:
//                 top-1 agreement, KL(reference || GPU) and the largest logit difference.
//
//   rue-gpuparity [--tokens N] [--text T] [--ref-mode float|ggml] [--mode feed|chained|both] [--kv CELLS] [--detail LAYER] [--stop-after LAYER]
// Exit code 1 when a feed-mode relative error exceeds --tol (default 0.2: far above activation rounding, far below an integration bug).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <thread>
#include <vector>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/poison_env.hpp"
#include "ref/dump.hpp"
#include "kernels/head_gumbel.hpp"
#include "ref/ref.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

struct Err {
  double max_rel = 0, rms_rel = 0;
};

Err compare(const float* a, const float* b, size_t n) {
  double mx = 0, mb = 0, s2 = 0, b2 = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = std::fabs(double(a[i]) - double(b[i]));
    mx = std::max(mx, d);
    mb = std::max(mb, std::fabs(double(b[i])));
    s2 += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i]));
    b2 += double(b[i]) * double(b[i]);
    if (!std::isfinite(a[i])) return {1e30, 1e30};
  }
  Err e;
  e.max_rel = mx / std::max(mb, 1e-30);
  e.rms_rel = std::sqrt(s2 / std::max(b2, 1e-30));
  return e;
}

std::vector<float> to_floats(const std::vector<uint8_t>& raw) {
  std::vector<float> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), raw.size());
  return v;
}

struct Stat {
  double worst_max = 0, worst_rms = 0, sum_rms = 0;
  int n = 0;
  void add(const Err& e) {
    worst_max = std::max(worst_max, e.max_rel);
    worst_rms = std::max(worst_rms, e.rms_rel);
    sum_rms += e.rms_rel;
    ++n;
  }
  double mean_rms() const { return n ? sum_rms / n : 0; }
};

struct TapMap {
  std::map<std::string, std::vector<uint8_t>> m;
  TapMap() = default;
  explicit TapMap(const ref::Taps& t) {
    for (const auto& e : t.entries) m[e.name] = e.raw;
  }
  // the taps of one position of a dump written by `rue-ref run` (dump.hpp layout)
  static TapMap from_dump(const std::string& dir, int pos) {
    TapMap t;
    for (const ref::IndexRow& r : ref::read_index(dir, {pos})) t.m[r.name] = ref::read_file_bytes(dir + "/" + r.file);
    if (t.m.empty()) fail("dump %s has no taps for position %d", dir.c_str(), pos);
    return t;
  }
  const float* get(const std::string& name, size_t floats) const {
    auto it = m.find(name);
    if (it == m.end()) fail("reference tap '%s' was not recorded", name.c_str());
    if (it->second.size() != floats * 4) fail("reference tap '%s' has %zu floats, expected %zu", name.c_str(), it->second.size() / 4, floats);
    return reinterpret_cast<const float*>(it->second.data());
  }
  bool has(const std::string& name) const { return m.count(name) > 0; }
};

const char* kDefaultText =
    "The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. Neil Armstrong and Buzz Aldrin spent about two and a half hours "
    "outside the lunar module while Michael Collins orbited above. In C++, a vector stores its elements contiguously, so iterating over it is fast. "
    "Photosynthesis converts light energy into chemical energy stored in glucose. The capital of France is Paris, and the river Seine flows through";

std::vector<long> parse_ints(const std::string& s, size_t from = 0, size_t to = std::string::npos) {
  std::vector<long> v;
  to = std::min(to, s.size());
  for (size_t i = from; i < to;) {
    if (s[i] >= '0' && s[i] <= '9') {
      long x = 0;
      while (i < to && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}

std::string slurp(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot read %s", path.c_str());
  std::string s;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  std::fclose(f);
  return s;
}

// the array after "key": [ ... ] of a small JSON file (no nesting)
std::vector<long> json_array(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("key %s not found", key);
  size_t a = s.find('[', k), b = s.find(']', a);
  return parse_ints(s, a + 1, b);
}

struct Top64 {
  long pos = 0, token = 0, argmax = 0;
  double lse = 0;
  std::vector<long> ids;
  std::vector<double> logits;
};

std::vector<Top64> read_top64(const std::string& path) {
  std::vector<Top64> v;
  std::string s = slurp(path);
  size_t i = s.find('\n') + 1;
  while (i < s.size()) {
    size_t e = s.find('\n', i);
    if (e == std::string::npos) e = s.size();
    std::string line = s.substr(i, e - i);
    i = e + 1;
    std::vector<std::string> f;
    size_t st = 0;
    for (size_t k = 0; k <= line.size(); ++k)
      if (k == line.size() || line[k] == '\t') f.push_back(line.substr(st, k - st)), st = k + 1;
    if (f.size() < 6) continue;
    Top64 t;
    t.pos = std::atol(f[0].c_str()); t.token = std::atol(f[1].c_str()); t.argmax = std::atol(f[2].c_str()); t.lse = std::atof(f[3].c_str());
    t.ids = parse_ints(f[4]);
    size_t b = 0;
    for (size_t k = 0; k <= f[5].size(); ++k)
      if (k == f[5].size() || f[5][k] == ',') t.logits.push_back(std::atof(f[5].substr(b, k - b).c_str())), b = k + 1;
    v.push_back(std::move(t));
  }
  return v;
}

// logits of the GPU against one oracle row (top-64 + logsumexp): returns KL on the renormalised top-64 set, GPU top-1
struct OracleCmp {
  double kl = 0, lse_diff = 0;
  bool top1 = false;
  long gpu_top = 0;
};
OracleCmp compare_oracle(const std::vector<float>& g, const Top64& o) {
  double mg = -1e300;
  size_t ag = 0;
  for (size_t i = 0; i < g.size(); ++i)
    if (g[i] > mg) mg = g[i], ag = i;
  double zg = 0;
  for (float x : g) zg += std::exp(double(x) - mg);
  const double lse_g = mg + std::log(zg);
  double sp = 0, sq = 0;
  std::vector<double> p(o.ids.size()), q(o.ids.size());
  for (size_t i = 0; i < o.ids.size(); ++i) {
    p[i] = std::exp(o.logits[i] - o.lse);
    q[i] = std::exp(double(g[static_cast<size_t>(o.ids[i])]) - lse_g);
    sp += p[i];
    sq += q[i];
  }
  OracleCmp c;
  for (size_t i = 0; i < o.ids.size(); ++i) c.kl += (p[i] / sp) * (std::log(p[i] / sp) - std::log(std::max(q[i] / sq, 1e-300)));
  c.lse_diff = std::fabs(lse_g - o.lse);
  c.top1 = static_cast<long>(ag) == o.argmax;
  c.gpu_top = static_cast<long>(ag);
  return c;
}

// ---- anatomy of the step: where the card is idle, from GPU timestamps around every chained submit -------------------
struct Anat {
  unsigned set, groups;
  std::vector<double> calls;   // duration of every vkQueueSubmit2 call (us)
  double t_begin, t_end;       // host clock around the step (seconds)
};

double med_of(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
double pct_of(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * v.size()))];
}

void print_anatomy(GpuCore& core, const std::vector<Anat>& a, double med_total) {
  // stamp sets are a ring over consecutive steps: consecutive entries of `a` are consecutive tokens
  std::vector<double> window, between, token_gap, first_call, all_calls, host_total, ngroups;
  std::vector<std::vector<double>> st(a.size());
  for (size_t i = 0; i < a.size(); ++i) st[i] = core.submitter().stamp_us(a[i].set, a[i].groups);
  for (size_t i = 0; i < a.size(); ++i) {
    const auto& t = st[i];
    const unsigned n = a[i].groups;
    window.push_back(t[2 * n - 1] - t[0]);
    ngroups.push_back(n);
    for (unsigned g = 1; g < n; ++g) between.push_back(t[2 * g] - t[2 * g - 1]);
    if (i + 1 < a.size()) token_gap.push_back(st[i + 1][0] - t[2 * n - 1]);
    first_call.push_back(a[i].calls.empty() ? 0 : a[i].calls[0]);
    double sum = 0;
    for (double c : a[i].calls) sum += c;
    all_calls.push_back(sum);
    host_total.push_back((a[i].t_end - a[i].t_begin) * 1e6);
  }
  auto row = [](const char* n, const std::vector<double>& v) {
    std::printf("  %-58s median %8.1f  p10 %8.1f  p90 %8.1f  max %8.1f us\n", n, med_of(v), pct_of(v, .1), pct_of(v, .9), pct_of(v, 1.0));
  };
  std::printf("\nanatomy of one token (%zu steps; GPU timestamps around every chained submit, card clock; the stamp command buffers add ~1-2 us per submit):\n", a.size());
  row("chained submits per token", ngroups);
  row("GPU window (first stamp -> last stamp)", window);
  row("card idle between two chained submits of one token", between);
  row("card idle between the last stamp of a token and the next first", token_gap);
  row("host: vkQueueSubmit2 call 1 (the card waits for it)", first_call);
  row("host: all vkQueueSubmit2 calls of the token", all_calls);
  row("host: step() call, wall (write + record + submit + wait)", host_total);
  double sum_between = med_of(between) * (med_of(ngroups) - 1);
  std::printf("  per token: window %.1f + between submits %.1f + token gap %.1f = %.1f us  (step() wall median %.1f, bench median %.1f)\n", med_of(window), sum_between, med_of(token_gap),
              med_of(window) + sum_between + med_of(token_gap), med_of(host_total), med_total);
}

// Test mode (the poison switches RUE_PLAN_POISON, RUE_CELL_POISON, RUE_STEP_POISON): proof that each switch that is on reached the memory it poisons. After a run it counts the words that
// still hold the pattern in memory the run never wrote: the dead space of the decode workspace (the plan overwrites only what it uses), the last K and V cell and the last pooled key block
// of layer 0 (a bench run stays far below the context size), row 1 of the step slots (a one-token step writes row 0 only). A switch that is on with a count of zero is an error.
void poison_report(GpuCore& core, HeadMode head) {
  auto count = [](const std::vector<uint32_t>& v, uint32_t pat) { size_t k = 0; for (uint32_t x : v) k += x == pat; return k; };
  uint32_t wp = 0;
  if (plan_poison_state(&wp)) {
    Workspace& w = *core.exec(core.sparse_at(core.seq().pos - 1), head).ws;
    std::vector<uint32_t> buf(w.arena().capacity() / 4);
    w.arena().download(0, buf.data(), buf.size() * 4);
    const size_t k = count(buf, wp);
    std::printf("[poison] plan workspace: %zu of %zu words still hold the pattern %08x\n", k, buf.size(), wp);
    if (k == 0) fail("RUE_PLAN_POISON is on, but no word of the decode workspace holds the pattern after the run");
  }
  if (const auto cp = env_pattern32("RUE_CELL_POISON")) {
    SeqState& s = core.seq();
    if (s.pos + 8 >= core.capacity()) fail("poison report: position %u is too close to the context size %u", s.pos, core.capacity());
    const size_t block = (size_t(core.capacity() / 4) - 1) * 256;
    const std::vector<uint8_t> kraw = kv_read_raw(s.kv_k[0], core.kv_format().k, core.capacity() - 1, 1), vraw = kv_read_raw(s.kv_v[0], core.kv_format().v, core.capacity() - 1, 1);   // the stored words of the last cell (f16: 1,024 bytes; 8-bit: values and scales)
    std::vector<uint32_t> k(kraw.size() / 4), v(vraw.size() / 4), pk(64);
    std::memcpy(k.data(), kraw.data(), k.size() * 4);
    std::memcpy(v.data(), vraw.data(), v.size() * 4);
    s.pooled_keys.download(pk.data(), 256, block);
    const size_t n = count(k, *cp) + count(v, *cp) + count(pk, *cp);
    std::printf("[poison] cells: %zu of %zu words of the last K cell, V cell and pooled key block still hold the pattern %08x\n", n, k.size() + v.size() + pk.size(), *cp);
    if (n == 0) fail("RUE_CELL_POISON is on, but the cells the run never wrote do not hold the pattern");
  }
  if (const auto sp = env_pattern32("RUE_STEP_POISON")) {
    StepBuffer& sb = core.step_buffer();
    size_t n = 0, total = 0;
    for (uint32_t slot = 0; slot < 2; ++slot) {
      const uint32_t* r1 = reinterpret_cast<const uint32_t*>(sb.row(slot, 1));
      for (uint32_t i = 0; i < step::kRowStride / 4; ++i) n += r1[i] == *sp;
      total += step::kRowStride / 4;
    }
    std::printf("[poison] step slots: %zu of %zu words of row 1 (slots 0 and 1) still hold the pattern %08x\n", n, total, *sp);
    if (n == 0) fail("RUE_STEP_POISON is on, but the rows a step does not write do not hold the pattern");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    int ntok = 24, detail = -1, stop_after = 39;
    bool detail_all = false;
    std::string top64_out;   // --top64-out DIR (oracle mode): write the GPU top-64 of mixed512 in the dump format of rue-ref (top64.tsv)
    double split_us = 1000.0;   // --split-us: GPU microseconds per chained submit (bench: 1e9 = one submit per token)
    uint32_t kv = 4096;
    std::string text = kDefaultText, ref_mode = "float", mode = "both";
    double tol = 0.2;
    bool no_logits = false, anatomy = false, lookahead = false, stepscan = false;
    std::string tokens_dump;                         // --tokens-dump FILE (bench): the generated token ids, one per line (the former --dump; --dump is the reference dump directory below)
    std::string dump_dir, ids_file, positions_arg;   // --dump DIR: reference taps and logits from a `rue-ref run` dump instead of a live reference
    std::set<size_t> pos_set;                        // --positions LIST: only these positions get the per-stage treatment (feed / chained)
    double temp = 0.0;           // bench / gumbel: sampling temperature (0 = greedy)
    uint64_t seed = 1;
    int topk = 0;
    double topp = 1.0;
    double pres = 0.0, freq = 0.0, repp = 1.0;   // ktop: penalties of the single-setting form
    bool ktop_all = true;                          // ktop: the built-in list of settings (false: the one given by --temp --top-k --top-p --pres --freq --rep)
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--tokens") ntok = std::atoi(val().c_str());
      else if (a == "--text") text = val();
      else if (a == "--ref-mode") ref_mode = val();
      else if (a == "--mode") mode = val();
      else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--detail") detail = std::atoi(val().c_str());
      else if (a == "--stop-after") stop_after = std::atoi(val().c_str());
      else if (a == "--tol") tol = std::atof(val().c_str());
      else if (a == "--no-logits") no_logits = true;
      else if (a == "--dump") dump_dir = val();
      else if (a == "--tokens-dump") tokens_dump = val();
      else if (a == "--top64-out") top64_out = val();
      else if (a == "--split-us") split_us = std::atof(val().c_str());
      else if (a == "--anatomy") anatomy = true;
      else if (a == "--lookahead") lookahead = true;
      else if (a == "--stepscan") stepscan = true;
      else if (a == "--ids-file") ids_file = val();
      else if (a == "--positions") {
        for (long v : parse_ints(val())) pos_set.insert(static_cast<size_t>(v));
      } else if (a == "--detail-all") detail_all = true;
      else if (a == "--temp") temp = std::atof(val().c_str());
      else if (a == "--seed") seed = static_cast<uint64_t>(std::atoll(val().c_str()));
      else if (a == "--top-k") topk = std::atoi(val().c_str());
      else if (a == "--top-p") topp = std::atof(val().c_str());
      else if (a == "--pres") { pres = std::atof(val().c_str()); ktop_all = false; }
      else if (a == "--freq") { freq = std::atof(val().c_str()); ktop_all = false; }
      else if (a == "--rep") { repp = std::atof(val().c_str()); ktop_all = false; }
      else fail("usage: rue-gpuparity [--tokens N] [--text T] [--ref-mode float|ggml] [--mode feed|chained|both] [--kv CELLS] [--detail LAYER] [--stop-after LAYER] [--tol X]");
    }
    const bool do_feed = mode == "feed" || mode == "both", do_chain = mode == "chained" || mode == "both", do_prod = mode == "prod", do_bench = mode == "bench", do_oracle = mode == "oracle", do_long = mode == "long", do_headcmp = mode == "headcmp", do_gumbel = mode == "gumbel", do_la = mode == "lookahead", do_ktop = mode == "ktop";

    GpuCoreOptions go;
    go.kv_cells = kv;
    if (anatomy) go.stamp_sets = 64;
    go.split_us = split_us;
    go.parity = !(do_prod || do_bench || do_oracle || do_long || do_headcmp || do_gumbel || do_la || do_ktop);
    go.calibrate = do_prod || do_bench || do_oracle || do_long || do_headcmp || do_gumbel || do_la || do_ktop;
    GpuCore core(go);
    if (do_gumbel) {
      // Sampling on the card against its CPU twin. The same teacher-forced sequences run twice per temperature:
      //   pass A (Logits steps): the exact logits of every position -> the CPU twin token  argmax_i fma(z_i, 1/T, g(seed, pos, i))  over the whole vocabulary
      //                          (and, with --top-k, the twin of the truncated rule on the 20 best logits);
      //   pass B (Greedy steps with the noise record = full-vocabulary Gumbel-max; Top20 steps for --top-k): the card's token.
      // The tokens must be equal wherever the logits are (the two-stage head's exact logits equal the full head's bit for bit): any difference is a failure.
      // Also reported: how often the guard needed the fallback (result word 2 bit 1) and the mean number of unsafe workgroups (word 3); pass B runs twice
      // and the two token streams must be identical (determinism).
      const std::string root = env_str("RUE_ORACLE");
      std::vector<std::vector<long>> seqs;
      seqs.push_back(parse_ints(slurp(root + "/logits/mixed512/ids.json")));
      for (const char* g : {"code", "think"}) {
        std::string js = slurp(strf("%s/gen/%s/gen.json", root.c_str(), g));
        std::vector<long> f = json_array(js, "prompt_ids"), gen = json_array(js, "generated_ids");
        f.insert(f.end(), gen.begin(), gen.end());
        seqs.push_back(f);
      }
      if (ntok > 0 && ntok < 512) seqs[0].resize(static_cast<size_t>(ntok));
      std::vector<double> temps = temp > 0 ? std::vector<double>{temp} : std::vector<double>{0.6, 1.0, 1.5};
      long grand_bad = 0;
      for (double T : temps) {
        for (int form = 0; form < 3; ++form) {
          const bool top = form == 1, whole = form == 2;
          const int K = top ? (topk > 0 ? topk : 20) : 0;
          const float P = top ? static_cast<float>(topp < 1.0 ? topp : 0.95) : (whole ? 0.9f : 1.0f);
          long total = 0, diff = 0, nondet = 0, fb = 0, unsafe_sum = 0, undecided = 0, twin_undecided = 0;
          for (const auto& f : seqs) {
            std::vector<uint32_t> twin(f.size()), cardA(f.size());
            const float inv_t = 1.0f / static_cast<float>(T);
            core.reset_state();
            core.set_sampling(HeadSampling{});
            for (size_t p = 0; p < f.size(); ++p) {
              core.step(static_cast<uint32_t>(f[p]), HeadMode::Logits);
              std::vector<float> lg = core.read_logits();
              const uint32_t pos = static_cast<uint32_t>(p) + 1;
              if (!top && !whole) {
                twin[p] = rue::gumbel::sample_row(lg.data(), static_cast<uint32_t>(lg.size()), inv_t, seed, pos);
              } else if (whole) {
                // nucleus of the whole vocabulary (softmax at temperature 1 in double); twin_undecided: the 20 best do not reach top_p
                std::vector<uint32_t> idx(lg.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint32_t>(i);
                std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
                double Z = 0;
                for (size_t i = 0; i < lg.size(); ++i) Z += std::exp(double(lg[i]) - double(lg[idx[0]]));
                double cum = 0;
                uint32_t nkeep = 0;
                for (uint32_t j = 0; j < 20; ++j) { cum += std::exp(double(lg[idx[j]]) - double(lg[idx[0]])); if (cum >= double(P) * Z) { nkeep = j + 1; break; } }
                if (nkeep == 0) { twin[p] = 0xFFFFFFFFu; ++twin_undecided; continue; }
                float bq = -INFINITY; uint32_t bj = 0;
                for (uint32_t j = 0; j < nkeep; ++j) {
                  float q = rue::gumbel::perturbed(lg[idx[j]], inv_t, rue::gumbel::gumbel(seed, pos, idx[j]));
                  if (q > bq || (q == bq && idx[j] < idx[bj])) { bq = q; bj = j; }
                }
                twin[p] = idx[bj];
              } else {
                // the 20 best (value desc, id asc), the nucleus of the first K entries at temperature 1, Gumbel over it
                std::vector<uint32_t> idx(lg.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = static_cast<uint32_t>(i);
                std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
                const uint32_t k = static_cast<uint32_t>(std::min(K, 20));
                uint32_t nkeep = k;
                if (P < 1.0f) {
                  // rue_exp of head_common.hpp is the card's exp; here the same polynomial through the twin header is not available, use the card rule via double:
                  // the nucleus boundary is robust unless a cumulative lands within 1e-6 of the threshold (reported as a difference then)
                  double cum = 0, all = 0;
                  for (uint32_t j = 0; j < k; ++j) all += std::exp(double(lg[idx[j]]) - double(lg[idx[0]]));
                  for (uint32_t j = 0; j < k; ++j) { cum += std::exp(double(lg[idx[j]]) - double(lg[idx[0]])); if (cum >= double(P) * all) { nkeep = j + 1; break; } }
                }
                float bq = -INFINITY; uint32_t bj = 0;
                for (uint32_t j = 0; j < nkeep; ++j) {
                  float q = rue::gumbel::perturbed(lg[idx[j]], inv_t, rue::gumbel::gumbel(seed, pos, idx[j]));
                  if (q > bq || (q == bq && idx[j] < idx[bj])) { bq = q; bj = j; }
                }
                twin[p] = idx[bj];
              }
            }
            HeadSampling hs;
            hs.noise = !top && !whole; hs.trunc = top; hs.topp_whole = whole; hs.temperature = static_cast<float>(T); hs.seed = seed; hs.top_k = static_cast<uint32_t>(K); hs.top_p = P;
            for (int rep = 0; rep < 2; ++rep) {
              core.reset_state();
              core.set_sampling(hs);
              for (size_t p = 0; p < f.size(); ++p) {
                StepResult r = core.step(static_cast<uint32_t>(f[p]), whole ? HeadMode::Logits : (top ? HeadMode::Top20 : HeadMode::Greedy));
                if (rep == 0) {
                  cardA[p] = r.token;
                  ++total;
                  if (whole && (r.flags & 4u)) { ++undecided; if (twin[p] != 0xFFFFFFFFu) { ++diff; std::printf("  whole-top-p: the card could not decide at position %zu but the twin could\n", p); } continue; }
                  if (whole && twin[p] == 0xFFFFFFFFu) { ++diff; std::printf("  whole-top-p: the card decided at position %zu but the twin says the nucleus is wider than 20\n", p); continue; }
                  if (r.token != twin[p]) {
                    ++diff;
                    if (diff <= 5) std::printf("  T %.2f %s position %zu: twin %u, card %u\n", T, top ? "top" : "full", p, twin[p], r.token);
                  }
                  volatile const uint32_t* w = core.result_buffer().as<volatile uint32_t>();
                  fb += (w[2] & 2u) != 0;
                  unsafe_sum += w[3];
                } else if (r.token != cardA[p]) {
                  ++nondet;
                }
              }
            }
            core.set_sampling(HeadSampling{});
          }
          std::printf("gumbel T %.2f %-26s: %ld positions, card vs CPU twin: %ld differences, run-to-run: %ld differences; fallback on %.1f %% of the tokens, mean unsafe workgroups %.2f%s\n", T,
                      top ? strf("top-k %d top-p %.2f", std::min(K, 20), double(P)).c_str() : (whole ? strf("top-p %.2f, no top-k", double(P)).c_str() : "full vocabulary"), total, diff, nondet, 100.0 * fb / std::max(total, 1L),
                      double(unsafe_sum) / std::max(total, 1L), whole ? strf("; nucleus wider than the 20 best (CPU path): %ld of %ld", undecided, total).c_str() : "");
          (void)twin_undecided;
          grand_bad += diff + nondet;
        }
      }
      std::printf("%s\n", grand_bad ? "FAIL: the card differs from its CPU twin or from itself" : "gumbel: the card picks the token of the CPU twin at every position, and repeats itself");
      return grand_bad ? 1 : 0;
    }
    if (do_ktop) {
      // The K-list head on the card against its CPU twin (rue::ksample::keyed_token, src/kernels/head_ksample.hpp). Teacher-forced sequences (mixed512, the code and
      // think generations, long2100: 2,800 positions, crossing the dense -> indexer switch at 2,051); counts = the tokens fed since position 16 (as if they were generated).
      //   pass A (Logits steps): the exact logits of every position -> the twin token of EVERY setting (the counts of the position, seed, pos = p + 1);
      //   pass B per setting (KTop steps): the card's token (slow path on "undecided", counted). Any difference between the two is a failure; pass B runs twice (determinism).
      const std::string root = env_str("RUE_ORACLE");
      std::vector<std::vector<long>> seqs;
      seqs.push_back(parse_ints(slurp(root + "/logits/mixed512/ids.json")));
      for (const char* g : {"code", "think"}) {
        std::string js = slurp(strf("%s/gen/%s/gen.json", root.c_str(), g));
        std::vector<long> f = json_array(js, "prompt_ids"), gen = json_array(js, "generated_ids");
        f.insert(f.end(), gen.begin(), gen.end());
        seqs.push_back(f);
      }
      seqs.push_back(parse_ints(slurp(root + "/acts/long2100/ids.json")));
      if (ntok > 0 && ntok < 512) for (auto& f : seqs) f.resize(std::min<size_t>(f.size(), static_cast<size_t>(ntok)));
      struct Setting { double T; int K; double P, pres, freq, rep; uint64_t seed; };
      std::vector<Setting> sets;
      if (ktop_all) {
        sets = {{1.0, 20, 0.95, 0, 0, 1, 11}, {0.7, 20, 0.8, 1.5, 0, 1, 12}, {1.0, 20, 1.0, 0, 0, 1, 13}, {1.0, 5, 1.0, 0, 0, 1, 14}, {1.0, 32, 0.9, 0, 0, 1, 15},
                {0.8, 20, 0.95, 0, 0, 1.1, 16}, {1.0, 20, 0.9, 0.6, 0.4, 1.2, 17}, {1.0, 1, 1.0, 1.0, 0, 1, 18}, {1.0, 25, 0.95, 1.5, 0.1, 1.05, 19}, {1.5, 12, 0.7, 0, 0.2, 1.0, 20}};
      } else {
        sets = {{temp > 0 ? temp : 1.0, topk > 0 ? topk : 20, topp, pres, freq, repp, seed}};
      }
      const uint32_t V = 248320;
      long grand_bad = 0;
      std::vector<std::vector<std::vector<uint32_t>>> twin(seqs.size(), std::vector<std::vector<uint32_t>>(sets.size()));
      std::vector<std::vector<std::vector<float>>> twinv(seqs.size(), std::vector<std::vector<float>>(sets.size()));
      auto kp_of = [&](const Setting& st) {
        rue::ksample::Params kp;
        kp.inv_t = 1.0f / static_cast<float>(st.T);
        kp.top_k = static_cast<uint32_t>(st.K);
        kp.top_p = static_cast<float>(st.P);
        kp.rep = static_cast<float>(st.rep); kp.freq = static_cast<float>(st.freq); kp.pres = static_cast<float>(st.pres);
        return kp;
      };
      const size_t kStart = 16;
      for (size_t q = 0; q < seqs.size(); ++q) {
        const auto& f = seqs[q];
        for (auto& v : twin[q]) v.assign(f.size(), 0);
        for (auto& v : twinv[q]) v.assign(f.size(), 0.0f);
        std::vector<uint32_t> cnt(V, 0);
        core.reset_state();
        core.set_sampling(HeadSampling{});
        for (size_t p = 0; p < f.size(); ++p) {
          if (p >= kStart) ++cnt[static_cast<uint32_t>(f[p])];
          core.step(static_cast<uint32_t>(f[p]), HeadMode::Logits);
          std::vector<float> lg = core.read_logits();
          std::vector<std::thread> th;
          for (size_t si = 0; si < sets.size(); ++si)
            th.emplace_back([&, si] {
              const rue::ksample::Params kp = kp_of(sets[si]);
              const auto r = rue::ksample::keyed_token(lg.data(), V, kp.penalties() ? cnt.data() : nullptr, kp, sets[si].seed, static_cast<uint32_t>(p) + 1);
              twin[q][si][p] = r.token;
              twinv[q][si][p] = r.v;
            });
          for (auto& t : th) t.join();
        }
      }
      for (size_t si = 0; si < sets.size(); ++si) {
        const Setting& st = sets[si];
        HeadSampling hs;
        hs.klist = true; hs.temperature = static_cast<float>(st.T); hs.seed = st.seed; hs.top_k = static_cast<uint32_t>(st.K); hs.top_p = static_cast<float>(st.P);
        hs.rep = static_cast<float>(st.rep); hs.freq = static_cast<float>(st.freq); hs.pres = static_cast<float>(st.pres);
        const bool pen = hs.rep != 1.0f || hs.freq != 0.0f || hs.pres != 0.0f;
        long total = 0, diff = 0, nondet = 0, slow_equal = 0, undec = 0;
        core.kstats() = KStats{};
        std::vector<std::vector<uint32_t>> first(seqs.size());
        for (int rep = 0; rep < (si < 2 ? 2 : 1); ++rep) {
          for (size_t q = 0; q < seqs.size(); ++q) {
            const auto& f = seqs[q];
            core.reset_state();
            core.set_sampling(hs);
            core.pen_reset();
            if (rep == 0) first[q].assign(f.size(), 0);
            for (size_t p = 0; p < f.size(); ++p) {
              if (pen && p >= kStart) core.pen_add(static_cast<uint32_t>(f[p]));
              StepResult r = core.step(static_cast<uint32_t>(f[p]), HeadMode::KTop);
              if (rep == 0) core.kstats().add(r);
              uint32_t tok = r.token;
              if (r.flags & 4u) { ++undec; tok = core.slow_token(*core.last_exec()->ws, 0, hs, static_cast<uint32_t>(p) + 1); if (tok == twin[q][si][p]) ++slow_equal; }
              if (rep == 0) {
                first[q][p] = tok;
                ++total;
                if (tok != twin[q][si][p]) {
                  ++diff;
                  if (diff <= 5) std::printf("  setting %zu sequence %zu position %zu: twin %u, card %u%s\n", si, q, p, twin[q][si][p], tok, (r.flags & 4u) ? " (slow path)" : "");
                }
              } else if (tok != first[q][p]) {
                ++nondet;
              }
            }
          }
        }
        core.set_sampling(HeadSampling{});
        std::printf("ktop T %.2f top-k %d top-p %.2f pres %.2f freq %.2f rep %.2f: %ld positions, card vs CPU twin: %ld differences, run-to-run: %ld; undecided %ld (slow path equal on %ld); %s\n", st.T, st.K, st.P, st.pres, st.freq,
                    st.rep, total, diff, nondet, undec, slow_equal, core.kstats().report().c_str());
        grand_bad += diff + nondet;
      }
      std::printf("%s\n", grand_bad ? "FAIL: the K-list head differs from its CPU twin or from itself" : "ktop: the card picks the token of the CPU twin at every position, and repeats itself");
      return grand_bad ? 1 : 0;
    }
    if (do_headcmp) {
      // the two-stage greedy head against the full head, bit for bit on the token: the same teacher-forced sequences run twice
      const std::string root = env_str("RUE_ORACLE");
      std::vector<std::vector<long>> seqs;
      seqs.push_back(parse_ints(slurp(root + "/logits/mixed512/ids.json")));
      for (const char* g : {"code", "think"}) {
        std::string js = slurp(strf("%s/gen/%s/gen.json", root.c_str(), g));
        std::vector<long> f = json_array(js, "prompt_ids"), gen = json_array(js, "generated_ids");
        f.insert(f.end(), gen.begin(), gen.end());
        seqs.push_back(f);
      }
      if (ntok > 0 && ntok < 512) seqs[0].resize(static_cast<size_t>(ntok));
      long total = 0, diff = 0;
      for (const auto& f : seqs) {
        std::vector<uint32_t> full_tok(f.size());
        core.reset_state();
        for (size_t p = 0; p < f.size(); ++p) {
          core.step(static_cast<uint32_t>(f[p]), HeadMode::Logits);
          std::vector<float> lg = core.read_logits();
          size_t a = 0;
          for (size_t i = 1; i < lg.size(); ++i)
            if (lg[i] > lg[a]) a = i;
          full_tok[p] = static_cast<uint32_t>(a);
        }
        core.reset_state();
        for (size_t p = 0; p < f.size(); ++p) {
          StepResult r = core.step(static_cast<uint32_t>(f[p]), HeadMode::Greedy);
          ++total;
          if (r.token != full_tok[p]) {
            ++diff;
            std::printf("  position %zu: full head %u, two-stage head %u\n", p, full_tok[p], r.token);
          }
        }
      }
      std::printf("two-stage head vs full head: %ld positions, %ld token differences\n", total, diff);
      return diff ? 1 : 0;
    }
    if (do_long) {
      // 2,100 tokens through the GPU (the plan switches from dense to the indexer plan at position 2,051), against the oracle fixture acts/long2100:
      // the argmax of the oracle at every position (its batched prefill graph) and the full logits at positions 2098 and 2099
      const std::string root = env_str("RUE_ORACLE") + "/acts/long2100";
      std::vector<long> ids = parse_ints(slurp(root + "/ids.json"));
      std::string pt = slurp(root + "/positions.tsv");
      std::vector<long> oarg;
      for (size_t i = pt.find('\n') + 1; i < pt.size();) {
        size_t e = pt.find('\n', i);
        if (e == std::string::npos) e = pt.size();
        std::string line = pt.substr(i, e - i);
        i = e + 1;
        size_t last = line.rfind('\t');
        if (last != std::string::npos) oarg.push_back(std::atol(line.c_str() + last + 1));
      }
      if (static_cast<int>(core.capacity()) < static_cast<int>(ids.size()) + 8) fail("--kv must be at least %zu", ids.size() + 8);
      std::printf("long2100: %zu tokens, %zu oracle argmax values\n", ids.size(), oarg.size());
      core.reset_state();
      int ok = 0, n = 0, ok_late = 0, n_late = 0;
      bool long_fail = false;
      std::vector<long> bad;
      double t0 = now_s();
      for (size_t p = 0; p < ids.size(); ++p) {
        const bool full = p + 2 >= ids.size();
        StepResult r = core.step(static_cast<uint32_t>(ids[p]), full ? HeadMode::Logits : HeadMode::Greedy);
        if (full) {
          std::vector<float> lg = core.read_logits();
          std::string fn = strf("%s/logits/p%06zu.f32", root.c_str(), p);
          std::string raw = slurp(fn);
          std::vector<float> og(raw.size() / 4);
          std::memcpy(og.data(), raw.data(), raw.size());
          size_t ag = 0, ao = 0;
          for (size_t i = 0; i < lg.size(); ++i) {
            if (lg[i] > lg[ag]) ag = i;
            if (og[i] > og[ao]) ao = i;
          }
          Err er = compare(lg.data(), og.data(), lg.size());
          double mo = og[ao], zo = 0, mg = lg[ag], zg = 0;
          for (size_t i = 0; i < lg.size(); ++i) zo += std::exp(og[i] - mo), zg += std::exp(lg[i] - mg);
          double kl = 0;
          for (size_t i = 0; i < lg.size(); ++i) {
            double po = std::exp(og[i] - mo) / zo;
            if (po > 1e-12) kl += po * ((og[i] - mo - std::log(zo)) - (lg[i] - mg - std::log(zg)));
          }
          std::printf("  pos %zu full logits vs oracle: top-1 oracle %zu gpu %zu, KL %.4g, max |dlogit|/max %.3g, rms-rel %.3g\n", p, ao, ag, kl, er.max_rel, er.rms_rel);
          r.token = static_cast<uint32_t>(ag);
          if (ag != ao || kl > 0.01) {
            std::printf("   FAIL: the indexer plan differs from the oracle at position %zu\n", p);
            long_fail = true;
          }
        }
        if (p < oarg.size()) {
          const bool same = static_cast<long>(r.token) == oarg[p];
          ok += same;
          ++n;
          if (p >= 2051) ok_late += same, ++n_late;
          if (!same && bad.size() < 12) bad.push_back(static_cast<long>(p));
        }
      }
      std::printf("top-1 agreement with the oracle: %d/%d (%.2f %%), positions >= 2051 (indexer plan): %d/%d, wall %.1f s\n", ok, n, 100.0 * ok / std::max(n, 1), ok_late, n_late, now_s() - t0);
      std::printf("   differing positions (first 12):");
      for (long b : bad) std::printf(" %ld", b);
      std::printf("\n");
      return long_fail ? 1 : 0;
    }
    if (do_oracle) {
      // the GPU against the llama.cpp oracle fixtures: top-1 agreement and KL on the oracle's top-64, with the oracle's own noise floor in mind
      // (tools/oracle/README.md: two llama.cpp execution paths disagree on the top token at 8-10 % of positions, mean KL about 0.02)
      const std::string root = env_str("RUE_ORACLE");
      if (root.empty()) fail("RUE_ORACLE is not set");
      int failed = 0;
      std::unique_ptr<ref::DumpWriter> top64_writer;
      if (!top64_out.empty()) top64_writer = std::make_unique<ref::DumpWriter>(top64_out);
      auto run_set = [&](const char* label, const std::vector<long>& feed, const std::vector<Top64>& rows, long first_row_pos, size_t limit, double min_top1, double max_kl) {
        core.reset_state();
        int n = 0, ok = 0;
        double kl = 0, klmax = 0, lse = 0;
        std::vector<long> first_bad;
        for (size_t p = 0; p < feed.size() && p < limit; ++p) {
          const bool wanted = static_cast<long>(p) >= first_row_pos && static_cast<size_t>(static_cast<long>(p) - first_row_pos) < rows.size();
          if (!wanted) {
            core.step(static_cast<uint32_t>(feed[p]), HeadMode::None);
            continue;
          }
          core.step(static_cast<uint32_t>(feed[p]), HeadMode::Logits);
          const Top64& row = rows[static_cast<size_t>(static_cast<long>(p) - first_row_pos)];
          std::vector<float> glg = core.read_logits();
          if (top64_writer && std::string(label).rfind("mixed512", 0) == 0) {   // the GPU's own top-64 file, for `rue-ref kl` and paired statistics
            ref::TopKRow tr = ref::top_k_row(glg.data(), static_cast<int>(glg.size()), 64);
            tr.pos = static_cast<int>(p);
            tr.token = static_cast<int>(feed[p]);
            top64_writer->top64(tr);
          }
          OracleCmp c = compare_oracle(glg, row);
          ++n;
          ok += c.top1;
          kl += c.kl;
          klmax = std::max(klmax, c.kl);
          lse += c.lse_diff;
          if (!c.top1 && first_bad.size() < 6) first_bad.push_back(static_cast<long>(p));
        }
        std::printf("%s: %d positions, top-1 agreement %d/%d (%.1f %%), mean KL(oracle top-64 || gpu) %.4f, max %.3f, mean |lse diff| %.3f\n", label, n, ok, n, 100.0 * ok / std::max(n, 1), kl / std::max(n, 1), klmax,
                    lse / std::max(n, 1));
        if (n == 0 || double(ok) / n < min_top1 || kl / n > max_kl) {
          std::printf("   FAIL: top-1 agreement below %.2f or mean KL above %.3f\n", min_top1, max_kl);
          ++failed;
        }
        if (!first_bad.empty()) {
          std::printf("   positions where the argmax differs:");
          for (long b : first_bad) std::printf(" %ld", b);
          std::printf("\n");
        }
      };
      {
        std::vector<long> ids = parse_ints(slurp(root + "/logits/mixed512/ids.json"));
        std::vector<Top64> rows = read_top64(root + "/logits/mixed512/top64.tsv");
        run_set("mixed512 (teacher forced, 512 positions)", ids, rows, 0, static_cast<size_t>(std::max(ntok, 1)), 0.85, 0.05);
      }
      for (const char* g : {"code", "think"}) {
        std::string js = slurp(strf("%s/gen/%s/gen.json", root.c_str(), g));
        std::vector<long> prompt = json_array(js, "prompt_ids"), gen = json_array(js, "generated_ids");
        std::vector<Top64> rows = read_top64(strf("%s/gen/%s/top64.tsv", root.c_str(), g));
        std::vector<long> feed = prompt;
        feed.insert(feed.end(), gen.begin(), gen.end());
        run_set(strf("gen/%s (oracle's own greedy tokens teacher forced, %zu prompt + %zu generated)", g, prompt.size(), gen.size()).c_str(), feed, rows, static_cast<long>(prompt.size()) - 1, feed.size(), 0.9, 0.03);
      }
      return failed ? 1 : 0;
    }
    if (do_la) {
      // look-ahead against the simple loop: the same greedy (or, with --temp, keyed-sampled) token stream, bit for bit; the device state after a run that ends early (stop token / cancel
      // with a step queued) is one token ahead and must continue exactly like the simple loop
      tok::Tokenizer tkl = tok::Tokenizer::load(core.weights_file());
      std::vector<int32_t> pid = tkl.encode(text, false);
      const int N = std::max(8, ntok);
      int bad = 0;
      if (temp > 0) {   // keyed full-vocabulary sampling (the same recorded plan as greedy; the sampling record of every row is written when the row is released)
        HeadSampling hs;
        hs.noise = true;
        hs.temperature = static_cast<float>(temp);
        hs.seed = seed;
        core.set_sampling(hs);
        std::printf("keyed sampling, T %.3g seed %llu\n", temp, static_cast<unsigned long long>(seed));
      }
      auto feed = [&]() {
        core.reset_state();
        for (size_t i = 0; i + 1 < pid.size(); ++i) core.step(static_cast<uint32_t>(pid[i]), HeadMode::None);
      };
      auto hash = [](const std::vector<uint32_t>& v) {
        uint64_t h = 1469598103934665603ull;
        for (uint32_t t : v) h = (h ^ t) * 1099511628211ull;
        return h;
      };
      // reference: the simple loop, N + 6 tokens (logits too)
      std::vector<uint32_t> ref;
      std::vector<float> ref_logit;
      feed();
      uint32_t cur = static_cast<uint32_t>(pid.back());
      for (int i = 0; i < N + 6; ++i) {
        StepResult sr = core.step(cur, HeadMode::Greedy);
        ref.push_back(sr.token);
        ref_logit.push_back(sr.logit);
        cur = sr.token;
      }
      std::printf("simple loop: %d tokens, fnv1a %016llx\n", N + 6, static_cast<unsigned long long>(hash(ref)));
      // A: full look-ahead run of N tokens
      {
        feed();
        std::vector<uint32_t> got;
        core.la_begin(static_cast<uint32_t>(pid.back()), N > 1);
        for (int i = 0; i < N; ++i) {
          StepResult sr = core.la_wait();
          got.push_back(sr.token);
          if (sr.token != ref[static_cast<size_t>(i)] || sr.logit != ref_logit[static_cast<size_t>(i)]) {
            if (bad++ < 8) std::printf("  A: step %d: token %u logit %.6f, simple loop %u %.6f\n", i, sr.token, sr.logit, ref[static_cast<size_t>(i)], ref_logit[static_cast<size_t>(i)]);
          }
          if (i + 1 < N) core.la_release(sr.token, i + 2 < N);
        }
        std::printf("A look-ahead run of %d tokens: fnv1a %016llx, position %u\n", N, static_cast<unsigned long long>(hash(got)), core.seq().pos);
        // the run ended without a queued step: the plain loop continues from the same state
        StepResult sr = core.step(got.back(), HeadMode::Greedy);
        if (sr.token != ref[static_cast<size_t>(N)]) { ++bad; std::printf("  A: the plain step after the run gave %u, expected %u\n", sr.token, ref[static_cast<size_t>(N)]); }
      }
      // B: the run stops early with a step queued (la_end): that step's result is the next greedy token, then the plain loop continues
      for (int k : {0, 1, 5, N / 2, N - 2}) {
        if (k < 0 || k + 3 >= N + 6) continue;
        feed();
        core.la_begin(static_cast<uint32_t>(pid.back()), true);
        for (int i = 0; i <= k; ++i) {
          StepResult sr = core.la_wait();
          if (sr.token != ref[static_cast<size_t>(i)]) { ++bad; std::printf("  B(k=%d): step %d token %u, expected %u\n", k, i, sr.token, ref[static_cast<size_t>(i)]); }
          if (i < k) core.la_release(sr.token, true);
          else {
            StepResult nx = core.la_end(sr.token);   // the queued step reads token k and is "thrown away" (kept here for the check)
            if (nx.token != ref[static_cast<size_t>(k + 1)]) { ++bad; std::printf("  B(k=%d): la_end result %u, expected %u\n", k, nx.token, ref[static_cast<size_t>(k + 1)]); }
          }
        }
        const uint32_t want_pos = static_cast<uint32_t>(pid.size() - 1) + static_cast<uint32_t>(k) + 2;
        if (core.seq().pos != want_pos) { ++bad; std::printf("  B(k=%d): position %u, expected %u\n", k, core.seq().pos, want_pos); }
        // continue with the plain loop from the token the queued step produced
        uint32_t c2 = ref[static_cast<size_t>(k + 1)];
        for (int i = k + 2; i < k + 6 && i < N + 6; ++i) {
          StepResult sr = core.step(c2, HeadMode::Greedy);
          if (sr.token != ref[static_cast<size_t>(i)]) { ++bad; std::printf("  B(k=%d): plain step after la_end: token %u, expected %u (index %d)\n", k, sr.token, ref[static_cast<size_t>(i)], i); break; }
          c2 = sr.token;
        }
      }
      std::printf("look-ahead: %s (%d differences)\n", bad ? "FAILED" : "identical to the simple loop", bad);
      return bad ? 1 : 0;
    }
    if (do_bench) {
      // plain greedy decode speed from the core's own counters, and the per-stage-group profile
      tok::Tokenizer tkb = tok::Tokenizer::load(core.weights_file());
      std::vector<int32_t> pid = tkb.encode(text, false);
      const int gen = ntok;
      const bool top_form = temp > 0 && topk > 0;
      const HeadMode bench_head = top_form ? HeadMode::KTop : HeadMode::Greedy;
      const bool bench_pen = top_form && (repp != 1.0 || freq != 0.0 || pres != 0.0);
      std::printf("bench: %zu prompt tokens, %d %s tokens\n", pid.size(), gen, temp > 0 ? (top_form ? "sampled (top-k form)" : "sampled (full vocabulary)") : "greedy");
      for (size_t i = 0; i + 1 < pid.size(); ++i) core.step(static_cast<uint32_t>(pid[i]), HeadMode::None);
      if (temp > 0) {
        HeadSampling hs;
        hs.noise = !top_form; hs.klist = top_form; hs.temperature = static_cast<float>(temp); hs.seed = seed; hs.top_k = static_cast<uint32_t>(topk); hs.top_p = static_cast<float>(topp);
        hs.rep = static_cast<float>(repp); hs.freq = static_cast<float>(freq); hs.pres = static_cast<float>(pres);
        core.set_sampling(hs);
        core.pen_reset();
      }
      uint32_t cur = static_cast<uint32_t>(pid.back());
      std::vector<double> w, r, sbm, wt, tot;
      std::vector<Anat> anat;
      std::string outtxt;
      std::vector<int32_t> out;
      const bool use_la = lookahead && !top_form;   // look-ahead runs the Greedy-head plan: greedy and full-vocabulary keyed sampling (the sampling record is written per queued row)
      if (use_la) {
        core.la_begin(cur, gen > 1);
        double prev = now_s();
        for (int i = 0; i < gen; ++i) {
          StepResult sr = core.la_token();
          const double b = now_s();
          cur = sr.token;
          out.push_back(static_cast<int32_t>(cur));
          if (i + 1 < gen) core.la_release(cur, i + 2 < gen);
          else core.la_collect();
          w.push_back(sr.host_write_us); r.push_back(sr.host_record_us); sbm.push_back(sr.host_submit_us); wt.push_back(sr.wait_us);
          tot.push_back((b - prev) * 1e6);
          prev = b;
          if (anatomy) anat.push_back({sr.stamp_set, sr.n_submits, {}, b - tot.back() * 1e-6, b});
        }
      }
      for (int i = 0; !use_la && i < gen; ++i) {
        double a = now_s();
        StepResult sr = core.step(cur, bench_head);
        double b = now_s();
        if (anatomy) anat.push_back({core.submitter().last_stamp_set(), static_cast<unsigned>(core.submitter().last_call_us().size()), core.submitter().last_call_us(), a, b});
        cur = sr.token;
        if (bench_head == HeadMode::KTop) {
          core.kstats().add(sr);
          if (sr.flags & 4u) cur = core.slow_token(*core.last_exec()->ws, 0, core.sampling(), core.pos());
          if (bench_pen) core.pen_add(cur);
        }
        out.push_back(static_cast<int32_t>(cur));
        w.push_back(sr.host_write_us); r.push_back(sr.host_record_us); sbm.push_back(sr.host_submit_us); wt.push_back(sr.wait_us);
        tot.push_back((b - a) * 1e6);
      }
      auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
      double sum = 0;
      for (double x : tot) sum += x;
      std::printf("per step medians (us): write %.1f, record %.1f, submit %.1f, wait (GPU) %.1f, total %.1f  | mean total %.1f us = %.1f tok/s (median %.1f tok/s)\n", med(w), med(r), med(sbm), med(wt), med(tot), sum / gen,
                  1e6 * gen / sum, 1e6 / med(tot));
      poison_report(core, bench_head);
      {
        uint64_t h = 1469598103934665603ull;
        for (int32_t t : out) h = (h ^ static_cast<uint64_t>(t)) * 1099511628211ull;
        if (anatomy) print_anatomy(core, anat.size() > 60 ? std::vector<Anat>(anat.end() - 60, anat.end()) : anat, med(tot));
      if (!tokens_dump.empty()) {
        FILE* df = std::fopen(tokens_dump.c_str(), "w");
        if (df) {
          for (int32_t t : out) std::fprintf(df, "%d\n", t);
          std::fclose(df);
        }
      }
      std::printf("generated token ids: fnv1a %016llx over %zu tokens\n", static_cast<unsigned long long>(h), out.size());
      }
      if (bench_head == HeadMode::KTop) std::printf("%s\n", core.kstats().report().c_str());
      std::printf("first generated tokens: %s\n", tkb.decode(std::vector<int32_t>(out.begin(), out.begin() + std::min<size_t>(out.size(), 80))).c_str());
      // per stage-group profile: a timestamp before every stage
      DecodeExec& e = core.exec(false, bench_head);
      ExecOptions eo;
      eo.profile = vk::ProfileMode::Stages;
      PlanExecutor prof(core.ctx(), core.pipelines(), e.dp->plan, *e.ws, eo);
      for (int i = 0; i < 12; ++i) {
        core.write_step_row(cur);
        for (const PosRef& pr : e.dp->pos_refs) prof.set_u32(pr.stage, pr.disp, pr.off, core.seq().pos);
        prof.rerecord();
        core.submitter().submit(prof.recorders(), 0);
        core.submitter().wait_poll(0);
        ++core.seq().pos;
      }
      if (stepscan) {
        // where does the one-off step of a long submit sit? per-stage durations (timestamp before every stage) of the whole token in ONE submit and in
        // the chained submits of the calibration; the stages whose duration differs most mark the step
        auto run = [&](bool chained) {
          std::vector<std::pair<std::string, double>> best;
          for (int it = 0; it < 12; ++it) {
            core.write_step_row(cur);
            for (const PosRef& pr : e.dp->pos_refs) prof.set_u32(pr.stage, pr.disp, pr.off, core.seq().pos);
            prof.rerecord();
            if (chained) core.submitter().submit_chained(prof.recorders(), e.groups, 0);
            else core.submitter().submit(prof.recorders(), 0);
            core.submitter().wait_poll(0);
            ++core.seq().pos;
            std::vector<std::pair<std::string, double>> cur_run;
            for (size_t c = 0; c < prof.command_buffers(); ++c)
              for (const vk::ProfileEntry& pe : prof.recorder(c).profile()) cur_run.push_back({pe.name, pe.total_us});
            if (best.empty()) best = cur_run;
            else for (size_t i = 0; i < best.size() && i < cur_run.size(); ++i) best[i].second = std::min(best[i].second, cur_run[i].second);
          }
          return best;
        };
        auto one = run(false), chn = run(true);
        double cum = 0, tot1 = 0, tot2 = 0;
        std::vector<std::tuple<double, double, size_t, std::string>> top;
        for (size_t i = 0; i < one.size() && i < chn.size(); ++i) {
          tot1 += one[i].second;
          tot2 += chn[i].second;
          top.push_back({one[i].second - chn[i].second, cum, i, one[i].first});
          cum += one[i].second;
        }
        std::sort(top.begin(), top.end(), [](const auto& x, const auto& y) { return std::get<0>(x) > std::get<0>(y); });
        std::printf("\nstep scan: stage times summed, one submit %.1f us, chained submits (%zu) %.1f us\n", tot1, e.groups.size(), tot2);
        for (size_t k = 0; k < 8 && k < top.size(); ++k)
          std::printf("  stage %-26s #%zu at %.0f us into the token: one submit - chained = %+.1f us\n", std::get<3>(top[k]).c_str(), std::get<2>(top[k]), std::get<1>(top[k]), std::get<0>(top[k]));
      }
      std::printf("\nprofile of one token (a timestamp before every stage; stages drain the pipeline, so the sum exceeds the plain window of %.0f us):\n%s", med(wt), prof.profile_table().c_str());
      return 0;
    }
    ref::Options ro;
    ro.mode = ref::parse_mode(ref_mode);
    ro.threads = static_cast<int>(env_long("RUE_REF_THREADS", 16));
    std::unique_ptr<ref::Reference> reference;
    if (dump_dir.empty()) reference = ref::Reference::load(go.model.empty() ? env_str("RUE_MODEL") : go.model, env_str("RUE_NGRAM"), ro);
    tok::Tokenizer tk = tok::Tokenizer::load(core.weights_file());
    std::vector<int32_t> ids;
    if (!ids_file.empty()) {
      for (long v : parse_ints(slurp(ids_file))) ids.push_back(static_cast<int32_t>(v));   // a JSON array of token ids
    } else {
      ids = tk.encode(text, false);
    }
    if (static_cast<int>(ids.size()) > ntok) ids.resize(static_cast<size_t>(ntok));
    std::printf("tokens: %zu, reference mode %s, GPU %s\n", ids.size(), ref_mode.c_str(), core.report().device.c_str());

    if (do_prod) {
      // the production path (aliased workspace, chained submits, head_final) under teacher forcing: the GPU's greedy token against the
      // reference's argmax, and the logit of the chosen token
      core.reset_state();
      ref::State state = reference->new_state();
      std::vector<float> ref_logits(ref::kVocab);
      int agree = 0;
      for (size_t p = 0; p < ids.size(); ++p) {
        reference->step(state, ids[p], ref_logits.data());
        size_t ar = 0;
        for (size_t i = 1; i < ref_logits.size(); ++i)
          if (ref_logits[i] > ref_logits[ar]) ar = i;
        StepResult r = core.step(static_cast<uint32_t>(ids[p]), HeadMode::Greedy);
        const bool ok = r.token == ar;
        agree += ok;
        std::printf("  pos %2zu: ref top-1 %6zu (%.3f)  gpu %6u (%.3f) %s\n", p, ar, ref_logits[ar], r.token, r.logit, ok ? "" : "<-- differs");
      }
      std::printf("production path: top-1 agreement %d/%zu\n", agree, ids.size());
      return agree == static_cast<int>(ids.size()) ? 0 : 1;
    }
    for (int pass = 0; pass < 2; ++pass) {
      const bool feed = pass == 0;
      if ((feed && !do_feed) || (!feed && !do_chain)) continue;
      core.reset_state();
      ref::State state;
      if (reference) state = reference->new_state();
      DecodeExec* ep = &core.parity_exec(false, HeadMode::Logits, false);
      DecodePlan* dpp = ep->dp.get();
      auto run = [&](int first, int last) {
        auto recs = ep->ex->recorders(static_cast<size_t>(first), static_cast<size_t>(last));
        core.submitter().submit(recs, 0);
        core.submitter().wait_poll(0);
      };
      auto rd = [&](const char* name, size_t n) {
        std::vector<float> v = to_floats(ep->ws->read(name));
        v.resize(n);
        return v;
      };
      auto wr = [&](const char* name, const float* p, size_t n) { ep->ws->write(name, p, n * 4); };
      auto range = [&](const std::string& pre) {
        auto r = dpp->stage_range(pre);
        if (r.first < 0) fail("no stage with prefix '%s'", pre.c_str());
        return r;
      };
      Stat s_gdn_attn, s_attn_attn, s_ffn, s_ple, s_swap;
      int route_swaps = 0;
      std::map<int, Stat> by_layer_a, by_layer_f;
      std::map<std::string, Stat> tapstat;   // --detail-all: worst / mean error per tap kind (feed mode: the half's inputs are the reference's)
      int kl_n = 0, top1_ok = 0;
      double kl_sum = 0, kl_max = 0, logit_diff_max = 0;
      std::vector<float> ref_logits(ref::kVocab);
      const std::string filter = (detail >= 0 || detail_all) ? ".*" : "(res\\.after|^hc_init$|^head\\.x$|ffn\\.top8)";
      std::printf("\n=== %s mode ===\n", feed ? "feed (per block alone)" : "chained (no injection)");
      for (size_t p = 0; p < ids.size(); ++p) {
        const bool last_pos = p + 1 == ids.size();
        if (!pos_set.empty() && !pos_set.count(p)) {   // a position outside --positions: the production plan, no head (the state must advance)
          core.step(static_cast<uint32_t>(ids[p]), HeadMode::None);
          continue;
        }
        ep = &core.parity_exec(p >= 2051, HeadMode::Logits, false);   // the indexer plan from position 2,051 (GpuCore::use_sparse)
        dpp = ep->dp.get();
        TapMap tm;
        bool have_ref_logits = true;
        if (reference) {
          ref::Taps taps(filter);
          reference->step(state, ids[p], (no_logits && !last_pos) ? nullptr : ref_logits.data(), &taps);
          tm = TapMap(taps);
        } else {
          tm = TapMap::from_dump(dump_dir, static_cast<int>(p));
          std::string lf = strf("%s/logits/p%06zu.f32", dump_dir.c_str(), p);
          std::string raw;
          FILE* f = std::fopen(lf.c_str(), "rb");
          if (f) {
            std::fclose(f);
            raw = slurp(lf);
            std::memcpy(ref_logits.data(), raw.data(), std::min(raw.size(), ref_logits.size() * 4));
          } else {
            have_ref_logits = false;
          }
        }
        core.write_step_row(static_cast<uint32_t>(ids[p]));
        core.set_position(*ep, static_cast<uint32_t>(p));
        auto st0 = range("start.");
        run(st0.first, st0.second);
        {
          std::vector<float> r = rd("R", 8192);
          Err er = compare(r.data(), tm.get("hc_init", 8192), 8192);
          if (er.max_rel > 1e-5) std::printf("  pos %zu: embedding hc_init differs: %.3g\n", p, er.max_rel);
        }
        for (int il = 0; il <= stop_after; ++il) {
          const std::string L = strf("L%d.", il);
          const bool gdn = dpp->stage_index(strf("L%d.gdn.write", il)) >= 0;
          const char* Rn = il == 0 ? "R" : "R2";
          auto all = range(L);
          const int attn_w = dpp->stage_index(strf("L%d.%s.write", il, gdn ? "gdn" : "attn"));
          const int ffn_start = dpp->stage_index(strf("L%d.hc_ffn.norm", il));
          if (il == 1) {
            auto pm = range("L1.ple_mix");
            if (feed) wr("R", tm.get("L0.res.after_ffn", 8192), 8192);
            run(pm.first, pm.second);
            Err er = compare(rd("R2", 8192).data(), tm.get("L1.res.after_ple", 8192), 8192);
            s_ple.add(er);
            if (feed) wr("R2", tm.get("L1.res.after_ple", 8192), 8192);
            run(pm.second + 1, attn_w);
          } else {
            if (feed && il >= 2) wr("R2", tm.get(strf("L%d.res.after_ffn", il - 1), 8192), 8192);
            run(all.first, attn_w);
          }
          Err ea = compare(rd(Rn, 8192).data(), tm.get(strf("L%d.res.after_attn", il), 8192), 8192);
          (gdn ? s_gdn_attn : s_attn_attn).add(ea);
          by_layer_a[il].add(ea);
          if (feed) wr(Rn, tm.get(strf("L%d.res.after_attn", il), 8192), 8192);
          run(ffn_start, all.second);
          Err ef = compare(rd(Rn, 8192).data(), tm.get(strf("L%d.res.after_ffn", il), 8192), 8192);
          // the routing: a different expert set (a near tie of two router logits resolved the other way) is a discrete jump, not an arithmetic error
          bool same_route = true;
          {
            std::vector<uint8_t> gi = ep->ws->read("moe.ids");
            const int32_t* ri = reinterpret_cast<const int32_t*>(tm.get(strf("L%d.ffn.top8", il), 8));
            uint32_t g[8];
            std::memcpy(g, gi.data(), 32);
            for (int a = 0; a < 8 && same_route; ++a) {
              bool found = false;
              for (int b = 0; b < 8; ++b) found |= static_cast<int32_t>(g[a]) == ri[b];
              same_route = found;
            }
          }
          if (same_route) {
            s_ffn.add(ef);
            by_layer_f[il].add(ef);
          } else {
            ++route_swaps;
            if (ef.rms_rel > 0.01) s_swap.add(ef);
          }
          if (detail_all || (detail == il && p + 1 == ids.size())) {
            if (!detail_all) std::printf("  detail block %d at the last position: attn half max-rel %.3g rms-rel %.3g, ffn half max-rel %.3g rms-rel %.3g\n", il, ea.max_rel, ea.rms_rel, ef.max_rel, ef.rms_rel);
            auto cmp = [&](const char* gname, const std::string& tname, size_t n, double scale = 1.0) {
              if (!tm.has(tname)) return;
              std::vector<float> g = rd(gname, n);
              for (float& x : g) x = static_cast<float>(x * scale);
              Err d = compare(g.data(), tm.get(tname, n), n);
              if (detail_all) {
                tapstat[std::string(gdn ? "gdn-layer " : "attn-layer ") + gname + " <- " + tname.substr(tname.find('.') + 1)].add(d);
              } else {
                std::printf("    %-12s vs %-28s max-rel %.3g rms-rel %.3g\n", gname, tname.c_str(), d.max_rel, d.rms_rel);
              }
            };
            cmp("x", strf("L%d.hc_ffn.x", il), 2048);
            cmp("hc.lo", strf("L%d.hc_ffn.z", il), 260, 0.25);
            cmp("moe.logits", strf("L%d.ffn.router_logits", il), 256);
            cmp("sh.out", strf("L%d.ffn.sh_out", il), 2048);
            if (gdn) {
              cmp("ba", strf("L%d.gdn.ba", il), 64);
            } else {
              cmp("qraw", strf("L%d.attn.qfull", il), 8192);
              cmp("kraw", strf("L%d.attn.k_proj", il), 512);
            }
          }
          if (!feed && (il % 8 == 7 || il == stop_after) && last_pos) std::printf("  chained pos %zu block %2d: rms-rel after ffn %.3g\n", p, il, ef.rms_rel);
        }
        if (stop_after == 39 && !no_logits && have_ref_logits) {
          if (feed) wr("R2", tm.get("L39.res.after_ffn", 8192), 8192);
          auto hd = range("head.");
          run(hd.first, hd.second);
          std::vector<float> lg = to_floats(ep->ws->read("logits"));
          // KL(ref || gpu), top-1
          double mr = -1e300, mg = -1e300;
          size_t ar = 0, ag = 0;
          for (size_t i = 0; i < lg.size(); ++i) {
            if (ref_logits[i] > mr) mr = ref_logits[i], ar = i;
            if (lg[i] > mg) mg = lg[i], ag = i;
          }
          double zr = 0, zg = 0;
          for (size_t i = 0; i < lg.size(); ++i) zr += std::exp(ref_logits[i] - mr), zg += std::exp(lg[i] - mg);
          double kl = 0, dm = 0;
          for (size_t i = 0; i < lg.size(); ++i) {
            double pr = std::exp(ref_logits[i] - mr) / zr;
            if (pr > 0) kl += pr * ((ref_logits[i] - mr - std::log(zr)) - (lg[i] - mg - std::log(zg)));
            dm = std::max(dm, std::fabs(double(lg[i]) - double(ref_logits[i])));
          }
          ++kl_n;
          kl_sum += kl;
          kl_max = std::max(kl_max, kl);
          logit_diff_max = std::max(logit_diff_max, dm);
          if (ar == ag) ++top1_ok;
          if (last_pos || p < 3) std::printf("  pos %zu logits: top-1 ref %zu gpu %zu, KL %.4g, max |dlogit| %.3g (max logit %.2f)\n", p, ar, ag, kl, dm, mr);
        }
        core.seq().pos = static_cast<uint32_t>(p + 1);
      }
      auto line = [&](const char* name, const Stat& s) { std::printf("  %-26s n=%-4d worst max-rel %9.3g   worst rms-rel %9.3g   mean rms-rel %9.3g\n", name, s.n, s.worst_max, s.worst_rms, s.mean_rms()); };
      std::printf("\nper block kind (%s):\n", feed ? "each block alone, reference residual injected" : "chained, error accumulates");
      line("PLE injection (block 1)", s_ple);
      line("GDN mixer half (30 layers)", s_gdn_attn);
      line("attention mixer half (10)", s_attn_attn);
      line("FFN half, same experts", s_ffn);
      std::printf("  FFN halves where the GPU picked another expert set than the reference: %d of %d (error of those: n=%d, worst rms-rel %.3g)\n", route_swaps, s_ffn.n + route_swaps, s_swap.n, s_swap.worst_rms);
      std::printf("per layer, worst rms-rel over positions:  (attn half / ffn half)\n");
      for (auto& kv : by_layer_a) std::printf("%s L%-2d %.3g / %.3g", (kv.first % 5 == 0) ? "\n  " : "  ", kv.first, kv.second.worst_rms, by_layer_f[kv.first].worst_rms);
      std::printf("\n");
      std::printf("per layer, MEAN rms-rel over positions (attn half / ffn half; n positions %d):\n", by_layer_a.empty() ? 0 : by_layer_a.begin()->second.n);
      for (auto& kv : by_layer_a) std::printf("%s L%-2d %.3g / %.3g", (kv.first % 5 == 0) ? "\n  " : "  ", kv.first, kv.second.mean_rms(), by_layer_f[kv.first].mean_rms());
      std::printf("\n");
      if (detail_all) {
        std::printf("per tap kind (GPU workspace buffer <- reference tap), all layers and positions:\n");
        for (auto& kv : tapstat) std::printf("  %-52s n=%-5d worst max-rel %9.3g  worst rms-rel %9.3g  mean rms-rel %9.3g\n", kv.first.c_str(), kv.second.n, kv.second.worst_max, kv.second.worst_rms, kv.second.mean_rms());
      }
      if (kl_n)
        std::printf("logits over %d positions: top-1 agreement %d/%d, mean KL %.4g, max KL %.4g, max |dlogit| %.3g\n", kl_n, top1_ok, kl_n, kl_sum / kl_n, kl_max, logit_diff_max);
      if (!feed && kl_n && (double(top1_ok) / kl_n < 0.85 || kl_sum / kl_n > 0.05)) {
        std::printf("FAIL: chained logits: top-1 agreement %d/%d, mean KL %.4g\n", top1_ok, kl_n, kl_sum / kl_n);
        return 1;
      }
      if (feed) {
        const double worst = std::max({s_gdn_attn.worst_rms, s_attn_attn.worst_rms, s_ffn.worst_rms, s_ple.worst_rms});
        if (worst > tol) {
          std::printf("FAIL: a feed-mode block error of %.3g exceeds the tolerance %.3g\n", worst, tol);
          return 1;
        }
      }
    }
    std::printf("OK\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-gpuparity: %s\n", e.what());
    return 1;
  }
}
