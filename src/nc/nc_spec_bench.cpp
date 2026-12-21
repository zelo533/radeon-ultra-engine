// rue-ncgpu spec / mtpacc: measurements for speculative decoding on the Mistral 5 Nano card engine (research/m5n/SPEC.md).
//
//   spec:   chat prompts (code, edit of a file, chat, thinking) built with the model's own template, each at about --short and
//           --long prompt tokens (a source or documentation file of --src fills the prompt to that size); per repetition, every
//           prompt runs with every drafter configuration in turn (interleaved), greedy, -n tokens or to the end of the turn.
//           Prints one SPEC line per run and a summary with medians; the token hash of every drafted run must equal the plain
//           run of the same repetition (bit-identity is checked inside one process: the engine is not bit-stable across processes).
//   mtpacc: the acceptance of the model's own MTP block as a drafter, without an MTP kernel on the card: the trunk runs on the
//           card (step with taps: result_norm per position), the MTP block on the host (nc_ref::Reference::draft_step, its own
//           attention cache over the whole sequence); per generated position, depth 1..D drafts are compared with the trunk's
//           greedy tokens.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/serve_sampler.hpp"
#include "gguf/gguf.hpp"
#include "nc/nc_core.hpp"
#include "nc/nc_spec.hpp"
#include "ref/nc_ref.hpp"
#include "server/backend.hpp"
#include "tok/chat_format.hpp"
#include "tok/tokenizer.hpp"

namespace rue::nc {

namespace {

uint64_t fnv(const std::vector<int32_t>& v, size_t from) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = from; i < v.size(); ++i) h = (h ^ static_cast<uint64_t>(v[i])) * 1099511628211ull;
  return h;
}

std::string read_file(const std::string& p) {
  std::ifstream f(p);
  if (!f) fail("cannot read %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct PromptSpec {
  std::string name, file;
  server::Effort effort;
  std::string before, after;   // the message: before + <file text> + after
};

struct Prompt {
  std::string name;
  int target = 0;
  std::vector<int32_t> ids;
};

// The file text cut at a line end so that the whole prompt has about `target` tokens.
Prompt build_prompt(const tok::Tokenizer& tk, const PromptSpec& ps, const std::string& text, int target) {
  auto make = [&](size_t chars) {
    size_t cut = std::min(chars, text.size());
    if (cut < text.size()) {
      const size_t nl = text.rfind('\n', cut);
      if (nl != std::string::npos && nl > 0) cut = nl + 1;
    }
    server::ChatRequest req;
    server::ChatMessage m;
    m.role = server::Role::User;
    m.content = ps.before + text.substr(0, cut) + ps.after;
    req.messages.push_back(m);
    req.effort = ps.effort;
    return tok::build_mistral_prompt(tk, req).ids;
  };
  size_t chars = static_cast<size_t>(target) * 3;
  std::vector<int32_t> ids;
  for (int it = 0; it < 6; ++it) {
    ids = make(chars);
    const double r = static_cast<double>(target) / static_cast<double>(std::max<size_t>(ids.size(), 1));
    if (std::fabs(r - 1.0) < 0.03) break;
    chars = static_cast<size_t>(static_cast<double>(chars) * r);
  }
  Prompt p;
  p.name = ps.name;
  p.target = target;
  p.ids = ids;
  return p;
}

std::vector<PromptSpec> prompt_specs() {
  return {
      {"code", "src/nc/nc_experts.cpp", server::Effort::Low,
       "Here is a C++ source file from a project I work on:\n\n```cpp\n",
       "```\n\nWrite a new, self-contained C++20 class `LruIndex` in the same style: a fixed-capacity LRU map from uint32_t keys to "
       "slot numbers with O(1) touch, insert and evict, and a short unit test in main(). Give only the code."},
      {"edit", "src/nc/nc_hostmoe.cpp", server::Effort::Low,
       "Here is a C++ source file:\n\n```cpp\n",
       "```\n\nRepeat the whole file exactly, character for character, with one change only: rename the namespace `rue` to `ultra` "
       "everywhere. Output only the file in one code block, no explanation."},
      {"chat", "README.md", server::Effort::Low, "Here is the README of a project:\n\n",
       "\n\nA friend who is not a programmer asks me what this project is good for. Explain it to them in plain words, in a few "
       "friendly paragraphs, and mention what kind of computer they would need."},
      {"think", "docs/ARCHITECTURE.md", server::Effort::High, "Background reading:\n\n",
       "\n\nUnrelated puzzle: three boxes are labelled apples, oranges and mixed, and every label is wrong. You may take one fruit "
       "from one box without looking inside. Which box do you pick from, and how do you then relabel all three boxes? Reason it "
       "through step by step."},
      // long-context prompts (only when --only names them): the file is $RUE_M5N_LONG_DIR/<name>.txt (default <src>/data)
      {"lprose", "@prose", server::Effort::Low, "Here is a long excerpt of a novel:\n\n",
       "\n\nSummarize what happens in the last chapter of the excerpt above in a few paragraphs."},
      {"lcode", "@code", server::Effort::Low, "Here are the source files of a project:\n\n```cpp\n",
       "```\n\nRepeat the last 80 lines of the code above exactly, character for character, in one code block, no explanation."},
  };
}

struct Config {
  std::string name;
  DraftKind draft = DraftKind::None;
  int k = 4, copy_min = 4;
  std::vector<std::pair<int, int>> ladder;
  bool sampled = false;
};

double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ','))
    if (!t.empty()) v.push_back(std::stoi(t));
  return v;
}

}  // namespace

// configs: "none,copy:4:4,copy:2:4" (kind:k:copy_min); a trailing "s" (copy:4:4s, nones) = sampled (temperature 0.7, top_k 20,
// top_p 0.95, seed 7; only the speed and the acceptance compare, the RNG use differs from the plain run)
int spec_bench(NcCore& core, const std::string& model, const std::string& src, const std::string& configs_s, const std::string& sizes_s,
               const std::string& only, int n_gen, int reps) {
  gguf::File f = gguf::File::open(model);
  tok::Tokenizer tk = tok::Tokenizer::load(f);
  std::vector<Config> cfgs;
  {
    std::stringstream ss(configs_s);
    std::string t;
    while (std::getline(ss, t, ',')) {
      if (t.empty()) continue;
      Config c;
      c.name = t;
      if (t.back() == 's') {
        c.sampled = true;
        t.pop_back();
      }
      std::vector<std::string> parts;
      std::stringstream ps(t);
      std::string p;
      while (std::getline(ps, p, ':')) parts.push_back(p);
      if (parts[0] == "ladder") {   // ladder:8-2/16-4/32-7
        if (parts.size() < 2) fail("spec: ladder needs MATCH-DRAFTS/...");
        std::string l = parts[1];
        for (char& ch : l) ch = ch == '-' ? ':' : ch == '/' ? ',' : ch;
        c.draft = DraftKind::Copy;
        c.ladder = parse_ladder(l);
      } else {
        c.draft = parse_draft(parts[0]);
        if (parts.size() > 1) c.k = std::stoi(parts[1]);
        if (parts.size() > 2) c.copy_min = std::stoi(parts[2]);
      }
      cfgs.push_back(c);
    }
  }
  if (cfgs.empty()) fail("spec: no configuration");
  std::vector<Prompt> prompts;
  for (const PromptSpec& ps : prompt_specs()) {
    const bool listed = ("," + only + ",").find("," + ps.name + ",") != std::string::npos;
    if (only.empty() ? ps.file[0] == '@' : !listed) continue;
    const std::string text = ps.file[0] == '@' ? read_file(env_str("RUE_M5N_LONG_DIR", src + "/data") + "/" + ps.file.substr(1) + ".txt")
                                               : read_file(src + "/" + ps.file);
    for (int target : parse_ints(sizes_s)) {
      Prompt p = build_prompt(tk, ps, text, target);
      if (static_cast<int>(p.ids.size()) + n_gen + 16 > core.n_ctx()) fail("spec: prompt %s/%d does not fit the context", p.name.c_str(), target);
      std::printf("prompt %s/%d: %zu tokens\n", p.name.c_str(), target, p.ids.size());
      prompts.push_back(std::move(p));
    }
  }
  std::fflush(stdout);
  struct Res {
    std::vector<double> tps, alen, tpc;
    std::vector<uint64_t> hash;
    std::vector<int> ntok;
    uint64_t drafted = 0, accepted = 0, windows = 0, steps = 0;
    std::vector<uint64_t> hist;
    int hash_diff = 0;
    uint64_t bw[SpecStats::kBuckets] = {}, bd[SpecStats::kBuckets] = {}, ba[SpecStats::kBuckets] = {};
    uint64_t wmiss = 0, wunion = 0;
  };
  std::map<std::string, Res> res;   // prompt/size|config
  int total_diff = 0;
  for (int rep = 0; rep < reps; ++rep) {
    for (const Prompt& p : prompts) {
      uint64_t plain_hash = 0;
      bool have_plain = false;
      for (const Config& c : cfgs) {
        core.reset();
        const double t0 = now_s();
        core.prefill(p.ids.data(), static_cast<int>(p.ids.size()) - 1);
        const double t1 = now_s();
        core.reset_stats();
        std::vector<int32_t> text = p.ids;
        engine::SamplingParams sp;
        if (c.sampled) {
          sp.temperature = 0.7f;
          sp.top_k = 20;
          sp.top_p = 0.95f;
          sp.seed = 7;
        }
        engine::Sampler sampler(sp);
        SpecOptions so;
        so.draft = c.draft;
        so.k = c.k;
        so.copy_min = c.copy_min;
        so.ladder = c.ladder;
        SpecDecoder dec(core, so);
        int n_stop = 0;
        dec.run(text, sampler, n_gen, [&](int32_t t) {
          if (tk.is_eog(t)) {
            ++n_stop;
            return SpecDecoder::Emit::Drop;
          }
          return SpecDecoder::Emit::Keep;
        });
        const double t2 = now_s();
        const int made = static_cast<int>(text.size() - p.ids.size());
        const SpecStats& st = dec.stats();
        const uint64_t h = fnv(text, p.ids.size());
        const double tps = made / std::max(1e-9, t2 - t1);
        const double cycles = static_cast<double>(st.windows + st.steps);
        std::string key = p.name + "/" + std::to_string(p.target) + "|" + c.name;
        Res& r = res[key];
        r.tps.push_back(tps);
        r.alen.push_back(st.mean_accept_len());
        r.tpc.push_back(cycles > 0 ? made / cycles : 0.0);
        r.hash.push_back(h);
        r.ntok.push_back(made);
        r.drafted += st.drafted;
        r.accepted += st.accepted;
        r.windows += st.windows;
        r.steps += st.steps;
        if (r.hist.size() < st.kept_hist.size()) r.hist.resize(st.kept_hist.size());
        for (size_t i = 0; i < st.kept_hist.size(); ++i) r.hist[i] += st.kept_hist[i];
        for (int i = 0; i < SpecStats::kBuckets; ++i) {
          r.bw[i] += st.b_windows[i];
          r.bd[i] += st.b_drafted[i];
          r.ba[i] += st.b_accepted[i];
        }
        r.wmiss += core.timing().window_misses;
        r.wunion += core.timing().window_miss_union;
        std::string same = "-";
        if (!c.sampled && c.draft == DraftKind::None && !have_plain) {
          plain_hash = h;
          have_plain = true;
          same = "ref";
        } else if (!c.sampled && have_plain) {
          same = h == plain_hash ? "same" : "DIFF";
          if (h != plain_hash) {
            ++r.hash_diff;
            ++total_diff;
          }
        }
        const NcTiming& tmg = core.timing();
        std::printf("SPEC rep %d %s/%d %-10s: fill %zu in %.2f s; %d tokens%s in %.3f s = %.2f tok/s; windows %llu steps %llu drafted %llu "
                    "accepted %llu (%.1f %%), %.2f tokens per window, %.2f per cycle; window %.1f ms, step %.1f ms, draft %.2f ms; "
                    "window host misses %llu, distinct per layer %llu; fnv1a %016llx %s\n",
                    rep, p.name.c_str(), p.target, c.name.c_str(), p.ids.size() - 1, t1 - t0, made, n_stop ? " (end of turn)" : "", t2 - t1, tps,
                    static_cast<unsigned long long>(st.windows), static_cast<unsigned long long>(st.steps),
                    static_cast<unsigned long long>(st.drafted), static_cast<unsigned long long>(st.accepted),
                    st.drafted ? 100.0 * st.accepted / st.drafted : 0.0, st.mean_accept_len(), cycles > 0 ? made / cycles : 0.0,
                    st.windows ? st.window_ms / st.windows : 0.0, st.steps ? st.step_ms / st.steps : 0.0, st.draft_ms,
                    static_cast<unsigned long long>(tmg.window_misses), static_cast<unsigned long long>(tmg.window_miss_union),
                    static_cast<unsigned long long>(h), same.c_str());
        if (rep == 0 && c.draft == DraftKind::None && !c.sampled) {
          std::string s = tk.decode(text.data() + p.ids.size(), std::min<size_t>(made, 48));
          for (char& ch : s)
            if (ch == '\n') ch = ' ';
          std::printf("  text %s/%d: %s\n", p.name.c_str(), p.target, s.c_str());
        }
        std::fflush(stdout);
      }
    }
  }
  std::printf("\nSUMMARY (medians over %d repetitions)\n", reps);
  for (const Prompt& p : prompts) {
    double base = 0;
    for (const Config& c : cfgs) {
      const Res& r = res[p.name + "/" + std::to_string(p.target) + "|" + c.name];
      const double m = median(r.tps);
      const bool is_ref = c.draft == DraftKind::None && !c.sampled && base == 0;
      if (is_ref) base = m;
      double lo = *std::min_element(r.tps.begin(), r.tps.end()), hi = *std::max_element(r.tps.begin(), r.tps.end());
      std::string hist;
      for (size_t i = 0; i < r.hist.size(); ++i) hist += (i ? "," : "") + std::to_string(r.hist[i]);
      bool hashes_equal = std::all_of(r.hash.begin(), r.hash.end(), [&](uint64_t h) { return h == r.hash[0]; });
      std::printf("SUM %s/%d %-10s: %.2f tok/s (spread %.1f %%) %+.1f %% vs none; %d tokens; %.2f tokens per window, %.2f per cycle, "
                  "drafted %llu accepted %.1f %%; kept hist [%s]; hash vs plain: %s; hashes over reps %s\n",
                  p.name.c_str(), p.target, c.name.c_str(), m, m > 0 ? 100.0 * (hi - lo) / m : 0.0, base > 0 ? 100.0 * (m / base - 1.0) : 0.0,
                  r.ntok.empty() ? 0 : r.ntok[0], median(r.alen), median(r.tpc), static_cast<unsigned long long>(r.drafted),
                  r.drafted ? 100.0 * r.accepted / r.drafted : 0.0, hist.c_str(),
                  c.sampled ? "n/a (sampled)" : (is_ref ? "ref" : (r.hash_diff ? "DIFF" : "identical")),
                  hashes_equal ? "equal" : "differ");
      if (r.drafted) {
        static const char* bn[SpecStats::kBuckets] = {"1-3", "4-5", "6-7", "8-11", "12-15", "16-31", "32-63", "64+"};
        std::string bs;
        for (int i = 0; i < SpecStats::kBuckets; ++i) {
          if (!r.bw[i]) continue;
          char t[96];
          std::snprintf(t, sizeof t, " %s: %llu windows, %.1f %% of %llu drafts", bn[i], static_cast<unsigned long long>(r.bw[i]),
                        r.bd[i] ? 100.0 * r.ba[i] / r.bd[i] : 0.0, static_cast<unsigned long long>(r.bd[i]));
          bs += t;
        }
        std::printf("    by match length:%s; window host misses %llu, distinct per layer %llu (%.1f %%)\n", bs.c_str(),
                    static_cast<unsigned long long>(r.wmiss), static_cast<unsigned long long>(r.wunion), r.wmiss ? 100.0 * r.wunion / r.wmiss : 0.0);
      }
    }
  }
  std::printf("SPEC total hash differences against the plain run of the same repetition: %d\n", total_diff);
  return total_diff ? 1 : 0;
}

// MTP acceptance: the trunk on the card, the MTP block on the host (CPU reference). depth D: from h (result_norm of the trunk
// at position t, after it read token t) and the token t+1, the MTP predicts t+2; deeper rows chain its own h_out and its own
// prediction (as a drafter does). Accepted length per position: the number of leading draft rows equal to the trunk's tokens.
int mtp_accept(NcCore& core, const std::string& model, const std::string& src, const std::string& sizes_s, const std::string& only,
               int n_gen, int depth, int threads) {
  gguf::File f = gguf::File::open(model);
  tok::Tokenizer tk = tok::Tokenizer::load(f);
  ref::nc::Options ro;
  ro.threads = threads;
  ro.attn_threads = threads;
  ro.n_ctx = core.n_ctx();
  auto R = ref::nc::Reference::load(model, ro);
  if (!R->config().has_mtp) fail("mtpacc: the model has no MTP block");
  const int E = core.config().n_embd, V = core.config().n_vocab;
  depth = std::clamp(depth, 1, 4);
  std::printf("mtpacc: MTP block on the host (%d threads), depth %d\n", threads, depth);
  for (const PromptSpec& ps : prompt_specs()) {
    const bool listed = ("," + only + ",").find("," + ps.name + ",") != std::string::npos;
    if (only.empty() ? ps.file[0] == '@' : !listed) continue;
    const std::string text = ps.file[0] == '@' ? read_file(env_str("RUE_M5N_LONG_DIR", src + "/data") + "/" + ps.file.substr(1) + ".txt")
                                               : read_file(src + "/" + ps.file);
    for (int target : parse_ints(sizes_s)) {
      Prompt p = build_prompt(tk, ps, text, target);
      const int P = static_cast<int>(p.ids.size());
      core.reset();
      core.set_taps(true);
      ref::nc::MtpState ms = R->new_mtp_state();
      std::vector<float> h(E), h_out(E), h_tmp(E), lg(V);
      std::vector<int32_t> seq = p.ids;
      const double t0 = now_s();
      // the trunk reads every prompt token; the MTP block reads (token t+1, h_t) for every t (its cache covers the prompt)
      int32_t g = -1;
      std::vector<int32_t> gen;
      // drafts made at position t (after the trunk read token t and produced g_t = token t+1): rows predict t+2 .. t+1+D
      std::vector<std::vector<int32_t>> drafts;
      double mtp_ms = 0;
      for (int t = 0; t < P + n_gen; ++t) {
        const int32_t tok_t = seq[static_cast<size_t>(t)];
        g = core.step(tok_t, true);
        std::copy(core.tap_result_norm(), core.tap_result_norm() + E, h.begin());
        const int32_t next = t + 1 < P ? seq[static_cast<size_t>(t + 1)] : g;
        if (t + 1 >= P) {
          if (tk.is_eog(g) || static_cast<int>(gen.size()) >= n_gen) break;
          seq.push_back(g);
          gen.push_back(g);
        }
        // MTP row 1 consumes (next, h_t): its cache position is t + 1 ... llama.cpp feeds the MTP the same positions
        const double tm = now_s();
        std::vector<int32_t> d;
        if (t + 1 >= P) {
          // the drafts are made on a copy of the MTP state for rows 2..D; row 1 is the real one (kept in the cache)
          R->draft_step(ms, next, h.data(), lg.data(), h_out.data());
          int32_t a = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
          d.push_back(a);
          if (depth > 1) {
            ref::nc::MtpState ms2 = ms;
            std::vector<float> hh = h_out;
            for (int r = 1; r < depth; ++r) {
              R->draft_step(ms2, a, hh.data(), lg.data(), h_tmp.data());
              hh = h_tmp;
              a = static_cast<int32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
              d.push_back(a);
            }
          }
        } else {
          R->draft_step(ms, next, h.data(), nullptr, h_out.data());
        }
        mtp_ms += (now_s() - tm) * 1000.0;
        if (t + 1 >= P) drafts.push_back(d);
      }
      core.set_taps(false);
      // drafts[i] was made after the trunk produced gen[i]; its rows predict gen[i+1], gen[i+2], ...
      std::vector<uint64_t> hist(static_cast<size_t>(depth) + 1, 0);
      std::vector<uint64_t> row_ok(static_cast<size_t>(depth), 0), row_n(static_cast<size_t>(depth), 0);
      uint64_t positions = 0;
      for (size_t i = 0; i + 1 < gen.size() && i < drafts.size(); ++i) {
        int a = 0;
        bool alive = true;
        for (int r = 0; r < depth && i + 1 + r < gen.size(); ++r) {
          const bool ok = drafts[i][static_cast<size_t>(r)] == gen[i + 1 + r];
          if (alive) {
            ++row_n[static_cast<size_t>(r)];
            if (ok) ++row_ok[static_cast<size_t>(r)];
          }
          if (alive && ok) ++a;
          else alive = false;
        }
        ++hist[static_cast<size_t>(a)];
        ++positions;
      }
      std::string hs, rs;
      double mean = 0;
      for (int a = 0; a <= depth; ++a) {
        hs += (a ? "," : "") + std::to_string(hist[static_cast<size_t>(a)]);
        mean += a * static_cast<double>(hist[static_cast<size_t>(a)]);
      }
      for (int r = 0; r < depth; ++r) {
        char b[64];
        std::snprintf(b, sizeof b, "%s%.1f %%", r ? ", " : "", row_n[r] ? 100.0 * row_ok[r] / row_n[r] : 0.0);
        rs += b;
      }
      std::printf("MTPACC %s/%d: prompt %d, %zu generated (%.1f s, MTP on host %.1f ms per row-1 step); accepted drafts per window at "
                  "depth %d: mean %.2f, hist [%s]; per row (given the rows before it were right): %s\n",
                  p.name.c_str(), target, P, gen.size(), now_s() - t0, mtp_ms / std::max(1, P + static_cast<int>(gen.size())), depth,
                  positions ? mean / positions : 0.0, hs.c_str(), rs.c_str());
      std::fflush(stdout);
    }
  }
  return 0;
}

}  // namespace rue::nc
