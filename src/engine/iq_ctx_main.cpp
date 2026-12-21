// rue-iq: the multiple-choice "intelligence" test (tools/iq: four options, one letter, reasoning off) asked in-process through the GPU engine, with a long reference text in front of every question.
//
//   rue-iq --questions Q1.jsonl[,Q2.jsonl] --out OUT.jsonl [--kv FORMAT] [--cells N] [--filler FILE --filler-tokens M] [--read batched|steps] [--limit N] [--shots 0|6]
//
// Why not `rue serve`: the server has no log-probabilities (a smooth score needs them) and it reads a whole prompt again when the previous request is not its prefix, so a 100,000-token
// text in front of 1,227 questions would be read 1,227 times. Here the text (system message + the six example turns) is read ONCE, the sequence state after it is snapshotted (SeqState::snapshot,
// one device copy of about 100 MiB) and restored before every question; the K / V cells of the text stay on the card (cell p is rewritten only by the question that reaches it, and a question
// that is shorter than the previous one never reads the stale cells: the sparse attention reads cells below the question's own position only). The question is read by the batched prompt read like
// any prompt, one decode step with the logits gives the answer: the probability of the correct letter among A-D (softmax over the four letter logits), whether it is the largest, and the
// probability mass the four letters hold of the whole vocabulary.
//
// --read steps reads the text with decode steps instead of batched chunks: the same text, another float order (the control of the f16 noise floor).
// Questions: JSON lines {"q": text, "options": [4 strings], "answer": "A".."D", "id": n, ...} (the format of ~/compute/llm/bench/iq).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "gguf/gguf.hpp"
#include "engine/gpu_prefill.hpp"
#include "json/json.hpp"
#include "tok/chat.hpp"
#include "tok/tokenizer.hpp"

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

const char* kSystem = "You answer multiple-choice questions. Reply with exactly one capital letter, A, B, C or D, and nothing else: no working, no words, no punctuation.";
struct Shot { const char* q; const char* o[4]; const char* a; };
const Shot kShots[6] = {{"Which number is the largest?", {"12", "70", "45", "9"}, "B"},
                        {"What day of the week is it 10 days after a Monday?", {"Wednesday", "Friday", "Sunday", "Thursday"}, "D"},
                        {"Which word is a colour?", {"green", "quickly", "seven", "table"}, "A"},
                        {"What is the second smallest number in this list: 40, 12, 95, 33?", {"40", "12", "33", "95"}, "C"},
                        {"What is 19 x 21?", {"389", "399", "409", "379"}, "B"},
                        {"Which of these is a planet?", {"Sirius", "The Moon", "Andromeda", "Saturn"}, "D"}};

std::string show(const std::string& text, const std::vector<std::string>& opts) {
  std::string s = text;
  while (!s.empty() && (s.back() == ' ' || s.back() == '\n')) s.pop_back();
  size_t a = 0;
  while (a < s.size() && (s[a] == ' ' || s[a] == '\n')) ++a;
  s = s.substr(a) + "\n\n";
  for (size_t i = 0; i < 4; ++i) s += std::string(1, "ABCD"[i]) + ". " + opts[i] + "\n";
  return s + "\nAnswer:";
}

server::ChatRequest make_request(const std::string& filler, const std::string& q, const std::vector<std::string>& opts, int nshots) {
  server::ChatRequest r;
  r.effort = server::Effort::Off;
  server::ChatMessage sys;
  sys.role = server::Role::System;
  sys.content = filler.empty() ? std::string(kSystem) : "Reference text (it is not part of the questions; you may ignore it):\n\n" + filler + "\n\n" + kSystem;
  r.messages.push_back(sys);
  for (int i = 0; i < nshots; ++i) {
    server::ChatMessage u, a;
    u.role = server::Role::User;
    u.content = show(kShots[i].q, {kShots[i].o[0], kShots[i].o[1], kShots[i].o[2], kShots[i].o[3]});
    a.role = server::Role::Assistant;
    a.content = kShots[i].a;
    r.messages.push_back(u);
    r.messages.push_back(a);
  }
  server::ChatMessage u;
  u.role = server::Role::User;
  u.content = show(q, opts);
  r.messages.push_back(u);
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    std::string kv = "auto", qfiles, out = "iq.jsonl", filler_file, read = "batched", dump_filler;
    uint32_t cells = 131072, filler_tokens = 0, limit = 0, stride = 1;
    int nshots = 6;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("missing value after %s", a.c_str());
        return argv[++i];
      };
      if (a == "--kv") kv = val();
      else if (a == "--cells") cells = static_cast<uint32_t>(std::atol(val().c_str()));
      else if (a == "--questions") qfiles = val();
      else if (a == "--out") out = val();
      else if (a == "--filler") filler_file = val();
      else if (a == "--filler-tokens") filler_tokens = static_cast<uint32_t>(std::atol(val().c_str()));
      else if (a == "--read") read = val();
      else if (a == "--limit") limit = static_cast<uint32_t>(std::atol(val().c_str()));
      else if (a == "--stride") stride = static_cast<uint32_t>(std::atol(val().c_str()));
      else if (a == "--shots") nshots = std::atoi(val().c_str());
      else if (a == "--dump-filler") dump_filler = val();
      else fail("usage: rue-iq --questions Q.jsonl[,Q2.jsonl] --out OUT.jsonl [--kv FORMAT] [--cells N] [--filler FILE --filler-tokens M] [--read batched|steps] [--limit N] [--stride S] [--shots 0..6]");
    }
    if (!dump_filler.empty()) {   // only the text cut to --filler-tokens tokens, written to a file (the needle test uses the same text); no card
      gguf::File f = gguf::File::open(env_str("RUE_MODEL"));
      tok::Tokenizer tk0 = tok::Tokenizer::load(f);
      const std::string all = slurp(filler_file);
      size_t chars = std::min<size_t>(all.size(), static_cast<size_t>(filler_tokens) * 4);
      size_t n = 0;
      for (int it = 0; it < 8; ++it) {
        n = tk0.encode(all.substr(0, chars), false).size();
        if (n == filler_tokens || chars >= all.size()) break;
        chars = std::min<size_t>(all.size(), static_cast<size_t>(double(chars) * double(filler_tokens) / double(std::max<size_t>(n, 1))));
      }
      std::ofstream o(dump_filler, std::ios::binary);
      o << all.substr(0, chars);
      std::printf("wrote %zu characters = %zu tokens to %s\n", chars, n, dump_filler.c_str());
      return 0;
    }
    if (qfiles.empty()) fail("--questions is required");
    GpuCoreOptions go;
    go.kv_cells = cells;
    go.kv = kv;
    go.verbose = false;
    GpuCore core(go);
    GpuPrefill& pf = core.prefill();
    tok::Tokenizer tk = tok::Tokenizer::load(core.weights_file());
    std::printf("rue-iq: %s attention cache, %u cells, filler %s (%u tokens), text read %s\n", kv_format_name(core.kv_format()).c_str(), core.capacity(), filler_file.empty() ? "none" : filler_file.c_str(), filler_tokens,
                read.c_str());

    // questions
    struct Q { int64_t id; std::string q; std::vector<std::string> opts; char answer; };
    std::vector<Q> qs;
    for (size_t a = 0; a <= qfiles.size();) {
      size_t b = qfiles.find(',', a);
      if (b == std::string::npos) b = qfiles.size();
      std::ifstream f(qfiles.substr(a, b - a));
      if (!f) fail("cannot read %s", qfiles.substr(a, b - a).c_str());
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty()) continue;
        json::Value v = json::parse(line);
        Q q;
        q.id = v.get_int("id", int64_t(qs.size()));
        q.q = v.get_string("q");
        for (const json::Value& o : v.get_array("options")) q.opts.push_back(o.as_string());
        q.answer = v.get_string("answer", "A")[0];
        if (q.opts.size() == 4) qs.push_back(std::move(q));
      }
      a = b + 1;
      if (b == qfiles.size()) break;
    }
    if (stride > 1) { std::vector<Q> k; for (size_t i = 0; i < qs.size(); i += stride) k.push_back(qs[i]); qs.swap(k); }
    if (limit && qs.size() > limit) qs.resize(limit);
    std::printf("%zu questions\n", qs.size());

    // the text in front: cut to about `filler_tokens` tokens (4 characters a token to start, then corrected with the tokenizer)
    std::string filler;
    if (!filler_file.empty() && filler_tokens > 0) {
      const std::string all = slurp(filler_file);
      size_t chars = std::min<size_t>(all.size(), static_cast<size_t>(filler_tokens) * 4);
      for (int it = 0; it < 6; ++it) {
        const size_t n = tk.encode(all.substr(0, chars), false).size();
        if (n == filler_tokens || chars >= all.size()) break;
        chars = std::min<size_t>(all.size(), static_cast<size_t>(double(chars) * double(filler_tokens) / double(std::max<size_t>(n, 1))));
      }
      filler = all.substr(0, chars);
    }

    // the prompts, their common prefix
    tok::ChatOptions co;
    std::vector<std::vector<int32_t>> ids(qs.size());
    for (size_t i = 0; i < qs.size(); ++i) {
      const tok::ChatPrompt p = tok::build_chat_prompt(tk, make_request(filler, qs[i].q, qs[i].opts, nshots), co);
      ids[i].assign(p.ids.begin(), p.ids.end());
    }
    size_t P = ids[0].size();
    for (size_t i = 1; i < ids.size(); ++i) {
      size_t k = 0;
      while (k < P && k < ids[i].size() && ids[i][k] == ids[0][k]) ++k;
      P = k;
    }
    size_t longest = 0;
    for (const auto& v : ids) longest = std::max(longest, v.size());
    std::printf("common prefix %zu tokens, longest prompt %zu tokens\n", P, longest);
    if (longest + 8 > core.capacity()) fail("the longest prompt (%zu tokens) does not fit %u cells", longest, core.capacity());

    // letters
    int32_t letter[4];
    for (int i = 0; i < 4; ++i) {
      const std::vector<tok::Id> t = tk.encode(std::string(1, "ABCD"[i]), false);
      if (t.size() != 1) fail("the letter %c is not one token", "ABCD"[i]);
      letter[i] = t[0];
    }

    // read the common prefix once, snapshot
    core.reset_state();
    const double t0 = now_s();
    {
      std::vector<int32_t> pre(ids[0].begin(), ids[0].begin() + P);
      if (read == "steps") {
        for (size_t i = 0; i < P; ++i) core.step(static_cast<uint32_t>(pre[i]), HeadMode::None);
      } else {
        if (pf.feed(pre, 0, static_cast<uint32_t>(P)) != P) fail("prefill stopped early");
      }
    }
    std::printf("read %zu tokens in %.1f s (%.0f tok/s)\n", P, now_s() - t0, double(P) / (now_s() - t0));
    Snapshot pin;
    core.seq().snapshot(pin);

    std::FILE* fo = std::fopen(out.c_str(), "w");
    if (!fo) fail("cannot write %s", out.c_str());
    double sum_lp = 0, sum_mass = 0;
    size_t ok = 0, n = 0;
    const double t1 = now_s();
    for (size_t i = 0; i < qs.size(); ++i) {
      core.seq().restore(pin);
      const std::vector<int32_t>& t = ids[i];
      const size_t last = t.size() - 1;
      if (last - P >= pf.options().min_tokens) {
        if (pf.feed(t, static_cast<uint32_t>(P), static_cast<uint32_t>(last)) != last) fail("prefill stopped early");
      } else {
        for (size_t k = P; k < last; ++k) core.step(static_cast<uint32_t>(t[k]), HeadMode::None);
      }
      core.step(static_cast<uint32_t>(t[last]), HeadMode::Logits);
      const std::vector<float> lg = core.read_logits();
      // log-sum-exp over the vocabulary, the four letters, the largest entry
      double mx = -1e300;
      size_t arg = 0;
      for (size_t k = 0; k < lg.size(); ++k)
        if (lg[k] > mx) mx = lg[k], arg = k;
      double z = 0;
      for (float x : lg) z += std::exp(double(x) - mx);
      double pl[4], zl = 0, best = -1e300;
      int pick = 0;
      for (int k = 0; k < 4; ++k) {
        pl[k] = std::exp(double(lg[letter[k]]) - mx);
        zl += pl[k];
        if (lg[letter[k]] > best) best = lg[letter[k]], pick = k;
      }
      const int ans = qs[i].answer - 'A';
      const double p = std::max(1e-3, pl[ans] / zl), mass = zl / z;
      const bool right = pick == ans;
      ok += right;
      sum_lp += std::log(p);
      sum_mass += mass;
      ++n;
      std::fprintf(fo, "{\"id\": %lld, \"p\": %.9g, \"pick\": \"%c\", \"ok\": %s, \"mass\": %.4f, \"top\": %zu, \"lg\": [%.5f, %.5f, %.5f, %.5f]}\n", static_cast<long long>(qs[i].id), p, "ABCD"[pick], right ? "true" : "false", mass,
                   arg, double(lg[letter[0]]), double(lg[letter[1]]), double(lg[letter[2]]), double(lg[letter[3]]));
      if ((i + 1) % 100 == 0) { std::printf("  %zu / %zu  correct %zu  (%.1f s)\n", i + 1, qs.size(), ok, now_s() - t1); std::fflush(stdout); }
    }
    std::fclose(fo);
    std::printf("RESULT %s: n %zu correct %zu (%.2f %%) mean log p(correct) %.4f, mass on the letters %.1f %%  [%.1f s for the questions]\n", kv_format_name(core.kv_format()).c_str(), n, ok, 100.0 * double(ok) / double(n),
                sum_lp / double(n), 100.0 * sum_mass / double(n), now_s() - t1);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-iq: %s\n", e.what());
    return 1;
  }
}
