// rue-suffix-measure: how much of a recorded greedy answer the copy drafter (suffix automaton over prompt + emitted tokens) covers, and how
// well its proposals are accepted (docs/DESIGN-windows.md 7.3; no model, no GPU).
//
//   rue-suffix-measure --seq gen.json [--min-len 8] [--max 127] [--caps 8,16,32] [--noncyclic] [--name NAME]
//
// The sequence is gen.json of rue-policy-gen (prompt_ids + generated_ids): the decoder walks the generated part. At every anchor a (the last
// emitted token) the automaton holds tokens 0..a; the proposal is the continuation of the longest earlier match (length L >= min-len, most
// recent occurrence, at most `max` tokens). Walks, per window cap C (rows): copy window of min(proposals, C-1) proposals when a match >= min-len
// exists, else a plain step; the next anchor is a + n_acc + 1.
// Reports: static coverage (anchors with a match; first proposal right), the walk per cap (tokens per round, share of emitted tokens that came
// from accepted copy proposals, plain share), and acceptance by match-length bin and by proposal position.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/policy.hpp"
#include "draft/policy_json.hpp"
#include "draft/suffix.hpp"

using namespace rue;
using namespace rue::draft;

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
      std::string s = argv[i];
      if (s == "--noncyclic") { opt["noncyclic"] = "1"; continue; }
      if (s.rfind("--", 0) != 0 || i + 1 >= argc) fail("usage: rue-suffix-measure --seq gen.json [--min-len 8] [--max 127] [--caps 8,16,32] [--noncyclic] [--name N]");
      opt[s.substr(2)] = argv[++i];
    }
    auto get = [&](const char* k, const std::string& d) { return opt.count(k) ? opt[k] : d; };
    std::ifstream f(get("seq", ""));
    if (!f) fail("cannot read --seq");
    std::stringstream ss;
    ss << f.rdbuf();
    const JV j = parse_json(ss.str());
    std::vector<int32_t> S = j.get("prompt_ids")->ints();
    const int P = static_cast<int>(S.size());
    {
      auto g = j.get("generated_ids")->ints();
      S.insert(S.end(), g.begin(), g.end());
    }
    const int N = static_cast<int>(S.size());
    const int min_len = std::atoi(get("min-len", "8").c_str());
    const int max_len = std::atoi(get("max", "127").c_str());
    const bool cyclic = !opt.count("noncyclic");
    std::vector<int> caps;
    {
      std::stringstream cs(get("caps", "8,16,32"));
      std::string x;
      while (std::getline(cs, x, ',')) caps.push_back(std::atoi(x.c_str()));
    }
    const int start = P - 1, last = N - 2;
    std::printf("### copy drafter on %s: prompt %d tokens, answer %d tokens, min match %d, max proposal %d, %s continuation\n\n", get("name", "run").c_str(), P, N - P,
                min_len, max_len, cyclic ? "cyclic" : "non-cyclic");

    // ---- static pass: the proposal at every anchor of the answer, evaluated against the truth (independent of any walk)
    {
      SuffixAutomaton sam(static_cast<size_t>(N));
      for (int i = 0; i <= start; ++i) sam.extend(S[static_cast<size_t>(i)]);
      long anchors = 0, with_match = 0, first_ok = 0;
      long bin_n[4] = {0, 0, 0, 0}, bin_first[4] = {0, 0, 0, 0};
      double bin_prefix[4] = {0, 0, 0, 0};
      long pos_seen[8] = {0}, pos_hit[8] = {0};
      std::vector<int32_t> prop;
      for (int a = start; a <= last; ++a) {
        if (a > start) sam.extend(S[static_cast<size_t>(a)]);
        ++anchors;
        const int L = sam.match().len;
        if (L < min_len || sam.propose(min_len, max_len, prop, cyclic) == 0) continue;
        ++with_match;
        const int b = copy_len_bin(L);
        ++bin_n[b];
        int n = 0;
        while (n < static_cast<int>(prop.size()) && a + 1 + n < N && prop[static_cast<size_t>(n)] == S[static_cast<size_t>(a + 1 + n)]) ++n;
        first_ok += n > 0;
        bin_first[b] += n > 0;
        bin_prefix[b] += n;
        for (int p = 0; p < 8 && p < static_cast<int>(prop.size()); ++p) {
          if (p > n) break;
          ++pos_seen[p];
          pos_hit[p] += p < n;
        }
      }
      std::printf("static view (every anchor of the answer, proposal vs truth): %ld anchors, %ld (%.1f %%) have a match >= %d, first proposal right at %ld (%.1f %% of matches, %.1f %% of anchors)\n\n",
                  anchors, with_match, 100.0 * with_match / anchors, min_len, first_ok, with_match ? 100.0 * first_ok / with_match : 0.0, 100.0 * first_ok / anchors);
      std::printf("| match length bin | anchors | first proposal right %% | mean accepted prefix (of up to %d) |\n|---|---:|---:|---:|\n", max_len);
      const char* names[4] = {"8-15", "16-31", "32-63", "64+"};
      for (int b = 0; b < 4; ++b)
        std::printf("| %s | %ld | %.1f | %.2f |\n", names[b], bin_n[b], bin_n[b] ? 100.0 * bin_first[b] / bin_n[b] : 0.0, bin_n[b] ? bin_prefix[b] / bin_n[b] : 0.0);
      std::printf("\nconditional acceptance by proposal position (anchors with a match; position p seen only if 1..p-1 hit): ");
      for (int p = 0; p < 8; ++p) std::printf("%d:%.2f ", p + 1, pos_seen[p] ? static_cast<double>(pos_hit[p]) / pos_seen[p] : 0.0);
      std::printf("\n\n");
    }
    // ---- walks
    std::printf("| window cap (rows) | rounds | copy rounds | plain rounds | tokens / round | tokens / copy round | emitted via accepted copy tokens %% | mean rows of a copy window | accepted of proposed %% |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (int cap : caps) {
      SuffixAutomaton sam(static_cast<size_t>(N));
      for (int i = 0; i <= start; ++i) sam.extend(S[static_cast<size_t>(i)]);
      int sam_end = start;
      long rounds = 0, copy_rounds = 0, plain = 0, emitted = 0, via_copy = 0, rows = 0, prop_total = 0, acc_total = 0, copy_emitted = 0;
      std::vector<int32_t> prop;
      int a = start;
      while (a <= last) {
        while (sam_end < a) sam.extend(S[static_cast<size_t>(++sam_end)]);
        int k = 0;
        if (sam.match().len >= min_len && sam.propose(min_len, max_len, prop, cyclic) > 0) k = std::min<int>(static_cast<int>(prop.size()), cap - 1);
        int n = 0;
        while (n < k && a + 1 + n < N && prop[static_cast<size_t>(n)] == S[static_cast<size_t>(a + 1 + n)]) ++n;
        const int emit = std::min(n + 1, N - 1 - a);
        ++rounds;
        emitted += emit;
        if (k > 0) {
          ++copy_rounds;
          via_copy += n;
          rows += k + 1;
          prop_total += k;
          acc_total += n;
          copy_emitted += emit;
        } else {
          ++plain;
        }
        a += emit;
      }
      std::printf("| %d | %ld | %ld | %ld | %.3f | %.3f | %.1f | %.2f | %.1f |\n", cap, rounds, copy_rounds, plain, static_cast<double>(emitted) / rounds,
                  copy_rounds ? static_cast<double>(copy_emitted) / copy_rounds : 0.0, 100.0 * via_copy / emitted, copy_rounds ? static_cast<double>(rows) / copy_rounds : 0.0,
                  prop_total ? 100.0 * acc_total / prop_total : 0.0);
    }
    std::printf("\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-suffix-measure: %s\n", e.what());
    return 1;
  }
}
