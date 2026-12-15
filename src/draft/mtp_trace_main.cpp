// rue-mtp-trace: the model's own MTP head (block 40) as a CHAIN drafter along a recorded greedy sequence, on the CPU reference.
// For every anchor position j (the last emitted token, not yet processed by the trunk) it records the draft chain of depth D:
//   row 1: (x_j, h_{j-1}) at position j        -> token d1   (the MTP cell j is the catch-up cell)
//   row k: (d_{k-1}, h_out of row k-1) at j+k-1 -> token d_k  (provisional cells, dropped after the round)
// exactly as common/speculative.cpp does for our file (validated against llama.cpp by tools/oracle/oracle_mtpchain, see tools/oracle/README.md).
// The trunk's h_{j-1} is the trunk residual after layer 39 before the final mixer (h_nextn) of the true sequence:
// MTP cells of positions < j are the catch-up values, so the chain at j does not depend on what the policy did earlier and one
// trace serves every policy (docs/DESIGN-windows.md 8.3).
//
//   rue-mtp-trace --gen DIR/gen.json --h DIR/h_nextn.f32 --out OUT.jsonl [--depth 4] [--from A] [--to B]
//                 [--static-ids FILE] [--no-shortlist] [--threads T] [--ring 8192] [--append] [--stale-h (diagnostic only)]
//
// Two chains per anchor: F = full 248,320-token head, S = shortlist head (static list of 40,960 ids from --static-ids, one id
// per line; without it the lowest 40,960 ids; plus the recent ring of tokens seen in the request). S continues from ITS OWN
// tokens (a different token changes the next row), sharing the work with F while they agree. Line format (JSON lines):
//   {"a":j,"F":{"t":[d1..dD],"m":[margin..],"p":[top-1 probability..]},"S":{...}}
// margin = top-1 minus top-2 logit of the head used, p = softmax probability of the top-1 over that head's candidates.
// The sequence is gen.json's prompt_ids + generated_ids; h file rows are positions 0..(len-2) (what rue-policy-gen --hdump
// writes: prompt rows, then one row per generated step). Default anchors: P-1 .. len-2 (every anchor whose next token is known).
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/mtp_shortlist.hpp"
#include "ref/dump.hpp"
#include "ref/ref.hpp"

using namespace rue;
using namespace rue::ref;
using namespace rue::draft;

namespace {

std::vector<int32_t> json_ints(const std::string& s, const std::string& key) {
  size_t k = s.find("\"" + key + "\"");
  if (k == std::string::npos) fail("rue-mtp-trace: no \"%s\" in the gen file", key.c_str());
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

struct Chain {
  std::vector<int32_t> t;
  std::vector<float> m;
  std::vector<float> p;
};

void put_chain(FILE* f, const char* name, const Chain& c) {
  std::fprintf(f, "\"%s\":{\"t\":[", name);
  for (size_t i = 0; i < c.t.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", c.t[i]);
  std::fprintf(f, "],\"m\":[");
  for (size_t i = 0; i < c.m.size(); ++i) std::fprintf(f, "%s%.4f", i ? "," : "", c.m[i]);
  std::fprintf(f, "],\"p\":[");
  for (size_t i = 0; i < c.p.size(); ++i) std::fprintf(f, "%s%.4f", i ? "," : "", c.p[i]);
  std::fprintf(f, "]}");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> opt;
    std::set<std::string> flags = {"no-shortlist", "append", "stale-h"};
    for (int i = 1; i < argc; ++i) {
      std::string s = argv[i];
      if (s.rfind("--", 0) != 0) fail("rue-mtp-trace: unexpected argument %s", s.c_str());
      s = s.substr(2);
      if (flags.count(s)) opt[s] = "1";
      else {
        if (i + 1 >= argc) fail("rue-mtp-trace: --%s needs a value", s.c_str());
        opt[s] = argv[++i];
      }
    }
    auto get = [&](const char* k, const std::string& d = "") { return opt.count(k) ? opt[k] : d; };
    if (!opt.count("gen") || !opt.count("h") || !opt.count("out"))
      fail("usage: rue-mtp-trace --gen gen.json --h h_nextn.f32 --out OUT.jsonl [--depth 4] [--from A] [--to B] [--static-ids F] [--no-shortlist] [--threads T]");
    std::string gj;
    {
      std::ifstream f(get("gen"));
      std::stringstream ss;
      ss << f.rdbuf();
      gj = ss.str();
    }
    std::vector<int32_t> S = json_ints(gj, "prompt_ids");
    const int P = static_cast<int>(S.size());
    {
      auto g = json_ints(gj, "generated_ids");
      S.insert(S.end(), g.begin(), g.end());
    }
    const int N = static_cast<int>(S.size());
    const int D = std::atoi(get("depth", "4").c_str());
    const int from = std::atoi(get("from", std::to_string(P - 1)).c_str());
    const int to = std::min(std::atoi(get("to", std::to_string(N - 2)).c_str()), N - 2);
    const bool use_short = !opt.count("no-shortlist");
    const bool stale = opt.count("stale-h") > 0;   // diagnostic: feed every chain row the trunk h of the anchor's predecessor instead of the previous row's own h

    auto hb = read_file_bytes(get("h"));
    const size_t n_rows = hb.size() / (kHcDim * 4);
    std::vector<float> H(hb.size() / 4);
    std::memcpy(H.data(), hb.data(), hb.size());
    hb.clear();
    if (static_cast<int>(n_rows) < to) fail("rue-mtp-trace: h file has %zu rows, need %d", n_rows, to);

    std::vector<int32_t> ranked;
    if (opt.count("static-ids")) {
      std::ifstream f(get("static-ids"));
      int64_t v;
      while (f >> v) ranked.push_back(static_cast<int32_t>(v));
    }
    Shortlist sl(kVocab, make_static_list(kVocab, 40960, ranked), static_cast<size_t>(std::atoi(get("ring", "8192").c_str())));

    Options o;
    o.mode = parse_mode(get("mode", "ggml"));
    o.threads = std::atoi(get("threads", "5").c_str());
    auto ref = Reference::load(env_str("RUE_MODEL"), env_str("RUE_NGRAM"), o);
    MtpState ms = ref->new_mtp_state();
    std::vector<float> lg(kVocab), zero(kHcDim, 0.0f), h_row(kHcDim), h_next(kHcDim);
    FILE* fo = std::fopen(get("out").c_str(), opt.count("append") ? "a" : "w");
    if (!fo) fail("cannot write %s", get("out").c_str());
    const double t0 = now_s();
    long n_steps = 0;
    for (int j = 0; j <= to; ++j) {
      sl.observe(S[j]);                                              // the token of position j is part of the request now
      const float* hp = j == 0 ? zero.data() : H.data() + static_cast<size_t>(j - 1) * kHcDim;
      ref->draft_step(ms, S[j], hp, lg.data(), h_row.data());       // catch-up row of position j = first draft row of anchor j
      ++n_steps;
      if (j < from) continue;
      Chain F, Sh;
      HeadTop tf = head_top_full(lg.data(), kVocab);
      HeadTop ts = use_short ? sl.top(lg.data()) : tf;
      F.t.push_back(tf.id); F.m.push_back(tf.margin()); F.p.push_back(static_cast<float>(std::exp(tf.l1 - tf.lse)));
      Sh.t.push_back(ts.id); Sh.m.push_back(ts.margin()); Sh.p.push_back(static_cast<float>(std::exp(ts.l1 - ts.lse)));
      // chains from row 2 on run on copies of the MTP state (the provisional cells are dropped by discarding the copy)
      MtpState cf = ms, csh;
      bool shared = true;            // S has not diverged from F yet (same inputs on the same state: same logits)
      std::vector<float> hf = h_row, hs = h_row;
      for (int k = 2; k <= D; ++k) {
        if (shared && Sh.t.back() != F.t.back()) {   // S feeds a different token into row k: it needs its own state from here
          csh = cf;
          hs = hf;
          shared = false;
        }
        ref->draft_step(cf, F.t.back(), hf.data(), lg.data(), h_next.data());   // F row k
        ++n_steps;
        hf = stale ? std::vector<float>(hp, hp + kHcDim) : h_next;   // --stale-h: WRONG semantics, only to show the validation can tell
        const HeadTop f2 = head_top_full(lg.data(), kVocab);
        F.t.push_back(f2.id); F.m.push_back(f2.margin()); F.p.push_back(static_cast<float>(std::exp(f2.l1 - f2.lse)));
        if (shared) {
          const HeadTop s2 = use_short ? sl.top(lg.data()) : f2;
          Sh.t.push_back(s2.id); Sh.m.push_back(s2.margin()); Sh.p.push_back(static_cast<float>(std::exp(s2.l1 - s2.lse)));
          hs = hf;
        } else {
          ref->draft_step(csh, Sh.t.back(), hs.data(), lg.data(), h_next.data());   // S row k from S's own previous token
          ++n_steps;
          hs = h_next;
          const HeadTop s3 = sl.top(lg.data());
          Sh.t.push_back(s3.id); Sh.m.push_back(s3.margin()); Sh.p.push_back(static_cast<float>(std::exp(s3.l1 - s3.lse)));
        }
      }
      std::fprintf(fo, "{\"a\":%d,", j);
      put_chain(fo, "F", F);
      std::fprintf(fo, ",");
      put_chain(fo, "S", Sh);
      std::fprintf(fo, "}\n");
      if ((j - from + 1) % 25 == 0) {
        std::fflush(fo);
        std::fprintf(stderr, "anchor %d/%d  %.1f draft steps/min\n", j - from + 1, to - from + 1, n_steps / (now_s() - t0) * 60);
      }
    }
    std::fclose(fo);
    std::fprintf(stderr, "rue-mtp-trace: %d anchors, %ld draft steps, %.1f s\n", to - from + 1, n_steps, now_s() - t0);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-mtp-trace: %s\n", e.what());
    return 1;
  }
}
