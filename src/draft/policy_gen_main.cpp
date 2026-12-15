// rue-policy-gen: greedy generation with the CPU reference (ggml mode by default) that records everything the draft
// statistics need, in one pass (experiments W0 / W5 / W6 of docs/DESIGN-windows.md):
//   * the routed experts of every layer at every position (tap L<l>.ffn.top8)           -> top8.u8
//   * per generated step: fed token, argmax, top-8 ids and logits of the head            -> steps.tsv
//   * optionally the trunk residual h_nextn (8192 f32) of every position, prompt too     -> h_nextn.f32
//
//   rue-policy-gen --tokens FILE --n N --out DIR [--threads T] [--mode ggml|float|act32] [--hdump] [--keep-eos]
//
// Position convention: the prompt tokens 0..P-2 are fed without logits (h_nextn only, no routing record: the routing of
// the prompt is not needed by any statistic), then the loop feeds the LAST prompt token (position P-1) and every token it
// generates. top8.u8 row s (40 x 8 uint8, layer-major) belongs to the fed token of step s = position P-1+s; steps.tsv row s
// has the same position. A window of W rows verified together covers W consecutive steps.
// h_nextn.f32 row p (all positions 0..P-1+S-1) is h_nextn of position p (what the MTP row at p+1 consumes).
// Generation stops at EOS (<|im_end|> 248046, <|endoftext|> 248044) unless --keep-eos, or after N tokens.
#include <cinttypes>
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
#include "ref/dump.hpp"
#include "ref/ref.hpp"

using namespace rue;
using namespace rue::ref;

namespace {
constexpr int kEos1 = 248046, kEos2 = 248044;
}

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> opt;
    std::set<std::string> flags = {"hdump", "keep-eos"};
    for (int i = 1; i < argc; ++i) {
      std::string s = argv[i];
      if (s.rfind("--", 0) != 0) fail("rue-policy-gen: unexpected argument %s", s.c_str());
      s = s.substr(2);
      if (flags.count(s)) opt[s] = "1";
      else {
        if (i + 1 >= argc) fail("rue-policy-gen: --%s needs a value", s.c_str());
        opt[s] = argv[++i];
      }
    }
    auto get = [&](const char* k, const std::string& d = "") { return opt.count(k) ? opt[k] : d; };
    if (!opt.count("tokens") || !opt.count("out")) fail("usage: rue-policy-gen --tokens FILE --n N --out DIR [--threads T] [--mode M] [--hdump] [--keep-eos]");
    const auto prompt = read_token_file(get("tokens"));
    const int n_gen = std::atoi(get("n", "256").c_str());
    const std::string out = get("out");
    if (std::system(("mkdir -p '" + out + "'").c_str()) != 0) fail("mkdir %s", out.c_str());
    const bool hdump = opt.count("hdump") > 0, keep_eos = opt.count("keep-eos") > 0;

    Options o;
    o.mode = parse_mode(get("mode", "ggml"));
    o.threads = std::atoi(get("threads", "5").c_str());
    auto ref = Reference::load(env_str("RUE_MODEL"), env_str("RUE_NGRAM"), o);
    State st = ref->new_state();

    FILE* fh = hdump ? std::fopen((out + "/h_nextn.f32").c_str(), "wb") : nullptr;
    FILE* f8 = std::fopen((out + "/top8.u8").c_str(), "wb");
    FILE* fs = std::fopen((out + "/steps.tsv").c_str(), "w");
    if (!f8 || !fs || (hdump && !fh)) fail("cannot write into %s", out.c_str());
    std::fprintf(fs, "step\tpos\ttoken\targmax\ttop8_ids\ttop8_logits\tlse\n");

    std::vector<float> h(kHcDim), logits(kVocab);
    const int P = static_cast<int>(prompt.size());
    const double t0 = now_s();
    for (int i = 0; i + 1 < P; ++i) {
      ref->step(st, prompt[i], nullptr, nullptr, hdump ? h.data() : nullptr);
      if (fh) std::fwrite(h.data(), 4, kHcDim, fh);
      if ((i + 1) % 500 == 0) std::fprintf(stderr, "prompt %d/%d  %.1f s\n", i + 1, P, now_s() - t0);
    }
    const double t_prompt = now_s() - t0;

    std::vector<int32_t> gen;
    std::string stop = "length";
    int cur = prompt.back();
    const double t1 = now_s();
    for (int s = 0; s < n_gen; ++s) {
      Taps taps("^L[0-9]+\\.ffn\\.top8$");
      ref->step(st, cur, logits.data(), &taps, hdump ? h.data() : nullptr);
      if (fh) std::fwrite(h.data(), 4, kHcDim, fh);
      // routing record: 40 layers x 8 ids, layer order
      uint8_t row[40 * 8];
      std::memset(row, 0xff, sizeof row);
      int seen = 0;
      for (const auto& e : taps.entries) {
        int l = 0;
        if (std::sscanf(e.name.c_str(), "L%d.ffn.top8", &l) != 1 || l < 0 || l >= 40) continue;
        const int32_t* v = reinterpret_cast<const int32_t*>(e.raw.data());
        for (int k = 0; k < 8; ++k) row[l * 8 + k] = static_cast<uint8_t>(v[k]);
        ++seen;
      }
      if (seen != 40) fail("rue-policy-gen: step %d recorded %d of 40 layers", s, seen);
      std::fwrite(row, 1, sizeof row, f8);
      TopKRow r = top_k_row(logits.data(), kVocab, 8);
      std::fprintf(fs, "%d\t%d\t%d\t%d\t", s, P - 1 + s, cur, r.argmax);
      for (size_t k = 0; k < r.ids.size(); ++k) std::fprintf(fs, "%s%d", k ? "," : "", r.ids[k]);
      std::fprintf(fs, "\t");
      for (size_t k = 0; k < r.val.size(); ++k) std::fprintf(fs, "%s%.6g", k ? "," : "", r.val[k]);
      std::fprintf(fs, "\t%.6f\n", r.lse);
      gen.push_back(r.argmax);
      cur = r.argmax;
      if ((s + 1) % 50 == 0) {
        std::fflush(f8); std::fflush(fs); if (fh) std::fflush(fh);
        std::fprintf(stderr, "gen %d/%d  %.2f tok/s\n", s + 1, n_gen, (s + 1) / (now_s() - t1));
      }
      if (!keep_eos && (cur == kEos1 || cur == kEos2)) { stop = "eos"; break; }
    }
    const double t_gen = now_s() - t1;
    std::fclose(f8); std::fclose(fs); if (fh) std::fclose(fh);
    std::ostringstream js;
    js << "{\n \"mode\": \"" << mode_name(o.mode) << "\",\n \"stop\": \"" << stop << "\",\n \"n_prompt\": " << P << ",\n \"n_generated\": " << gen.size()
       << ",\n \"prompt_seconds\": " << t_prompt << ",\n \"gen_seconds\": " << t_gen << ",\n \"hdump\": " << (hdump ? "true" : "false")
       << ",\n \"top8_layout\": \"step-major rows of 40 layers x 8 uint8, row s = fed token of step s = position n_prompt-1+s\",\n \"prompt_ids\": [";
    for (size_t i = 0; i < prompt.size(); ++i) js << (i ? "," : "") << prompt[i];
    js << "],\n \"generated_ids\": [";
    for (size_t i = 0; i < gen.size(); ++i) js << (i ? "," : "") << gen[i];
    js << "]\n}\n";
    std::ofstream(out + "/gen.json") << js.str();
    std::fprintf(stderr, "rue-policy-gen: prompt %d in %.1f s, generated %zu (%s) in %.1f s = %.2f tok/s\n", P, t_prompt, gen.size(), stop.c_str(), t_gen,
                 gen.size() / t_gen);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-policy-gen: %s\n", e.what());
    return 1;
  }
}
