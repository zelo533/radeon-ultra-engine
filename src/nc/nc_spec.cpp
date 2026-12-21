// Speculative decoding for the Mistral 5 Nano card engine: nc_spec.hpp.
#include "nc/nc_spec.hpp"

#include <algorithm>
#include <cstring>

#include "common/common.hpp"
#include "draft/suffix.hpp"

namespace rue::nc {

DraftKind parse_draft(const std::string& s) {
  if (s == "none" || s == "off" || s.empty()) return DraftKind::None;
  if (s == "copy" || s == "ngram") return DraftKind::Copy;
  if (s == "mtp") return DraftKind::Mtp;
  if (s == "auto") return DraftKind::Auto;
  throw Error(strf("unknown drafter '%s' (none | copy | mtp | auto)", s.c_str()));
}

const char* draft_name(DraftKind d) {
  switch (d) {
    case DraftKind::None: return "none";
    case DraftKind::Copy: return "copy";
    case DraftKind::Mtp: return "mtp";
    case DraftKind::Auto: return "auto";
  }
  return "?";
}

SpecOptions SpecOptions::from_env() {
  SpecOptions o;
  o.draft = parse_draft(env_str("RUE_M5N_DRAFT", "auto"));
  o.k = static_cast<int>(env_long("RUE_M5N_DRAFT_K", o.k));
  o.copy_min = static_cast<int>(env_long("RUE_M5N_COPY_MIN", o.copy_min));
  // default ladder 16:7: measured (research/m5n/SPEC.md), copy matches of 16 tokens and more were right ~100 % of the time,
  // shorter ones 0-85 %, and the windows they cost ate the gain outside edits. "off" = copy_min and k.
  const std::string l = env_str("RUE_M5N_COPY_LADDER", "16:7");
  if (!l.empty() && l != "off") o.ladder = parse_ladder(l);
  return o;
}

std::vector<std::pair<int, int>> parse_ladder(const std::string& s) {
  std::vector<std::pair<int, int>> v;
  size_t i = 0;
  while (i < s.size()) {
    size_t e = s.find(',', i);
    if (e == std::string::npos) e = s.size();
    const std::string t = s.substr(i, e - i);
    const size_t c = t.find(':');
    if (c == std::string::npos) throw Error(strf("copy ladder '%s': expected MATCH:DRAFTS[,MATCH:DRAFTS...]", s.c_str()));
    const int a = std::stoi(t.substr(0, c)), b = std::stoi(t.substr(c + 1));
    if (a < 1 || b < 1 || (!v.empty() && a <= v.back().first)) throw Error(strf("copy ladder '%s': match lengths must rise from 1", s.c_str()));
    v.emplace_back(a, b);
    i = e + 1;
  }
  return v;
}

struct SpecDecoder::Impl {
  draft::SuffixAutomaton sa;
  size_t fed = 0;   // tokens of the text in the automaton
  std::vector<int32_t> prop;
};

SpecDecoder::SpecDecoder(NcCore& core, const SpecOptions& o) : core_(core), o_(o), p_(new Impl) {
  if (o_.draft == DraftKind::Mtp)
    throw Error("--draft mtp: the MTP drafter is not built for the Mistral 5 Nano card engine: at its measured acceptance (65-82 % at "
                "depth 1) and a 2-column verify window of about 1.5-1.6 steps it projects to -3 .. +7 % (research/m5n/SPEC.md); "
                "use copy or none");
  if (!o_.ladder.empty()) o_.k = 0;
  for (auto& [len, d] : o_.ladder) o_.k = std::max(o_.k, std::min(d, 7));
  o_.k = std::clamp(o_.k, 1, 7);
  o_.copy_min = std::max(o_.ladder.empty() ? o_.copy_min : o_.ladder.front().first, 1);
}

SpecDecoder::~SpecDecoder() = default;

int SpecDecoder::run(std::vector<int32_t>& text, engine::Sampler& sampler, int max_tokens, const std::function<Emit(int32_t)>& emit) {
  if (text.empty() || core_.pos() + 1 != static_cast<int>(text.size()))
    throw Error(strf("spec: the card holds %d tokens, the text has %zu (it must hold all but the last)", core_.pos(), text.size()));
  const int V = core_.config().n_vocab;
  const int n_ctx = core_.n_ctx();
  const bool greedy = sampler.greedy();
  std::vector<float> logits(greedy ? 0 : static_cast<size_t>(V) * (o_.k + 1));
  std::vector<int32_t> cols(o_.k + 1), am(o_.k + 1);
  if (st_.kept_hist.size() < static_cast<size_t>(o_.k + 1)) st_.kept_hist.resize(o_.k + 1);
  Impl& I = *p_;
  // the automaton follows the text (a new request: start again)
  if (I.fed > text.size() || (I.fed && I.sa.text().size() != I.fed)) {
    I.sa = draft::SuffixAutomaton(text.size() + max_tokens + 16);
    I.fed = 0;
  }
  if (I.fed && !std::equal(I.sa.text().begin(), I.sa.text().end(), text.begin())) {
    I.sa = draft::SuffixAutomaton(text.size() + max_tokens + 16);
    I.fed = 0;
  }
  auto sync_sa = [&] {
    if (o_.draft == DraftKind::None) return;
    if (I.fed < text.size()) {
      I.sa.extend(text.data() + I.fed, text.size() - I.fed);
      I.fed = text.size();
    }
  };
  int made = 0;
  while (made < max_tokens) {
    const int pos = core_.pos();
    if (pos + 1 >= n_ctx) break;
    // the drafts
    int m = 0, b = 0;
    if (o_.draft != DraftKind::None) {
      const double td = now_s();
      sync_sa();
      int room = std::min({o_.k, max_tokens - made - 1, n_ctx - pos - 1});
      const int mlen = I.sa.match().len;
      if (!o_.ladder.empty()) {
        int lim = 0;
        for (auto& [len, d] : o_.ladder)
          if (mlen >= len) lim = d;
        room = std::min(room, lim);
      }
      if (room > 0) m = static_cast<int>(I.sa.propose(o_.copy_min, room, I.prop, true));
      if (m > 0) b = SpecStats::bucket(mlen);
      st_.draft_ms += (now_s() - td) * 1000.0;
    }
    if (m == 0) {   // plain step
      const double ts = now_s();
      const int32_t g = core_.step(text.back(), true, greedy ? nullptr : logits.data());
      st_.step_ms += (now_s() - ts) * 1000.0;
      ++st_.steps;
      const int32_t t = greedy ? g : sampler.sample(logits.data(), V);
      const Emit e = emit(t);
      if (e == Emit::Drop) break;
      sampler.accept(t);
      text.push_back(t);
      ++made;
      ++st_.emitted;
      if (e == Emit::KeepStop) break;
      continue;
    }
    cols[0] = text.back();
    for (int c = 0; c < m; ++c) cols[c + 1] = I.prop[c];
    const double tw = now_s();
    core_.window(cols.data(), m + 1, am.data(), greedy ? nullptr : logits.data());
    st_.window_ms += (now_s() - tw) * 1000.0;
    ++st_.windows;
    st_.drafted += static_cast<uint64_t>(m);
    // column c's output is the token after cols[c]; keep going while it equals the next draft
    int kept = 0;   // columns whose input stays (the card keeps them)
    bool stop = false;
    int n_acc = 0;   // emitted tokens that were drafts
    for (int c = 0; c <= m; ++c) {
      bool acc = false;
      int32_t t;
      if (greedy) {
        t = am[c];
        acc = c < m && t == cols[c + 1];
      } else if (c < m) {
        t = sampler.sample_draft(logits.data() + static_cast<size_t>(c) * V, V, cols[c + 1], &acc);
      } else {
        t = sampler.sample(logits.data() + static_cast<size_t>(c) * V, V);
      }
      kept = c + 1;
      const Emit e = emit(t);
      if (acc && e != Emit::Drop) ++n_acc;
      if (e == Emit::Drop) {
        stop = true;
        break;
      }
      sampler.accept(t);
      text.push_back(t);
      ++made;
      ++st_.emitted;
      if (e == Emit::KeepStop) {
        stop = true;
        break;
      }
      if (!acc || made >= max_tokens) break;
    }
    core_.accept(kept);
    st_.accepted += static_cast<uint64_t>(n_acc);
    ++st_.b_windows[b];
    st_.b_drafted[b] += static_cast<uint64_t>(m);
    st_.b_accepted[b] += static_cast<uint64_t>(n_acc);
    ++st_.kept_hist[static_cast<size_t>(kept - 1)];
    if (stop) break;
  }
  return made;
}

}  // namespace rue::nc
