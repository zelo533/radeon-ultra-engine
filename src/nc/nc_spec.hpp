// Speculative decoding for the Mistral 5 Nano card engine (research/m5n/SPEC.md).
//
// A round: the drafter proposes up to k tokens after the last token; NcCore::window() runs [last, d0 .. d(m-1)] in one submit
// and gives the logits of every column; the tokens are then chosen column by column exactly as plain decoding would choose them
// (greedy: the argmax, so the output is the same token for token; sampled: engine::Sampler::sample_draft, standard speculative
// rejection sampling with a point-mass proposal, so the distribution is the same); the round stops at the first column whose
// token is not the next draft. NcCore::accept() keeps the columns whose inputs were right. No draft: a plain step().
//
// Drafters:
//   copy  the longest suffix of the text (prompt + generated) that occurred before, and what followed it (draft::SuffixAutomaton);
//         proposes only when the match is at least copy_min tokens long.
//   none  plain decoding (step() per token): the default.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "engine/serve_sampler.hpp"
#include "nc/nc_core.hpp"

namespace rue::nc {

enum class DraftKind { None, Copy, Mtp, Auto };
DraftKind parse_draft(const std::string& s);   // none | copy | mtp | auto; throws rue::Error otherwise
const char* draft_name(DraftKind d);

struct SpecOptions {
  DraftKind draft = DraftKind::None;
  int k = 4;          // drafted tokens per window at most (window = k + 1 columns, at most 8)
  int copy_min = 4;   // copy: shortest suffix match that proposes
  // copy: the draft length by match length ("8:2,16:4,32:7": a match of 8..15 tokens drafts up to 2, 16..31 up to 4, 32 and
  // more up to 7; shorter matches draft nothing). Empty: copy_min and k.
  std::vector<std::pair<int, int>> ladder;
  // RUE_M5N_DRAFT (default auto = copy), RUE_M5N_DRAFT_K, RUE_M5N_COPY_MIN, RUE_M5N_COPY_LADDER (default 16:7; off = copy_min and k)
  static SpecOptions from_env();
};
std::vector<std::pair<int, int>> parse_ladder(const std::string& s);   // "8:2,16:4,32:7"; throws rue::Error

struct SpecStats {
  uint64_t windows = 0, steps = 0;      // verify windows and plain steps
  uint64_t drafted = 0, accepted = 0;   // drafted tokens and the ones kept
  uint64_t emitted = 0;                 // tokens produced
  double window_ms = 0, step_ms = 0, draft_ms = 0;
  std::vector<uint64_t> kept_hist;      // kept_hist[a]: windows that kept a drafts (a = 0 .. k)
  // copy: by the length of the suffix match that proposed (buckets 1-3, 4-5, 6-7, 8-11, 12-15, 16-31, 32-63, 64+)
  static constexpr int kBuckets = 8;
  uint64_t b_windows[kBuckets] = {}, b_drafted[kBuckets] = {}, b_accepted[kBuckets] = {};
  static int bucket(int len) { return len < 4 ? 0 : len < 6 ? 1 : len < 8 ? 2 : len < 12 ? 3 : len < 16 ? 4 : len < 32 ? 5 : len < 64 ? 6 : 7; }
  double mean_accept_len() const {      // tokens per verify window (kept drafts + the bonus token)
    return windows ? static_cast<double>(accepted + windows) / static_cast<double>(windows) : 0.0;
  }
};

class SpecDecoder {
 public:
  SpecDecoder(NcCore& core, const SpecOptions& o);
  ~SpecDecoder();
  SpecDecoder(const SpecDecoder&) = delete;
  SpecDecoder& operator=(const SpecDecoder&) = delete;

  // `text`: every token of the request so far (prompt + generated); the card consumed all but the last (core.pos() ==
  // text.size() - 1). Generates up to max_tokens tokens; each goes to `emit` in order, which answers
  //   Emit::Keep       append it to `text`, go on;
  //   Emit::KeepStop   append it, stop (a cancel after the token was delivered);
  //   Emit::Drop       do not append it, stop (a stop token).
  // Afterwards the card has consumed every token of `text` but the last, or all of them after Drop. Returns the tokens appended.
  enum class Emit { Keep, KeepStop, Drop };
  int run(std::vector<int32_t>& text, engine::Sampler& sampler, int max_tokens, const std::function<Emit(int32_t)>& emit);

  const SpecStats& stats() const { return st_; }
  void reset_stats() { st_ = SpecStats{}; }
  const SpecOptions& options() const { return o_; }

 private:
  struct Impl;
  NcCore& core_;
  SpecOptions o_;
  SpecStats st_;
  std::unique_ptr<Impl> p_;
};

}  // namespace rue::nc
