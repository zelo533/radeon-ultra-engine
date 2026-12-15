// Radeon Ultra Engine, engine: the copy drafter behind the Drafter interface. Host only.
//
// A suffix automaton (src/draft/suffix.hpp) over every token of the sequence (prompt + emitted): the longest suffix of the text that occurred earlier, and what
// followed that earlier occurrence, is the proposal (docs/DESIGN-windows.md 7.3: minimum match 8, most recent occurrence, up to 127 tokens). The match length is
// what the policy bins (Proposal::match_len); the proposal needs no features and no card.
//
// The automaton always holds the committed rows AND the anchor: propose() appends the anchor (the token of position `pos`, not committed yet) and commit() of
// the next round finds it there already (rows whose token is already in the text are checked, not appended). A row that disagrees with the text, or a cut
// (truncate) below the end of the text, rebuilds the automaton from the first token that differs (the automaton cannot be shortened).
#pragma once

#include <memory>
#include <vector>

#include "draft/suffix.hpp"
#include "engine/round.hpp"

namespace rue::engine {

struct CopyDrafterOptions {
  int min_len = 8;       // shortest match that proposes
  int max_len = 127;     // proposals per query
};

class CopyDrafter final : public Drafter {
 public:
  explicit CopyDrafter(const CopyDrafterOptions& opts = {});
  std::string name() const override { return "copy"; }
  uint32_t max_proposals() const override { return static_cast<uint32_t>(opts_.max_len); }
  void commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) override;
  Proposal propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) override;
  void truncate(uint32_t pos) override;

  size_t text_size() const { return sam_ ? sam_->size() : 0; }
  struct Timing { uint64_t commits = 0, proposes = 0, rebuilds = 0; double commit_us = 0, propose_us = 0; };
  const Timing& timing() const { return timing_; }
  void reset_timing() { timing_ = Timing{}; }

 private:
  void rebuild(size_t n);   // automaton over text[0, n)
  void append(uint32_t token);
  CopyDrafterOptions opts_;
  std::unique_ptr<draft::SuffixAutomaton> sam_;
  Timing timing_;
};

}  // namespace rue::engine
