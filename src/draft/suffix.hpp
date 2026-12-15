// CPU copy drafter: a suffix automaton over the tokens of one request (prompt + emitted), extended one token at a time,
// queried once per round for the longest suffix of the text that occurred earlier and for what followed that earlier
// occurrence. docs/DESIGN-windows.md 7.3 (minimum match 8, most recent occurrence, up to 127 proposed tokens).
//
// Structure: the classic online suffix automaton (Blumer et al.), states with `len`, `link` and transitions. Each state also
// keeps `lastend`: an end position of its strings (the most recent one that was propagated). extend() updates the chain of
// suffix-link ancestors of the new state to the new end position, but stops after kMaxPropagate ancestors, so a degenerate text
// (one token repeated) costs O(kMaxPropagate) per token instead of O(n); a skipped ancestor only keeps an OLDER end position,
// which is still a valid occurrence (never a wrong one), so the proposal is then merely less recent than possible.
//
// The match after extend(): the longest suffix of the text that also occurs ending at an earlier position (= len of the suffix
// link of the last state), and the end index of the most recent such occurrence.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rue::draft {

struct SuffixMatch {
  int len = 0;        // length of the matched suffix (0 = nothing repeats)
  int64_t end = -1;   // index (in the text) of the LAST token of the earlier occurrence; -1 when len == 0
};

class SuffixAutomaton {
 public:
  static constexpr int kMaxPropagate = 1024;

  explicit SuffixAutomaton(size_t reserve_tokens = 0);

  void extend(int32_t tok);                                 // append one token (amortised O(1) plus the propagation above)
  void extend(const int32_t* toks, size_t n);
  size_t size() const { return text_.size(); }
  const std::vector<int32_t>& text() const { return text_; }

  // The longest suffix of the text so far that occurred earlier, with the end of its most recent earlier occurrence.
  const SuffixMatch& match() const { return match_; }

  // The continuation after the match: tokens that followed the earlier occurrence, at most max_len of them, none when
  // match().len < min_len. The earlier occurrence ends at `end`, the text ends at size()-1, so `size()-1-end` continuation
  // tokens exist in the text; when `cyclic` is true the copy goes on past the end of the text by repeating the span
  // text[end+1 .. size()-1] (an overlapping copy, as LZ77 does: the right answer for a loop "x y x y x y"), otherwise it stops
  // at the end of the text. Returns the number of tokens appended to `out` (out is cleared first).
  size_t propose(int min_len, int max_len, std::vector<int32_t>& out, bool cyclic = true) const;

  // Number of automaton states (for tests and memory accounting).
  size_t states() const { return len_.size(); }

 private:
  int new_state(int len, int link, int64_t lastend);
  int find_edge(int state, int32_t tok) const;               // edge index or -1
  void set_edge(int state, int32_t tok, int to);
  void grow_hash();

  std::vector<int32_t> text_;
  std::vector<int32_t> len_, link_;
  std::vector<int64_t> lastend_;
  std::vector<int32_t> head_;                                // first edge of a state (linked list for cloning)
  // edge pool
  std::vector<uint64_t> e_key_;                              // (state << 32) | token
  std::vector<int32_t> e_to_, e_next_;
  // open addressing hash (state, tok) -> edge index, -1 = empty
  std::vector<int32_t> hash_;
  size_t hash_mask_ = 0;
  int last_ = 0;
  SuffixMatch match_;
};

}  // namespace rue::draft
