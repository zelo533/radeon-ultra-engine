// Radeon Ultra Engine, drafting: where a copy that broke off goes on.
//
// The copy drafter proposes when the last 8 or more tokens of the text occurred earlier. When the text leaves its source for a moment (a renamed word, an inserted or deleted line) it has to wait
// for 8 new matching tokens. CopyResume remembers the last alignment (source position, text position) and looks for the place near the break where the copy continues: the first position within
// `reach` source tokens behind the break whose `need` preceding tokens equal the last `need` tokens of the text. (The rule follows TensorFold's hybrid copy, Apache-2.0: 3 tokens within 48.)
// Used by rue-copy-study only, NOT by the engine: with a model drafter it gains nothing (the drafter is right on 98 to 99 % of copied tokens and bridges the break itself), see the numbers there.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "draft/suffix.hpp"

namespace rue::draft {

class CopyResume {
 public:
  CopyResume(int min_len, int need, int reach) : min_len_(min_len), need_(need), reach_(reach) {}
  void reset() { src_ = -1; }

  // Call at every anchor, after the automaton holds the whole text. Returns the source index of the token that should come next, or -1.
  int64_t next(const std::vector<int32_t>& text, const SuffixMatch& m) {
    const int64_t n = static_cast<int64_t>(text.size());
    if (m.len >= min_len_) {   // the automaton has it: keep the alignment for later
      src_ = m.end + 1;
      tgt_ = n;
      return -1;
    }
    if (need_ <= 0 || src_ < 0) return -1;
    while (tgt_ < n && src_ < tgt_ && text[static_cast<size_t>(src_)] == text[static_cast<size_t>(tgt_)]) ++src_, ++tgt_;
    if (tgt_ == n) return src_ < n ? src_ : -1;   // still aligned
    if (n - tgt_ > reach_) {
      src_ = -1;
      return -1;
    }
    const int64_t last = std::min<int64_t>(src_ + reach_, tgt_ - 1);
    for (int64_t e = std::max<int64_t>(src_, need_); e <= last; ++e) {
      int k = 0;
      while (k < need_ && text[static_cast<size_t>(e - 1 - k)] == text[static_cast<size_t>(n - 1 - k)]) ++k;
      if (k == need_) return e;
    }
    return -1;
  }

 private:
  int min_len_, need_, reach_;
  int64_t src_ = -1, tgt_ = 0;   // text[src_] is aligned with text[tgt_]; everything before was equal
};

}  // namespace rue::draft
