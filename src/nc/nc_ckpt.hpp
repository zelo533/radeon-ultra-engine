// nc_ckpt: which state checkpoints of the Mistral 5 Nano card engine exist and which one a new prompt restores
// (research/m5n/CACHE.md). Pure bookkeeping, no card: the card side is NcCore::ckpt_save / ckpt_restore.
//
// A checkpoint is the recurrent state (GDP state + conv ring) after `pos` tokens. The MQA / indexer caches are addressed by position,
// so they need no copy: the cells below `pos` stay valid as long as nothing re-wrote them, which is why a restore to `q` drops
// every checkpoint above `q` (the tokens after `q` overwrite those cells) and a restart from position 0 drops all of them.
// Invariant kept by the caller: every checkpoint at `p` was taken when the card had consumed exactly the first `p` tokens of the
// sequence `fed` that the cells below `p` still hold.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rue::nc {

class CkptTable {
 public:
  explicit CkptTable(int slots = 0) : pos_(static_cast<size_t>(std::max(slots, 0)), -1) {}
  int slots() const { return static_cast<int>(pos_.size()); }
  int pos(int slot) const { return pos_[static_cast<size_t>(slot)]; }
  int count() const {
    int n = 0;
    for (int p : pos_) n += p >= 0;
    return n;
  }
  // the slot of the deepest checkpoint with 1 <= pos <= limit, -1 when there is none
  int find(int limit) const {
    int best = -1;
    for (size_t i = 0; i < pos_.size(); ++i)
      if (pos_[i] >= 1 && pos_[i] <= limit && (best < 0 || pos_[i] > pos_[static_cast<size_t>(best)])) best = static_cast<int>(i);
    return best;
  }
  int find_exact(int p) const {
    for (size_t i = 0; i < pos_.size(); ++i)
      if (pos_[i] == p) return static_cast<int>(i);
    return -1;
  }
  // forget every checkpoint above p (the card is about to overwrite the cells above p)
  void drop_above(int p) {
    for (int& q : pos_)
      if (q > p) q = -1;
  }
  void clear() { std::fill(pos_.begin(), pos_.end(), -1); }
  // The slot to take a new checkpoint at `p` (the frontier: no checkpoint lies above it). The slot with the same position, else a free
  // one, else an eviction that keeps the checkpoints spread over the prompt: the lowest slots / 4 positions are anchors (the system
  // prompt of a conversation: what a NEW conversation shares with this one) and the highest 2 (1 with fewer than 6 slots, none with
  // fewer than 3) are the recent ones (the previous turn ends: when a turn's own end is not a prefix of the next prompt, the one
  // before it is); neither is evicted. Of the others the one whose removal opens the smallest gap between its neighbours goes
  // (position 0 precedes the first, `p` follows the last), the higher one on a tie. So a long read keeps an even spread plus the newest,
  // and a chat keeps its last three turn ends.
  // -1 when there are no slots. The caller copies the state in; the slot reads as taken from now on.
  int acquire(int p) {
    if (pos_.empty() || p < 1) return -1;
    int s = find_exact(p);
    if (s < 0)
      for (size_t i = 0; i < pos_.size() && s < 0; ++i)
        if (pos_[i] < 0) s = static_cast<int>(i);
    if (s < 0) {
      std::vector<int> order(pos_.size());
      for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
      std::sort(order.begin(), order.end(), [&](int a, int b) { return pos_[static_cast<size_t>(a)] < pos_[static_cast<size_t>(b)]; });
      const size_t anchors = pos_.size() / 4, recent = pos_.size() >= 6 ? 2 : pos_.size() >= 3 ? 1 : 0;
      int64_t best_gap = INT64_MAX;
      for (size_t k = anchors; k < order.size() - recent; ++k) {
        const int64_t pred = k ? pos_[static_cast<size_t>(order[k - 1])] : 0;
        const int64_t succ = k + 1 < order.size() ? pos_[static_cast<size_t>(order[k + 1])] : p;
        if (succ - pred <= best_gap) {
          best_gap = succ - pred;
          s = order[k];
        }
      }
    }
    pos_[static_cast<size_t>(s)] = p;
    return s;
  }

 private:
  std::vector<int> pos_;
};

// the number of leading tokens two sequences share, at most `limit`
inline size_t common_prefix(const std::vector<int32_t>& a, const int32_t* b, size_t nb, size_t limit) {
  const size_t n = std::min({a.size(), nb, limit});
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return i;
}

}  // namespace rue::nc
