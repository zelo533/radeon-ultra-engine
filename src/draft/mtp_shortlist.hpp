// Shortlist head of the MTP drafter (docs/DESIGN-windows.md 7.1): a draft does not need the exact argmax over the whole
// 248,320-token vocabulary, so the drafter's head reads a compact array of S token rows instead: a STATIC list of 40,960 ids
// (most frequent ids of code, English and reasoning text, fixed in the build) plus a RECENT RING of 8,192 slots that holds
// tokens seen in this request but absent from the static list (FIFO: a new unseen token overwrites the oldest slot). This file
// is the CPU model of that choice: membership and the argmax / top-2 margin / softmax over the members of a full logit row.
// (AMD-Engine uses the same structure, 40,960 + 8,192; the list itself is ours.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rue::draft {

struct HeadTop {          // the result of an argmax over a head's candidate set
  int32_t id = -1;        // best token (ties -> lower id)
  int32_t id2 = -1;       // second best
  float l1 = 0, l2 = 0;   // their logits
  double lse = 0;         // log-sum-exp over the candidate set (double accumulation)
  float margin() const { return l1 - l2; }
};

// the argmax / top-2 / lse over ALL entries of a logit row (the full head)
HeadTop head_top_full(const float* logits, int n);

class Shortlist {
 public:
  // static_ids: the static members (distinct ids in [0, vocab)); ring_slots: capacity of the recent ring
  Shortlist(int vocab, const std::vector<int32_t>& static_ids, size_t ring_slots = 8192);

  // A token of the request (prompt token or emitted token). Static members and tokens already in the ring change nothing.
  void observe(int32_t tok);
  void reset_ring();                                   // new request: empty ring

  bool contains(int32_t tok) const { return member_[static_cast<size_t>(tok)] != 0; }
  size_t size() const { return n_static_ + ring_used_; }
  size_t static_size() const { return n_static_; }
  size_t ring_size() const { return ring_used_; }

  // argmax / top-2 / lse of a full logit row restricted to the members
  HeadTop top(const float* logits) const;

 private:
  int vocab_;
  std::vector<uint8_t> member_;      // 1 = static, 2 = ring
  size_t n_static_ = 0;
  std::vector<int32_t> ring_;        // slot -> token (-1 = empty)
  size_t ring_used_ = 0, ring_next_ = 0;
  std::vector<int32_t> members_;     // static ids ascending (the ring is scanned separately)
};

// Static list: `ranked` first (distinct ids, best first, ids outside [0, vocab) skipped), then ascending ids that are not in
// it, until n ids. BPE ids grow with merge order, so low ids are the common tokens: the filler is not arbitrary.
std::vector<int32_t> make_static_list(int vocab, size_t n, const std::vector<int32_t>& ranked);

}  // namespace rue::draft
