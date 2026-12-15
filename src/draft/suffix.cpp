#include "draft/suffix.hpp"

#include <algorithm>

namespace rue::draft {

namespace {
inline uint64_t key_of(int state, int32_t tok) { return (static_cast<uint64_t>(static_cast<uint32_t>(state)) << 32) | static_cast<uint32_t>(tok); }
inline size_t mix(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdULL;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ULL;
  k ^= k >> 33;
  return static_cast<size_t>(k);
}
}  // namespace

SuffixAutomaton::SuffixAutomaton(size_t reserve_tokens) {
  size_t cap = 16;
  while (cap < reserve_tokens * 4 + 16) cap <<= 1;
  hash_.assign(cap, -1);
  hash_mask_ = cap - 1;
  text_.reserve(reserve_tokens);
  len_.reserve(reserve_tokens * 2 + 2);
  link_.reserve(reserve_tokens * 2 + 2);
  lastend_.reserve(reserve_tokens * 2 + 2);
  head_.reserve(reserve_tokens * 2 + 2);
  new_state(0, -1, -1);   // the root
}

int SuffixAutomaton::new_state(int len, int link, int64_t lastend) {
  len_.push_back(len);
  link_.push_back(link);
  lastend_.push_back(lastend);
  head_.push_back(-1);
  return static_cast<int>(len_.size()) - 1;
}

int SuffixAutomaton::find_edge(int state, int32_t tok) const {
  const uint64_t k = key_of(state, tok);
  size_t h = mix(k) & hash_mask_;
  for (;;) {
    const int32_t e = hash_[h];
    if (e < 0) return -1;
    if (e_key_[e] == k) return e;
    h = (h + 1) & hash_mask_;
  }
}

void SuffixAutomaton::grow_hash() {
  const size_t cap = hash_.size() * 2;
  hash_.assign(cap, -1);
  hash_mask_ = cap - 1;
  for (size_t e = 0; e < e_key_.size(); ++e) {
    size_t h = mix(e_key_[e]) & hash_mask_;
    while (hash_[h] >= 0) h = (h + 1) & hash_mask_;
    hash_[h] = static_cast<int32_t>(e);
  }
}

void SuffixAutomaton::set_edge(int state, int32_t tok, int to) {
  const int e = find_edge(state, tok);
  if (e >= 0) {
    e_to_[e] = to;
    return;
  }
  if ((e_key_.size() + 1) * 2 > hash_.size()) grow_hash();
  const int32_t idx = static_cast<int32_t>(e_key_.size());
  const uint64_t k = key_of(state, tok);
  e_key_.push_back(k);
  e_to_.push_back(to);
  e_next_.push_back(head_[state]);
  head_[state] = idx;
  size_t h = mix(k) & hash_mask_;
  while (hash_[h] >= 0) h = (h + 1) & hash_mask_;
  hash_[h] = idx;
}

void SuffixAutomaton::extend(const int32_t* toks, size_t n) {
  for (size_t i = 0; i < n; ++i) extend(toks[i]);
}

void SuffixAutomaton::extend(int32_t tok) {
  const int64_t i = static_cast<int64_t>(text_.size());
  text_.push_back(tok);
  const int cur = new_state(len_[last_] + 1, 0, i);
  int p = last_;
  while (p != -1 && find_edge(p, tok) < 0) {
    set_edge(p, tok, cur);
    p = link_[p];
  }
  if (p == -1) {
    link_[cur] = 0;
  } else {
    const int q = e_to_[find_edge(p, tok)];
    if (len_[p] + 1 == len_[q]) {
      link_[cur] = q;
    } else {
      const int clone = new_state(len_[p] + 1, link_[q], lastend_[q]);
      for (int32_t e = head_[q]; e >= 0; e = e_next_[e]) set_edge(clone, static_cast<int32_t>(e_key_[e] & 0xffffffffu), e_to_[e]);
      while (p != -1) {
        const int e = find_edge(p, tok);
        if (e < 0 || e_to_[e] != q) break;
        e_to_[e] = clone;
        p = link_[p];
      }
      link_[q] = clone;
      link_[cur] = clone;
    }
  }
  last_ = cur;
  // the match: the longest suffix that occurred before = the suffix link of the new state
  const int m = link_[cur];
  if (m > 0) {
    match_.len = len_[m];
    match_.end = lastend_[m];   // an earlier end (< i); read BEFORE it is overwritten below
  } else {
    match_.len = 0;
    match_.end = -1;
  }
  // this position is the most recent end of every suffix of the text: propagate along the link chain (bounded)
  int steps = 0;
  for (int v = m; v > 0 && steps < kMaxPropagate; v = link_[v], ++steps) lastend_[v] = i;
}

size_t SuffixAutomaton::propose(int min_len, int max_len, std::vector<int32_t>& out, bool cyclic) const {
  out.clear();
  if (match_.len == 0 || match_.len < min_len || max_len <= 0) return 0;
  const int64_t s = match_.end + 1;                       // first continuation index
  const int64_t n = static_cast<int64_t>(text_.size());
  const int64_t avail = n - s;                            // tokens of the text after the earlier occurrence (>= 1)
  if (avail <= 0) return 0;
  const int64_t k = cyclic ? max_len : std::min<int64_t>(max_len, avail);
  out.reserve(static_cast<size_t>(k));
  for (int64_t j = 0; j < k; ++j) out.push_back(text_[static_cast<size_t>(s + (j % avail))]);
  return out.size();
}

}  // namespace rue::draft
