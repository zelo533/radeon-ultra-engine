#include "draft/mtp_shortlist.hpp"

#include <algorithm>
#include <cmath>

namespace rue::draft {

HeadTop head_top_full(const float* lg, int n) {
  HeadTop t;
  t.l1 = t.l2 = -INFINITY;
  for (int i = 0; i < n; ++i) {
    const float v = lg[i];
    if (v > t.l1) { t.l2 = t.l1; t.id2 = t.id; t.l1 = v; t.id = i; }
    else if (v > t.l2) { t.l2 = v; t.id2 = i; }
  }
  double s = 0;
  for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(lg[i]) - t.l1);
  t.lse = t.l1 + std::log(s);
  return t;
}

Shortlist::Shortlist(int vocab, const std::vector<int32_t>& static_ids, size_t ring_slots)
    : vocab_(vocab), member_(static_cast<size_t>(vocab), 0), ring_(ring_slots, -1) {
  for (int32_t id : static_ids)
    if (id >= 0 && id < vocab && !member_[static_cast<size_t>(id)]) {
      member_[static_cast<size_t>(id)] = 1;
      members_.push_back(id);
    }
  std::sort(members_.begin(), members_.end());
  n_static_ = members_.size();
}

void Shortlist::reset_ring() {
  for (int32_t t : ring_)
    if (t >= 0) member_[static_cast<size_t>(t)] = 0;
  std::fill(ring_.begin(), ring_.end(), -1);
  ring_used_ = ring_next_ = 0;
}

void Shortlist::observe(int32_t tok) {
  if (tok < 0 || tok >= vocab_ || member_[static_cast<size_t>(tok)] || ring_.empty()) return;
  const int32_t old = ring_[ring_next_];
  if (old >= 0) member_[static_cast<size_t>(old)] = 0;
  else ++ring_used_;
  ring_[ring_next_] = tok;
  member_[static_cast<size_t>(tok)] = 2;
  ring_next_ = (ring_next_ + 1) % ring_.size();
}

HeadTop Shortlist::top(const float* lg) const {
  HeadTop t;
  t.l1 = t.l2 = -INFINITY;
  auto consider = [&](int32_t i) {
    const float v = lg[i];
    if (v > t.l1 || (v == t.l1 && i < t.id)) { t.l2 = t.l1; t.id2 = t.id; t.l1 = v; t.id = i; }
    else if (v > t.l2 || (v == t.l2 && i < t.id2)) { t.l2 = v; t.id2 = i; }
  };
  for (int32_t i : members_) consider(i);
  for (int32_t i : ring_)
    if (i >= 0) consider(i);
  double s = 0;
  for (int32_t i : members_) s += std::exp(static_cast<double>(lg[i]) - t.l1);
  for (int32_t i : ring_)
    if (i >= 0) s += std::exp(static_cast<double>(lg[i]) - t.l1);
  t.lse = t.l1 + std::log(s);
  return t;
}

std::vector<int32_t> make_static_list(int vocab, size_t n, const std::vector<int32_t>& ranked) {
  std::vector<int32_t> out;
  std::vector<uint8_t> in(static_cast<size_t>(vocab), 0);
  for (int32_t id : ranked) {
    if (out.size() >= n) break;
    if (id < 0 || id >= vocab || in[static_cast<size_t>(id)]) continue;
    in[static_cast<size_t>(id)] = 1;
    out.push_back(id);
  }
  for (int32_t id = 0; id < vocab && out.size() < n; ++id)
    if (!in[static_cast<size_t>(id)]) out.push_back(id);
  return out;
}

}  // namespace rue::draft
