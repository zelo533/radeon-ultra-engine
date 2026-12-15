#include "engine/copy_drafter.hpp"

#include <algorithm>

#include "common/common.hpp"

namespace rue::engine {

CopyDrafter::CopyDrafter(const CopyDrafterOptions& opts) : opts_(opts), sam_(std::make_unique<draft::SuffixAutomaton>(4096)) {}

void CopyDrafter::rebuild(size_t n) {
  const std::vector<int32_t> keep(sam_->text().begin(), sam_->text().begin() + static_cast<std::ptrdiff_t>(std::min(n, sam_->size())));
  sam_ = std::make_unique<draft::SuffixAutomaton>(keep.size() + 4096);
  if (!keep.empty()) sam_->extend(keep.data(), keep.size());
  ++timing_.rebuilds;
}

void CopyDrafter::append(uint32_t token) { sam_->extend(static_cast<int32_t>(token)); }

void CopyDrafter::truncate(uint32_t pos) {
  // the text may hold the anchor at `pos` already (propose() put it there): keep text[0, pos] and let the next commit / propose check it
  if (sam_->size() > static_cast<size_t>(pos) + 1) rebuild(static_cast<size_t>(pos) + 1);
}

void CopyDrafter::commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures&) {
  const double t0 = now_s();
  for (size_t r = 0; r < tokens.size(); ++r) {
    const size_t pos = static_cast<size_t>(p0) + r;
    const int32_t tok = static_cast<int32_t>(tokens[r]);
    if (pos < sam_->size()) {
      if (sam_->text()[pos] == tok) continue;
      rebuild(pos);   // the text differs from here on
    }
    while (sam_->size() < pos) append(248319u);   // a gap (positions that were never committed): a token that matches nothing
    append(tokens[r]);
  }
  ++timing_.commits;
  timing_.commit_us += (now_s() - t0) * 1e6;
}

Proposal CopyDrafter::propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams&) {
  const double t0 = now_s();
  Proposal out;
  const int32_t a = static_cast<int32_t>(anchor);
  if (sam_->size() > static_cast<size_t>(pos) + 1 || (sam_->size() == static_cast<size_t>(pos) + 1 && sam_->text()[pos] != a)) rebuild(pos);
  while (sam_->size() < pos) append(248319u);
  if (sam_->size() == pos) append(anchor);
  const draft::SuffixMatch& m = sam_->match();
  if (k > 0 && m.len >= opts_.min_len) {
    std::vector<int32_t> toks;
    sam_->propose(opts_.min_len, static_cast<int>(std::min<uint32_t>(k, static_cast<uint32_t>(opts_.max_len))), toks, true);
    for (int32_t t : toks) out.tokens.push_back(static_cast<uint32_t>(t));
    out.match_len = static_cast<uint32_t>(m.len);
  }
  ++timing_.proposes;
  timing_.propose_us += (now_s() - t0) * 1e6;
  return out;
}

}  // namespace rue::engine
