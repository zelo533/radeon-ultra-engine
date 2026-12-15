#include "engine/host_step.hpp"

#include <algorithm>
#include <atomic>
#include <thread>
#include <cstring>

namespace rue::engine {

NgramHasher::NgramHasher(std::array<uint64_t, 3> mult, std::array<uint64_t, kHeads> vocab, std::array<uint64_t, kHeads> offset, uint32_t eos)
    : m_(mult), vocab_(vocab), offset_(offset), eos_(eos) {}

NgramHasher::NgramHasher(const gguf::File& f) {
  auto m = f.array_uints("qwen4exp.ple.layer_multipliers");
  auto v = f.array_uints("qwen4exp.ple.head_vocab_sizes");
  auto o = f.array_uints("qwen4exp.ple.head_offsets");
  if (m.size() != 3 || v.size() != kHeads || o.size() != kHeads) fail("ple metadata has unexpected array sizes (%zu, %zu, %zu)", m.size(), v.size(), o.size());
  for (size_t i = 0; i < 3; ++i) m_[i] = m[i];
  for (size_t i = 0; i < kHeads; ++i) {
    vocab_[i] = v[i];
    offset_[i] = o[i];
  }
  eos_ = static_cast<uint32_t>(f.get_uint("qwen4exp.ple.eos_token_id"));
}

void NgramHasher::rows(uint32_t t0, uint32_t t1, uint32_t t2, int32_t out[kHeads]) const {
  // ctx[0] = the token itself; an older token is replaced by EOS from the first EOS (or the sequence start) on.
  uint64_t ctx[3];
  ctx[0] = t0;
  bool cut = false;
  const uint32_t prev[2] = {t1, t2};
  for (int s = 1; s <= 2; ++s) {
    const uint32_t p = prev[s - 1];
    cut = cut || p == kNone || p == eos_;
    ctx[s] = cut ? eos_ : p;
  }
  for (int n = 2; n <= 3; ++n) {
    uint64_t mixed = ctx[0] * m_[0];
    for (int j = 1; j < n; ++j) mixed ^= ctx[j] * m_[j];
    for (uint32_t g = 0; g < kPerOrder; ++g) {
      const uint32_t h = static_cast<uint32_t>(n - 2) * kPerOrder + g;
      out[h] = static_cast<int32_t>(mixed % vocab_[h] + offset_[h]);
    }
  }
}

void NgramHasher::rows_at(const uint32_t* tok, size_t i, int32_t out[kHeads]) const {
  rows(tok[i], i >= 1 ? tok[i - 1] : kNone, i >= 2 ? tok[i - 2] : kNone, out);
}

uint64_t NgramHasher::rows_total() const {
  uint64_t t = 0;
  for (uint32_t h = 0; h < kHeads; ++h) t = std::max(t, offset_[h] + vocab_[h]);
  return t;
}

HostStep::HostStep(const gguf::File& weights, const gguf::File& ngram) : ngram_file_(ngram), hash_(weights) {
  embd_ = &weights.get("token_embd.weight");
  if (embd_->type != gguf::Type::BF16 || embd_->row_elems() != dims::n_embd) fail("token_embd.weight is not BF16 x %u", dims::n_embd);
  ngram_t_ = &ngram.get("per_layer_token_embd.weight");
  if (ngram_t_->type != gguf::Type::Q8_0 || ngram_t_->row_elems() != 128) fail("per_layer_token_embd.weight is not Q8_0 x 128");
  ngram_rows_ = ngram_t_->n_rows();
  if (ngram_t_->row_bytes() != step::kPleRowBytes) fail("n-gram row is %llu bytes, expected %u", (unsigned long long)ngram_t_->row_bytes(), step::kPleRowBytes);
  if (hash_.rows_total() > ngram_rows_) fail("n-gram hash can reach row %llu but the table has %llu rows", (unsigned long long)hash_.rows_total(), (unsigned long long)ngram_rows_);
}

ResidencyReport HostStep::prefault_ngram(bool populate, unsigned threads) {
  ResidencyReport r;
  const MappedFile& mf = ngram_file_.map();
  const uint8_t* base = mf.data();
  r.bytes = mf.size();
  double t0 = now_s();
  Residency a = measure_residency(base, mf.size());
  r.check_s = now_s() - t0;
  r.pages = a.pages;
  r.resident_before = a.resident;
  r.fraction_before = a.fraction();
  if (populate) {
    // Also when everything is cached: populate maps the pages into our page tables, which is what removes the minor
    // faults from the gather (28 us -> 1.6 us per token measured). Several threads: the missing part is read from disk.
    r.threads = std::max(1u, threads);
    const size_t piece = size_t(32) << 20;
    std::atomic<size_t> next{0};
    t0 = now_s();
    auto work = [&] {
      for (;;) {
        size_t off = next.fetch_add(piece);
        if (off >= mf.size()) break;
        mf.populate(off, std::min(piece, mf.size() - off));
      }
    };
    std::vector<std::thread> th;
    for (unsigned i = 0; i < r.threads; ++i) th.emplace_back(work);
    for (auto& t : th) t.join();
    r.populate_s = now_s() - t0;
  }
  Residency b = measure_residency(base, mf.size());
  r.resident_after = b.resident;
  r.fraction_after = b.fraction();
  return r;
}

const uint8_t* HostStep::embedding_row(uint32_t token) const {
  if (token >= embd_->n_rows()) fail("token %u is outside the vocabulary (%llu)", token, (unsigned long long)embd_->n_rows());
  return embd_->data + uint64_t(token) * dims::n_embd * 2;
}

const uint8_t* HostStep::ngram_row(int32_t row) const { return ngram_t_->data + uint64_t(row) * step::kPleRowBytes; }

void HostStep::copy_embedding(uint32_t token, uint8_t* dst) const { std::memcpy(dst, embedding_row(token), step::kEmbBytes); }

void HostStep::gather_ple(const int32_t rows[16], uint8_t* dst) const {
  for (uint32_t h = 0; h < 16; ++h) std::memcpy(dst + size_t(h) * step::kPleRowBytes, ngram_row(rows[h]), step::kPleRowBytes);
}

void HostStep::write_row(const StepBuffer& sb, uint32_t step_index, uint32_t r, const uint32_t* tok, size_t i, const SeqState::Derived& d, uint32_t ctx_len) const {
  int32_t rows[16];
  hash_.rows_at(tok, i, rows);
  uint8_t* row = sb.row(step_index, r);
  copy_embedding(tok[i], row + step::kEmb);
  gather_ple(rows, row + step::kPleRows);
  sb.write_row_control(step_index, r, tok[i], static_cast<uint32_t>(i), ctx_len, step::kFlagEmbReady | step::kFlagPleReady, d);
}

}  // namespace rue::engine
