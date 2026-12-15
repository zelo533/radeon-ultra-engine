// Radeon Ultra Engine, engine: the host side of a token step.
//
//   * NgramHasher: the 16 n-gram row ids of a token (docs/MODEL.md 4.5; exact 64-bit integer arithmetic, EOS reset rule);
//   * HostStep: writes one row of the step buffer: control words, the BF16 embedding row (from token_embd, 2048 values),
//     the 16 gathered n-gram rows (16 x 136 bytes from the mmap of the n-gram table);
//   * residency check and pre-fault of the n-gram file (docs/DESIGN-review.md F10): a missing page turns the 3-10 us gather
//     into an NVMe read, so the file is made resident at load time and the gather timed.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/state.hpp"
#include "engine/sysinfo.hpp"
#include "gguf/gguf.hpp"

namespace rue::engine {

class NgramHasher {
 public:
  static constexpr uint32_t kHeads = 16, kPerOrder = 8, kNone = 0xFFFFFFFFu;
  // From the model file: ple.layer_multipliers, ple.head_vocab_sizes, ple.head_offsets, ple.eos_token_id.
  explicit NgramHasher(const gguf::File& model);
  NgramHasher(std::array<uint64_t, 3> mult, std::array<uint64_t, kHeads> vocab, std::array<uint64_t, kHeads> offset, uint32_t eos);

  // Row ids for token t0 at sequence position i given the two preceding tokens (kNone = before the sequence start).
  void rows(uint32_t t0, uint32_t t1, uint32_t t2, int32_t out[kHeads]) const;
  // Same from a token history `tok[0..i]` (tok[i] is the token being processed).
  void rows_at(const uint32_t* tok, size_t i, int32_t out[kHeads]) const;

  uint32_t eos() const { return eos_; }
  uint64_t rows_total() const;      // largest row id + 1 (the table has more rows than that: padded to 512)

 private:
  std::array<uint64_t, 3> m_;
  std::array<uint64_t, kHeads> vocab_, offset_;
  uint32_t eos_;
};

struct ResidencyReport {
  uint64_t bytes = 0, pages = 0, resident_before = 0, resident_after = 0;
  double fraction_before = 0, fraction_after = 0;
  double check_s = 0;          // time of the mincore pass
  double populate_s = 0;       // time of the pre-fault (0 when not run)
  unsigned threads = 1;
};

class HostStep {
 public:
  // `weights` holds token_embd.weight (BF16), `ngram` holds per_layer_token_embd.weight (Q8_0, 136-byte rows).
  HostStep(const gguf::File& weights, const gguf::File& ngram);

  const NgramHasher& hasher() const { return hash_; }
  uint64_t ngram_rows() const { return ngram_rows_; }

  // Checks how much of the n-gram file is in the page cache; with `populate` the missing pages are read in (MADV_POPULATE_READ)
  // and the check repeated.
  ResidencyReport prefault_ngram(bool populate, unsigned threads = 8);

  // Writes row `r` of the slot of `step_index`: control words, the embedding row and the 16 n-gram rows for token tok[i].
  // `tok[0..i]` is the sequence so far (tok[i] = the token to process). `ple_ready` / `emb_ready` flags are set.
  void write_row(const StepBuffer& sb, uint32_t step_index, uint32_t r, const uint32_t* tok, size_t i, const SeqState::Derived& d, uint32_t ctx_len) const;

  // The two parts alone (for timing): hash, gather, embedding copy.
  void gather_ple(const int32_t rows[16], uint8_t* dst) const;
  void copy_embedding(uint32_t token, uint8_t* dst) const;
  // Token embedding row as stored (BF16 bytes).
  const uint8_t* embedding_row(uint32_t token) const;
  const uint8_t* ngram_row(int32_t row) const;

 private:
  const gguf::Tensor* embd_;
  const gguf::Tensor* ngram_t_;
  const gguf::File& ngram_file_;
  NgramHasher hash_;
  uint64_t ngram_rows_ = 0;
};

}  // namespace rue::engine
