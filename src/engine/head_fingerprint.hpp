// Fingerprint of the output matrix the two-stage head's bound table (head_kappa.hpp) was computed for, and the decision at load time.
//
// The table holds one error bound per workgroup of 1,024 rows of output.weight (Q6_K). The bounds are measured on one model file; with another
// output matrix the guard of the two-stage head can accept a wrong token. So the engine hashes the bytes of output.weight while it builds
// the head arrays (the loop already reads every byte), compares the result with kHeadKappaFingerprint and, when they differ, uses the exact
// full head instead.
//
// The hash is checksum64 (loader.hpp) of each block of kHeadFpChunkRows rows, and checksum64 of the list of block hashes followed by the row
// count and the row size. It does not depend on the number of threads.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "engine/loader.hpp"

namespace rue::engine {

inline constexpr uint32_t kHeadFpChunkRows = 2048;   // rows hashed together (also the work item of build_head_store)

// chunk[i] = checksum64 of rows [i * kHeadFpChunkRows, ...) of output.weight, bytes as in the GGUF file.
inline uint64_t head_fingerprint_combine(const std::vector<uint64_t>& chunk, uint32_t rows, uint32_t row_bytes) {
  std::vector<uint64_t> v(chunk);
  v.push_back(rows);
  v.push_back(row_bytes);
  return checksum64(reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(uint64_t));
}

// Single-threaded reference: the same value the multi-threaded loop of build_head_store produces.
inline uint64_t head_fingerprint(const uint8_t* data, uint32_t rows, uint32_t row_bytes) {
  std::vector<uint64_t> chunk;
  for (uint32_t r0 = 0; r0 < rows; r0 += kHeadFpChunkRows) {
    const uint32_t n = rows - r0 < kHeadFpChunkRows ? rows - r0 : kHeadFpChunkRows;
    chunk.push_back(checksum64(data + size_t(r0) * row_bytes, size_t(n) * row_bytes));
  }
  return head_fingerprint_combine(chunk, rows, row_bytes);
}

struct HeadTableDecision {
  bool two_stage = true;   // false: the table does not belong to this file, use the exact full head
  std::string message;     // one log line when two_stage is false
};

// computed: fingerprint of this file's output matrix; expected: kHeadKappaFingerprint; workgroups: rows / 1,024 of this file;
// table_entries: kHeadKappaCount.
inline HeadTableDecision decide_head_table(uint64_t computed, uint64_t expected, uint32_t workgroups, uint32_t table_entries) {
  HeadTableDecision d;
  char buf[512];
  if (workgroups != table_entries) {
    std::snprintf(buf, sizeof buf,
                  "output head: this file has %u head workgroups, the bound table of the two-stage head has %u entries; using the exact full head "
                  "(slower). To make a table for this file see tools/headstudy/README.md",
                  workgroups, table_entries);
  } else if (computed != expected) {
    std::snprintf(buf, sizeof buf,
                  "output head: the bound table of the two-stage head was made for another output matrix (table %016llx, this file %016llx); "
                  "using the exact full head (slower). To make a table for this file see tools/headstudy/README.md",
                  static_cast<unsigned long long>(expected), static_cast<unsigned long long>(computed));
  } else {
    return d;
  }
  d.two_stage = false;
  d.message = buf;
  return d;
}

}  // namespace rue::engine
