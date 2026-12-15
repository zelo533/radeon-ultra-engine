// Access to real data for kernel tests: the model files and the llama.cpp oracle dumps (tools/oracle/README.md).
// Paths come from the environment (set by tools/box): RUE_MODEL, RUE_NGRAM, RUE_ORACLE.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.hpp"

namespace rue::kernels {

// Opened once per process; throws rue::Error naming the missing variable or file.
const gguf::File& model_file();
const gguf::File& ngram_file();
bool have_model();                 // RUE_MODEL is set and the file exists (tests skip with exit code 77 otherwise)
std::string oracle_root();         // RUE_ORACLE, or "" when unset

// One row of an oracle dump's index.tsv (see tools/oracle/README.md, section 3).
struct OracleNode {
  int pos = 0;
  int ord = 0;                     // order of the node within the position (names repeat; (pos, ord) is the key)
  std::string name, op, dtype, file, srcs, note;
  std::vector<uint64_t> shape;     // as dumped (ggml order, innermost first), trailing 1s kept
  uint64_t n_elements() const;
  bool has_data() const { return !file.empty() && file != "-"; }   // big alias nodes are indexed without data
};

// A dump directory such as $RUE_ORACLE/acts/short24.
class OracleSet {
 public:
  explicit OracleSet(const std::string& dir);
  const std::string& dir() const { return dir_; }
  const std::vector<OracleNode>& nodes() const { return nodes_; }
  // All nodes of a position with this exact name, in execution order (empty when none).
  std::vector<const OracleNode*> find(int pos, std::string_view name) const;
  // The nth (0-based) such node; throws rue::Error with the available count when it does not exist.
  const OracleNode& get(int pos, std::string_view name, size_t nth = 0) const;
  std::vector<float> load_f32(const OracleNode& n) const;      // throws when the node has no data or is not f32
  std::vector<int32_t> load_i32(const OracleNode& n) const;

 private:
  std::string dir_;
  std::vector<OracleNode> nodes_;
};

}  // namespace rue::kernels
