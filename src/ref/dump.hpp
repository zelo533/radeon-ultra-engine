// On-disk dumps in the format of tools/oracle's oracle_acts (so one comparison tool serves the oracle, this reference and
// the GPU engine), top-64 logit files, and the comparison / KL tools.
//
// Directory layout (all little-endian):
//   index.tsv      pos name op shape dtype file sum min max ord nan inf srcs note       one row per recorded tensor
//   data/pNNNNNN/ORD_name.bin    raw values, dimension 0 fastest, float32 or int32 (the "file" column, relative to the dir)
//   top64.tsv      pos token argmax logsumexp top64_ids top64_logits
//   logits/pNNNNNN.f32           all vocabulary logits of a position (only for positions with taps)
//   positions.tsv  pos token fed full n_nodes_recorded seconds argmax
//   meta.json
// For our own dumps `name` is the tap name (docs/TAPS.md) and `op` is "TAP".
#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "ref/ref.hpp"

namespace rue::ref {

struct TopKRow {
  int pos = 0, token = 0, argmax = -1;
  double lse = 0.0;                  // logsumexp over the whole vocabulary, double accumulation
  std::vector<int32_t> ids;          // best first, ties -> lower id
  std::vector<float> val;
};
TopKRow top_k_row(const float* logits, int n, int k = 64);

class DumpWriter {
 public:
  explicit DumpWriter(const std::string& dir);
  ~DumpWriter();
  // record a position: its taps (may be null) go to index.tsv / data/, its token to positions.tsv
  void position(int pos, int token, const Taps* taps, int argmax, double seconds);
  void top64(const TopKRow& r);
  void write_logits(int pos, const float* logits, int n);
  void write_meta(const std::string& json);
  const std::string& dir() const { return dir_; }

 private:
  std::string dir_;
  FILE *idx_ = nullptr, *pos_ = nullptr, *top_ = nullptr;
};

// ---- reading -------------------------------------------------------------------------------------------------------
struct IndexRow {
  int pos = 0;
  std::string name, op, shape, dtype, file, srcs;
  int ord = 0;
  std::vector<int64_t> dims() const;      // parsed "AxBxCxD"
  int64_t numel() const;
};
// rows of index.tsv for the given positions (empty set = all positions)
std::vector<IndexRow> read_index(const std::string& dir, const std::vector<int>& positions = {});
std::vector<uint8_t> read_file_bytes(const std::string& path);
std::vector<TopKRow> read_top64(const std::string& path);

// Reads values of an llama.cpp oracle dump by OUR tap names (the node mapping of docs/TAPS.md).
class OracleReader {
 public:
  explicit OracleReader(const std::string& dir, int ple_layer = 1);
  ~OracleReader();
  // float32 values of tap `name` at position `pos`; false when the oracle has no node for it (or it was not dumped)
  bool get(int pos, const std::string& name, std::vector<float>& out);
  bool get_i32(int pos, const std::string& name, std::vector<int32_t>& out);   // the same bytes as int32 (i32 nodes)
 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// ---- tools ------------------------------------------------------------------------------------------------------------
struct CompareOptions {
  double thr = 1e-5;                  // relative error (max |d| / max |ref|) above which a tap is "exceeding"
  std::string taps;                   // regex on OUR tap names (empty = all)
  std::vector<int> positions;         // empty = every position present in both
  bool all = false;                   // print one line per tap
  int ple_layer = 1;
};
// prints the comparison of OUR_DIR (taps by name) against ORACLE_DIR (llama.cpp nodes) or against another rue-ref dump
// (same names). Returns the number of exceeding taps.
int compare_dirs(const std::string& oracle_dir, const std::string& our_dir, const CompareOptions& o);

struct KlStats {
  int n = 0;
  double mean_kl = 0, max_kl = 0, top1_agree = 0;
  int max_kl_pos = -1;
  int top1_mismatch = 0;
};
// KL(oracle || ours) per position estimated from the top-64 of both (probabilities renormalised over the union
// of the two top-64 sets, mass outside the union lumped into one "rest" bin), plus top-1 agreement.
KlStats kl_from_top64(const std::vector<TopKRow>& oracle, const std::vector<TopKRow>& ours, std::vector<double>* per_pos = nullptr);

}  // namespace rue::ref
