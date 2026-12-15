// Radeon Ultra Engine, kernels: runs a registered kernel on the GPU, checks it against its CPU reference (parity) and
// times it on a cold pool (bench). Used by rue-kbench and the GPU tests; the engine does not need it.
#pragma once

#include <string>
#include <vector>

#include "kernels/kernel.hpp"
#include "vk/memory.hpp"
#include "vk/recorder.hpp"

namespace rue::kernels {

struct RunId {
  std::string kernel, variant, shape, kind;
};

// ---- comparison (exposed for tests) -----------------------------------------------------------------------------
struct CompareResult {
  bool ok = true;
  size_t elements = 0, mismatches = 0;
  double max_abs_err = 0, max_rel_err = 0;
  std::string message;   // first mismatches, empty when ok
};
CompareResult compare_elements(const std::string& buffer_name, const std::vector<uint8_t>& got, const std::vector<uint8_t>& expected, const Check& check,
                               const std::vector<double>* per_element_tol);

// ---- parity -------------------------------------------------------------------------------------------------------
struct ParityResult {
  RunId id;
  bool ok = false;
  std::string message;      // why it failed (or "" when ok)
  size_t elements = 0;      // compared output elements
  double max_abs_err = 0, max_rel_err = 0;
  std::string note;
};

// ---- bench --------------------------------------------------------------------------------------------------------
struct BenchOptions {
  double pool_mib = 2048;     // total size of the replicated weights ("cold pool"); the card's cache is 80 MB
  double target_us = 10000;   // chain length aimed at (calls are repeated inside one command buffer)
  unsigned reps = 0;          // fixed calls per chain; 0 = chosen from target_us
  unsigned runs = 7;          // timed submissions; the median is reported
  double warm_ms = 100;       // untimed warm-up (keeps the clocks up; short chains after idle run slower)
  bool barrier = true;        // barrier between consecutive calls (dependent steps, as in decoding)
  bool verify = true;         // after timing: run the chain once on fresh data and compare with the reference
  bool profile = false;       // after timing: record 64 calls with a timestamp before every dispatch and print the per-kernel table
  bool mapped_pool = true;    // allocate the pool in BAR-mapped VRAM when available (false: plain device-local memory, staged uploads)
  uint64_t seed = 12345;
};

struct BenchResult {
  RunId id;
  bool ok = false;
  std::string message;
  double us_median = 0, us_min = 0, us_max = 0;   // per call
  double gbps = 0;                                // weight_bytes / us_median (0 when the kernel declares no weights)
  unsigned reps = 0, runs = 0, copies = 1;
  uint64_t weight_bytes = 0, pool_bytes = 0;
  bool cold = false;                              // pool larger than 4 x the 80 MB cache
  bool verified = false;
  std::string note;
  std::string profile_table;                      // BenchOptions::profile
};

class Runner {
 public:
  explicit Runner(vk::Context& ctx);
  vk::Context& context() { return ctx_; }
  vk::PipelineCache& pipelines() { return pipes_; }

  // barrier=false drops the barrier between consecutive calls (only meaningful for dependent chains: it must then FAIL).
  ParityResult parity(const KernelDef& def, const Params& variant, const Params& shape, const std::string& kind, uint64_t seed = 1, bool barrier = true);
  BenchResult bench(const KernelDef& def, const Params& variant, const Params& shape, const BenchOptions& opts = {});

 private:
  vk::Context& ctx_;
  vk::PipelineCache pipes_;
};

}  // namespace rue::kernels
