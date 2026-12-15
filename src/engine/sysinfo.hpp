// Radeon Ultra Engine, engine: small host-side measuring helpers (resident set size sampling, page-cache residency).
//
#pragma once

#include <atomic>
#include <cstdint>
#include <thread>

#include "common/common.hpp"

namespace rue::engine {

struct MemStatus {
  uint64_t rss_kb = 0, anon_kb = 0, file_kb = 0, hwm_kb = 0;   // VmRSS, RssAnon, RssFile, VmHWM of /proc/self/status
};
MemStatus read_mem_status();

// Samples /proc/self/status every `interval_ms` on a background thread and keeps the peaks.
class RssSampler {
 public:
  explicit RssSampler(unsigned interval_ms = 20);
  ~RssSampler();
  RssSampler(const RssSampler&) = delete;
  RssSampler& operator=(const RssSampler&) = delete;
  MemStatus stop();   // peaks seen so far (each field is its own maximum); ends the thread
 private:
  std::atomic<bool> run_{true};
  std::atomic<uint64_t> rss_{0}, anon_{0}, file_{0};
  std::thread th_;
  bool stopped_ = false;
  MemStatus final_;
};

// How much of [base, base+len) is in the page cache (mincore). `base` must be page aligned (mmap results are).
struct Residency {
  uint64_t pages = 0, resident = 0;
  double fraction() const { return pages ? double(resident) / double(pages) : 1.0; }
};
Residency measure_residency(const uint8_t* base, size_t len);

// Asks the kernel to drop the clean cached pages of a file range (POSIX_FADV_DONTNEED). Pages that another process keeps
// mapped stay; use measure_residency afterwards to see how cold the file really is. Returns false when the file cannot be opened.
bool drop_file_cache(const std::string& path, size_t offset = 0, size_t length = 0);   // length 0 = the whole file

}  // namespace rue::engine
