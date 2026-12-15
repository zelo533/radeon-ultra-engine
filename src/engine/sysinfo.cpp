#include "engine/sysinfo.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace rue::engine {

MemStatus read_mem_status() {
  MemStatus m;
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return m;
  char line[256];
  while (fgets(line, sizeof line, f)) {
    unsigned long long v;
    if (sscanf(line, "VmRSS: %llu kB", &v) == 1) m.rss_kb = v;
    else if (sscanf(line, "RssAnon: %llu kB", &v) == 1) m.anon_kb = v;
    else if (sscanf(line, "RssFile: %llu kB", &v) == 1) m.file_kb = v;
    else if (sscanf(line, "VmHWM: %llu kB", &v) == 1) m.hwm_kb = v;
  }
  fclose(f);
  return m;
}

RssSampler::RssSampler(unsigned interval_ms) {
  th_ = std::thread([this, interval_ms] {
    while (run_.load(std::memory_order_relaxed)) {
      MemStatus m = read_mem_status();
      uint64_t o = rss_.load();
      while (m.rss_kb > o && !rss_.compare_exchange_weak(o, m.rss_kb)) {}
      o = anon_.load();
      while (m.anon_kb > o && !anon_.compare_exchange_weak(o, m.anon_kb)) {}
      o = file_.load();
      while (m.file_kb > o && !file_.compare_exchange_weak(o, m.file_kb)) {}
      std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms));
    }
  });
}

MemStatus RssSampler::stop() {
  if (!stopped_) {
    run_ = false;
    if (th_.joinable()) th_.join();
    stopped_ = true;
    final_.rss_kb = rss_;
    final_.anon_kb = anon_;
    final_.file_kb = file_;
    final_.hwm_kb = read_mem_status().hwm_kb;
  }
  return final_;
}

RssSampler::~RssSampler() { stop(); }

Residency measure_residency(const uint8_t* base, size_t len) {
  Residency r;
  const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t step = size_t(1) << 30;
  std::vector<unsigned char> vec(step / page + 1);
  for (size_t off = 0; off < len; off += step) {
    size_t n = std::min(step, len - off);
    if (mincore(const_cast<uint8_t*>(base) + off, n, vec.data()) != 0) break;
    size_t np = (n + page - 1) / page;
    r.pages += np;
    for (size_t i = 0; i < np; ++i) r.resident += vec[i] & 1;
  }
  return r;
}

bool drop_file_cache(const std::string& path, size_t offset, size_t length) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  int rc = posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length), POSIX_FADV_DONTNEED);
  close(fd);
  return rc == 0;
}

}  // namespace rue::engine
