#include "common/common.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <utility>

namespace rue {

static std::string vstrf(const char* fmt, va_list ap) {
  va_list ap2;
  va_copy(ap2, ap);
  int n = std::vsnprintf(nullptr, 0, fmt, ap2);
  va_end(ap2);
  if (n < 0) return "(format error)";
  std::string s(static_cast<size_t>(n), '\0');
  std::vsnprintf(s.data(), s.size() + 1, fmt, ap);
  return s;
}

std::string strf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  return s;
}

void fail(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  throw Error(s);
}

static LogLevel initial_level() {
  const char* e = std::getenv("RUE_LOG");
  if (!e) return LogLevel::Info;
  if (!std::strcmp(e, "error")) return LogLevel::Error;
  if (!std::strcmp(e, "warn")) return LogLevel::Warn;
  if (!std::strcmp(e, "debug")) return LogLevel::Debug;
  return LogLevel::Info;
}

static std::atomic<int>& level_ref() {
  static std::atomic<int> level{static_cast<int>(initial_level())};
  return level;
}

void set_log_level(LogLevel level) { level_ref().store(static_cast<int>(level)); }
LogLevel log_level() { return static_cast<LogLevel>(level_ref().load()); }

void logf(LogLevel level, const char* fmt, ...) {
  if (static_cast<int>(level) > level_ref().load()) return;
  static const char* const tags[] = {"error", "warn", "info", "debug"};
  va_list ap;
  va_start(ap, fmt);
  std::string s = vstrf(fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "[rue %s] %s\n", tags[static_cast<int>(level)], s.c_str());
}

double now_s() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

std::string env_str(const char* name, const std::string& fallback) {
  const char* e = std::getenv(name);
  return (e && *e) ? std::string(e) : fallback;
}

long env_long(const char* name, long fallback) {
  const char* e = std::getenv(name);
  if (!e || !*e) return fallback;
  char* end = nullptr;
  long v = std::strtol(e, &end, 0);
  return (end && *end == '\0') ? v : fallback;
}

bool env_flag(const char* name, bool fallback) {
  const char* e = std::getenv(name);
  if (!e || !*e) return fallback;
  return !std::strcmp(e, "1") || !std::strcmp(e, "true") || !std::strcmp(e, "yes") || !std::strcmp(e, "on");
}

MappedFile::MappedFile(const std::string& path) : path_(path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) fail("cannot open %s: %s", path.c_str(), std::strerror(errno));
  struct stat st;
  if (::fstat(fd, &st) != 0) {
    int e = errno;
    ::close(fd);
    fail("cannot stat %s: %s", path.c_str(), std::strerror(e));
  }
  size_ = static_cast<size_t>(st.st_size);
  if (size_ == 0) {
    ::close(fd);
    fail("%s is empty", path.c_str());
  }
  void* p = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
  int e = errno;
  ::close(fd);
  if (p == MAP_FAILED) {
    size_ = 0;
    fail("cannot map %s: %s", path.c_str(), std::strerror(e));
  }
  data_ = static_cast<uint8_t*>(p);
}

MappedFile::~MappedFile() { close_(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)), path_(std::move(other.path_)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    close_();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    path_ = std::move(other.path_);
  }
  return *this;
}

void MappedFile::close_() noexcept {
  if (data_) ::munmap(data_, size_);
  data_ = nullptr;
  size_ = 0;
}

static void advise(const uint8_t* base, size_t size, size_t offset, size_t length, int advice) {
  if (!base || offset >= size) return;
  if (length > size - offset) length = size - offset;
  const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
  size_t start = offset & ~(page - 1);
  ::madvise(const_cast<uint8_t*>(base) + start, length + (offset - start), advice);
}

void MappedFile::advise_random() const { advise(data_, size_, 0, size_, MADV_RANDOM); }
void MappedFile::advise_sequential() const { advise(data_, size_, 0, size_, MADV_SEQUENTIAL); }
void MappedFile::will_need(size_t offset, size_t length) const { advise(data_, size_, offset, length, MADV_WILLNEED); }
void MappedFile::populate(size_t offset, size_t length) const {
#ifdef MADV_POPULATE_READ
  advise(data_, size_, offset, length, MADV_POPULATE_READ);
#else
  advise(data_, size_, offset, length, MADV_WILLNEED);
#endif
}

}  // namespace rue
