// Radeon Ultra Engine: small shared utilities (errors, logging, timing, environment, read-only file maps).
// Foundation of the tree: change with care, everything else builds on it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace rue {

// Fatal, reported errors. Library code throws; programs catch at top level and exit non-zero.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string strf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
[[noreturn]] void fail(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

enum class LogLevel { Error = 0, Warn = 1, Info = 2, Debug = 3 };
void set_log_level(LogLevel level);          // default Info, or RUE_LOG=error|warn|info|debug
LogLevel log_level();
void logf(LogLevel level, const char* fmt, ...) __attribute__((format(printf, 2, 3)));

#define RUE_ERROR(...) ::rue::logf(::rue::LogLevel::Error, __VA_ARGS__)
#define RUE_WARN(...) ::rue::logf(::rue::LogLevel::Warn, __VA_ARGS__)
#define RUE_INFO(...) ::rue::logf(::rue::LogLevel::Info, __VA_ARGS__)
#define RUE_DEBUG(...) ::rue::logf(::rue::LogLevel::Debug, __VA_ARGS__)

double now_s();                               // monotonic clock, seconds

std::string env_str(const char* name, const std::string& fallback = "");
long env_long(const char* name, long fallback);
bool env_flag(const char* name, bool fallback = false);   // 1/true/yes/on

// Read-only memory map of a whole file. Move-only. Throws Error when the file cannot be mapped.
class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  const std::string& path() const { return path_; }
  bool valid() const { return data_ != nullptr; }

  void advise_random() const;                       // scattered small reads (lookup tables)
  void advise_sequential() const;                   // one pass front to back
  void will_need(size_t offset, size_t length) const;   // start read-ahead of a range
  void populate(size_t offset, size_t length) const;    // fault a range in now (blocks)

 private:
  void close_() noexcept;
  uint8_t* data_ = nullptr;
  size_t size_ = 0;
  std::string path_;
};

}  // namespace rue
