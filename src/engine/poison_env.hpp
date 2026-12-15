// Test-only environment switches that fill memory with a 32-bit pattern (RUE_PLAN_POISON, RUE_STEP_POISON, RUE_CELL_POISON, RUE_PREFILL_POISON):
// one parser for their values, so a malformed value is a clear error that names the variable instead of a standard-library exception.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "common/common.hpp"

namespace rue::engine {

// The 32-bit pattern in the environment variable `name` (decimal, 0x hexadecimal or 0 octal); nullopt when the variable is unset or empty.
// Throws rue::Error for text that is not a number (also trailing characters and a minus sign) and for a value wider than 32 bits.
inline std::optional<uint32_t> env_pattern32(const char* name) {
  const char* e = std::getenv(name);
  if (!e || !*e) return std::nullopt;
  char* end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(e, &end, 0);
  if (end == e || *end != '\0' || std::strchr(e, '-')) fail("%s=\"%s\" is not a number (expected a 32-bit pattern such as 0x7fc07fc0)", name, e);
  if (errno == ERANGE || v > 0xffffffffull) fail("%s=\"%s\" is wider than 32 bits", name, e);
  return static_cast<uint32_t>(v);
}

// Parses all four switches now (GpuCore's constructor calls it), so that a bad value fails at start on the calling thread and not later inside a worker thread.
void check_poison_environment();

}  // namespace rue::engine
