#include "common/common.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>

int main() {
  int bad = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      ++bad;
    }
  };
  check(rue::strf("%d-%s", 7, "x") == "7-x", "strf");
  bool threw = false;
  try {
    rue::fail("boom %d", 3);
  } catch (const rue::Error& e) {
    threw = std::strcmp(e.what(), "boom 3") == 0;
  }
  check(threw, "fail throws Error with the message");
  double a = rue::now_s(), b = rue::now_s();
  check(b >= a, "monotonic clock");
  check(rue::env_long("RUE_NO_SUCH_VARIABLE", 42) == 42, "env_long fallback");
  check(!rue::env_flag("RUE_NO_SUCH_VARIABLE"), "env_flag fallback");

  const char* path = "rue_common_test.tmp";
  {
    std::ofstream f(path, std::ios::binary);
    f << "hello map";
  }
  {
    rue::MappedFile m(path);
    check(m.valid() && m.size() == 9 && std::memcmp(m.data(), "hello map", 9) == 0, "map a file");
    m.advise_random();
    m.will_need(0, 9);
    m.populate(0, 9);
    rue::MappedFile n(std::move(m));
    check(n.valid() && !m.valid(), "move");
  }
  std::remove(path);
  threw = false;
  try {
    rue::MappedFile m("/no/such/file/for/rue");
  } catch (const rue::Error&) {
    threw = true;
  }
  check(threw, "missing file throws");

  if (bad) return 1;
  std::puts("common: ok");
  return 0;
}
