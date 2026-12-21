// GPU check of RUE_VRAM_LIMIT_MIB (label gpu): the card pretends to be smaller. The device-local heap the engine sees is capped, the budget follows, and an arena that would take the
// device-local heap past the cap fails with the driver's own "out of device memory" wording, while smaller ones fit.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "vk/memory.hpp"

using namespace rue::vk;

static int g_bad = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what);
  if (!ok) ++g_bad;
}

int main() {
  setenv("RUE_VRAM_LIMIT_MIB", "1536", 1);
  try {
    Context ctx;
    const uint64_t limit = 1536ull << 20;
    check(ctx.info().vram_limit == limit, "the limit is read");
    uint64_t big = 0;
    for (const HeapInfo& h : ctx.heap_budgets())
      if (h.device_local) big = std::max(big, h.size);
    check(big == limit, "the device-local heap is capped to the limit");
    check(ctx.device_memory_available(0) <= limit, "the available memory is below the limit");
    Arena::Options o;
    o.kind = Arena::Kind::Device;
    o.prefer_mapped = false;
    o.bytes = 600ull << 20;
    o.name = "limit-a";
    Arena a(ctx, o);
    o.name = "limit-b";
    Arena b(ctx, o);
    check(true, "two arenas of 600 MiB fit under 1,536 MiB");
    o.name = "limit-c";
    bool failed = false;
    try {
      Arena c(ctx, o);
    } catch (const rue::Error& e) {
      failed = std::string(e.what()).find("out of device memory") != std::string::npos;
    }
    check(failed, "a third arena of 600 MiB is refused as out of device memory");
    check(ctx.allocated_bytes(0) + ctx.allocated_bytes(1) + ctx.allocated_bytes(2) >= (1200ull << 20), "the engine's own counter holds the two arenas");
  } catch (const std::exception& e) {
    std::printf("  FAIL exception: %s\n", e.what());
    return 1;
  }
  std::printf(g_bad ? "FAILED: %d\n" : "all passed\n", g_bad);
  return g_bad ? 1 : 0;
}
