// rue-vkinfo: which device the engine picked, what it relies on, memory heaps/types, and a proof that directly mapped
// device-local memory works (map, write, read back from a shader).
//   rue-vkinfo [--device X] [--probe-mib N] [--no-probe] [--validation] [--latency]
// Exit code 0 when the device passes the feature check and every memory probe; 1 on a failed probe; 2 on errors
// (including a device that lacks required features: the message lists exactly what is missing).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <algorithm>
#include <vector>

#include "vk/builtin.hpp"
#include "vk/probe.hpp"
#include "vk/recorder.hpp"

using namespace rue::vk;

// submit + wait round trips of a chain of N dependent one-thread dispatches, for the three wait modes (host wall clock,
// microseconds; median / p10 / p90 of 300 round trips after a 300 ms spin-up that keeps the clocks up).
static void latency_report(Context& ctx, PipelineCache& pc) {
  struct PC {
    uint64_t src, dst;
  };
  Arena a(ctx, Arena::Options{4096, Arena::Kind::Device, true, "lat"});
  Allocation x = a.alloc(256);
  const Pipeline& inc = pc.get("probe_inc", {}, 32);
  Submitter sub(ctx);
  std::printf("round trip of submit + wait (host clock, us): chain of N dependent dispatches + barrier\n");
  std::printf("  %6s  %-10s %9s %9s %9s %12s\n", "N", "wait", "median", "p10", "p90", "GPU window");
  for (uint32_t n : {1u, 100u, 1000u}) {
    Recorder::Options ro;
    ro.profile = ProfileMode::Frame;
    Recorder timed(ctx, ro);   // same chain with a timestamp pair: only used to read the GPU window afterwards
    Recorder rec(ctx);         // the plain buffer: the round trips are measured on this one
    for (Recorder* r : {&rec, &timed}) {
      r->begin();
      for (uint32_t i = 0; i < n; ++i) {
        r->dispatch(inc, PC{x.address, x.address}, 1);
        if (i + 1 < n) r->barrier();
      }
      r->end();
    }
    double t0 = rue::now_s();
    while (rue::now_s() - t0 < 0.3) {   // spin-up: the card must be busy, or the clocks sit low
      sub.submit(rec);
      sub.wait(Submitter::Wait::Poll);
    }
    for (auto mode : {Submitter::Wait::Poll, Submitter::Wait::Block, Submitter::Wait::QueueIdle}) {
      std::vector<double> t;
      double gpu = 0;
      for (int i = 0; i < 300; ++i) {
        double s0 = rue::now_s();
        sub.submit(rec);
        sub.wait(mode);
        t.push_back((rue::now_s() - s0) * 1e6);
      }
      sub.submit(timed);
      sub.wait(Submitter::Wait::Poll);
      gpu = timed.frame_us();
      std::sort(t.begin(), t.end());
      std::printf("  %6u  %-10s %9.1f %9.1f %9.1f %9.1f us\n", n, mode == Submitter::Wait::Poll ? "poll" : mode == Submitter::Wait::Block ? "block" : "queue-idle",
                  t[t.size() / 2], t[t.size() / 10], t[t.size() * 9 / 10], gpu);
    }
  }
}

int main(int argc, char** argv) {
  Context::Options opts;
  size_t probe_mib = 64;
  bool probe = true, latency = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--device") && i + 1 < argc) opts.device = argv[++i];
    else if (!std::strcmp(argv[i], "--probe-mib") && i + 1 < argc) probe_mib = static_cast<size_t>(std::atol(argv[++i]));
    else if (!std::strcmp(argv[i], "--no-probe")) probe = false;
    else if (!std::strcmp(argv[i], "--validation")) opts.validation = true;
    else if (!std::strcmp(argv[i], "--latency")) latency = true;
    else {
      std::fprintf(stderr, "usage: rue-vkinfo [--device INDEX|0xPCIID|NAME] [--probe-mib N] [--no-probe] [--validation] [--latency]\n");
      return 2;
    }
  }
  try {
    Context ctx(opts);
    std::fputs(ctx.describe().c_str(), stdout);
    PipelineCache pc(ctx);
    pc.add_shaders(builtin_shaders());
    if (latency) latency_report(ctx, pc);
    if (!probe) return 0;
    int bad = 0;
    std::printf("memory probes (%zu MiB each):\n", probe_mib);
    if (ctx.direct_map_available()) {
      MemoryProbe m = run_memory_probe(ctx, pc, probe_mib << 20, true);
      std::printf("  direct mapping of device-local memory: %s\n", m.summary().c_str());
      if (!m.host_visible) {
        std::printf("  FAIL: the arena was not mapped although direct_map_available() is true\n");
        ++bad;
      }
      if (!m.ok()) ++bad;
    } else {
      std::printf("  direct mapping of device-local memory: not available on this device/configuration (staging path only)\n");
    }
    MemoryProbe s = run_memory_probe(ctx, pc, probe_mib << 20, false);
    std::printf("  staging path (plain VRAM): %s\n", s.summary().c_str());
    if (!s.ok()) ++bad;
    std::printf("%s\n", bad ? "RESULT: FAIL" : "RESULT: PASS");
    return bad ? 1 : 0;
  } catch (const rue::Error& e) {
    std::fprintf(stderr, "rue-vkinfo: %s\n", e.what());
    return 2;
  }
}
