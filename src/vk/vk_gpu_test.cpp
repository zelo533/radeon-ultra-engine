// GPU checks of rue_vk (label gpu): device selection, arenas (mapped and staged), pipelines, recording/replay, barriers,
// profiling, the step buffer, submission waits. Run through `tools/box gpu KEY -n NAME -- ./build/src/vk/rue_vk_gpu_test`.
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

#include "vk/builtin.hpp"
#include "vk/probe.hpp"
#include "vk/recorder.hpp"

using namespace rue::vk;

static int g_bad = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what);
  if (!ok) ++g_bad;
}

struct IncPC {
  uint64_t src, dst;
};

template <class F>
static bool throws(F f) {
  try {
    f();
  } catch (const rue::Error&) {
    return true;
  }
  return false;
}

int main() {
  try {
    Context ctx;
    const bool no_map_env = rue::env_flag("RUE_NO_DIRECT_MAP");
    std::printf("device: %s\n", ctx.info().name.c_str());
    check(ctx.info().family != rue::vk::GpuFamily::Unknown || !rue::env_str("RUE_DEVICE").empty(), "default device is an RDNA3 desktop card (Navi 31 / 32 / 33)");
    check(ctx.info().subgroup_min <= 32 && ctx.info().subgroup_max >= 64, "subgroup sizes 32 and 64 selectable");
    check(ctx.info().max_push_constants >= 256, "256 byte push constants");
    check(ctx.info().timestamp_valid_bits > 0, "timestamps");
    check(no_map_env ? !ctx.direct_map_available() : true, "RUE_NO_DIRECT_MAP disables direct mapping");

    PipelineCache pc(ctx);
    pc.add_shaders(builtin_shaders());

    // ---- memory probes ----
    if (ctx.direct_map_available()) {
      MemoryProbe m = run_memory_probe(ctx, pc, 32u << 20, true);
      std::printf("  %s\n", m.summary().c_str());
      check(m.host_visible && m.device_local && m.ok(), "directly mapped VRAM: shader reads CPU data, CPU reads shader data");
    }
    {
      MemoryProbe m = run_memory_probe(ctx, pc, 32u << 20, false);
      std::printf("  %s\n", m.summary().c_str());
      check(!m.host_visible && m.ok(), "plain VRAM through staging: both directions");
    }

    // ---- arena behaviour ----
    {
      Arena a(ctx, Arena::Options{1 << 20, Arena::Kind::Device, true, "t"});
      Allocation x = a.alloc(10), y = a.alloc(1000, 4096), z = a.alloc(1);
      check(x.address % kAllocAlign == 0 && y.address % 4096 == 0 && z.address % kAllocAlign == 0, "alignment");
      check(y.offset >= x.offset + 10 && z.offset >= y.offset + 1000, "allocations do not overlap");
      check(y.address == a.address(y.offset), "address = base + offset");
      size_t m = a.mark();
      a.alloc(4096);
      a.release(m);
      check(a.used() == m, "mark/release");
      check(throws([&] { a.alloc(2 << 20); }), "overflow throws");
      check(throws([&] { Arena b(ctx, Arena::Options{kMaxArenaBytes + 1, Arena::Kind::Device, true, "big"}); }), "arena above 2 GiB is refused");
      std::vector<uint8_t> data(5000), back(5000);
      for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 7 + 1);
      y.upload(data.data(), data.size() > 1000 ? 1000 : data.size());
      y.download(back.data(), 1000);
      check(std::memcmp(data.data(), back.data(), 1000) == 0, "upload/download round trip");
      check(throws([&] { y.upload(data.data(), 2000); }), "upload past the allocation throws");
      z.arena->fill_zero(z.offset, 4);
    }
    {
      ArenaSet::Options so;
      so.chunk = 48u << 20;
      so.name = "set";
      ArenaSet set(ctx, so);
      Allocation a = set.alloc(40u << 20), b = set.alloc(40u << 20), c = set.alloc(1000);
      check(set.arena_count() >= 2 && a.arena != b.arena && a.address != b.address, "arena set grows by arenas");
      check(c.arena == b.arena, "small allocation goes to the newest arena with room");
      check(throws([&] { set.alloc(kMaxArenaBytes); }), "allocation above the arena limit throws");
      ArenaSet::Options so2;
      so2.reserve = 1ull << 40;
      ArenaSet greedy(ctx, so2);
      check(throws([&] { greedy.alloc(1u << 20); }), "reserve above the budget -> clear error, no allocation");
      uint64_t avail = ctx.device_memory_available();
      std::printf("  device memory available (budget - usage - reserve): %.2f GiB\n", avail / 1073741824.0);
      check(avail > (1ull << 28), "some device memory is available");
    }

    // ---- pipelines ----
    {
      const Pipeline& p1 = pc.get("probe_inc", {}, 32);
      const Pipeline& p2 = pc.get("probe_inc", {}, 32);
      PipelineDesc d64;   // local_size_x of probe_inc is 32: a wave64 pipeline cannot require full subgroups
      d64.shader = "probe_inc";
      d64.subgroup = 64;
      d64.full_subgroups = false;
      const Pipeline& p3 = pc.get(d64);
      check(&p1 == &p2 && &p1 != &p3, "pipeline cache keyed by subgroup size");
      check(throws([&] { pc.get("probe_inc", {}, 16); }), "subgroup size 16 refused");
      check(throws([&] { pc.get("nope", {}, 32); }), "unknown shader refused");
    }

    {   // driver pipeline cache: save, start a second context from the file, create a pipeline there
      const char* path = "rue_vk_gpu_test.pipeline_cache";
      pc.save_driver_cache(path);
      std::ifstream f(path, std::ios::binary | std::ios::ate);
      size_t sz = f ? static_cast<size_t>(f.tellg()) : 0;
      std::printf("  driver pipeline cache blob: %zu bytes\n", sz);
      check(sz > 32, "driver pipeline cache saved");
      Context::Options o2;
      o2.pipeline_cache_file = path;
      Context ctx2(o2);
      PipelineCache pc2(ctx2);
      pc2.add_shaders(builtin_shaders());
      pc2.get("probe_inc", {}, 32);
      check(pc2.pipeline_count() == 1, "second context starts from the saved pipeline cache");
      std::remove(path);
    }

    // ---- recording, replay, barriers ----
    Arena work(ctx, Arena::Options{1 << 20, Arena::Kind::Device, true, "work"});
    Allocation ca = work.alloc(256), cb = work.alloc(256);
    const Pipeline& inc = pc.get("probe_inc", {}, 32);
    Recorder rec(ctx);
    Submitter sub(ctx);
    const uint32_t N = 1000;
    {
      uint32_t zero = 0;
      ca.upload(&zero, 4);
      cb.upload(&zero, 4);
      // ping-pong chain ca -> cb -> ca ...: every dispatch reads the previous one's result
      rec.begin();
      for (uint32_t i = 0; i < N; ++i) {
        uint64_t s = (i & 1) ? cb.address : ca.address, d = (i & 1) ? ca.address : cb.address;
        rec.dispatch(inc, IncPC{s, d}, 1);
        rec.barrier();
      }
      rec.end();
      check(rec.stats().dispatches == N && rec.stats().barriers == N, "recorder stats");
      for (int rep = 0; rep < 3; ++rep) {
        sub.submit(rec);
        sub.wait(Submitter::Wait::Poll);
      }
      uint32_t va = 0, vb = 0;
      ca.download(&va, 4);
      cb.download(&vb, 4);
      // N even: each replay ends with the last write into ca; replay 2 reads ca (value N) ... the chain is in order, so
      // the count carries: after 3 replays ca = 3N and cb = 3N - 1
      check(va == 3 * N && vb == 3 * N - 1, "1000 dependent dispatches x 3 replays count exactly (barrier works, replay works)");
      std::printf("  ca=%u cb=%u\n", va, vb);
    }
    {
      // two recorders in ONE submit; the second starts where the first ended (barrier at the end of the first)
      uint32_t zero = 0;
      ca.upload(&zero, 4);
      Recorder r1(ctx), r2(ctx);
      for (Recorder* r : {&r1, &r2}) {
        r->begin();
        for (int i = 0; i < 100; ++i) {
          r->dispatch(inc, IncPC{ca.address, ca.address}, 1);
          r->barrier();
        }
        r->end();
      }
      sub.submit({&r1, &r2});
      sub.wait(Submitter::Wait::Block);
      uint32_t v = 0;
      ca.download(&v, 4);
      check(v == 200, "two command buffers in one vkQueueSubmit2, executed in order");
      auto rb = read_back_as<uint32_t>(ca, 1);
      auto rb2 = read_back(ca, 4);
      uint32_t v2;
      std::memcpy(&v2, rb2.data(), 4);
      check(rb[0] == 200 && v2 == 200, "read_back / read_back_as debug helpers");
    }
    {
      // wait modes
      for (auto mode : {Submitter::Wait::Poll, Submitter::Wait::Block, Submitter::Wait::QueueIdle}) {
        uint32_t zero = 0;
        ca.upload(&zero, 4);
        Recorder r(ctx);
        r.begin();
        r.dispatch(inc, IncPC{ca.address, ca.address}, 1);
        r.end();
        // warm up, then median of 200 round trips
        std::vector<double> t;
        for (int i = 0; i < 220; ++i) {
          double t0 = rue::now_s();
          sub.submit(r);
          sub.wait(mode);
          if (i >= 20) t.push_back((rue::now_s() - t0) * 1e6);
        }
        std::sort(t.begin(), t.end());
        uint32_t v = 0;
        ca.download(&v, 4);
        std::printf("  submit+wait round trip of one dispatch (%s): median %.1f us, p10 %.1f, p90 %.1f\n",
                    mode == Submitter::Wait::Poll ? "poll" : mode == Submitter::Wait::Block ? "block" : "queue-idle", t[t.size() / 2], t[t.size() / 10],
                    t[t.size() * 9 / 10]);
        check(v == 220, "wait mode completes every submission");
      }
    }
    {
      // profiling
      Recorder::Options po;
      po.profile = ProfileMode::Dispatches;
      Recorder pr(ctx, po);
      const Pipeline& fill = pc.get("fill_index", {}, 32);
      Allocation big = work.alloc(256 * 1024);
      pr.begin();
      for (int i = 0; i < 20; ++i) {
        pr.dispatch(inc, IncPC{ca.address, ca.address}, 1);
        pr.barrier();
        struct FP {
          uint64_t d;
          uint32_t n, seed;
        } fp{big.address, 65536, 1};
        pr.dispatch(fill, fp, 256);
        pr.barrier();
      }
      pr.end();
      sub.submit(pr);
      sub.wait();
      auto e = pr.profile();
      std::printf("%s", pr.profile_table().c_str());
      check(e.size() == 2 && e[0].calls == 20 && e[1].calls == 20 && e[0].total_us > 0, "per-kernel profile table (2 kernels x 20 calls)");
      check(pr.frame_us() > 0, "frame time");
    }
    {
      // the step buffer: the recorded command buffer never changes, the CPU writes new inputs every step
      HostBuffer step(ctx, 4096, HostBuffer::Use::ToDevice, "step-in");
      HostBuffer res(ctx, 4096, HostBuffer::Use::FromDevice, "step-out");
      Recorder r(ctx);
      r.begin();
      r.dispatch(inc, IncPC{step.address(), res.address()}, 1);
      r.end();
      bool all = true;
      for (uint32_t k = 0; k < 50; ++k) {
        *step.as<uint32_t>() = 1000 + k * 3;
        sub.submit(r);
        sub.wait();
        if (*res.as<uint32_t>() != 1001 + k * 3) all = false;
      }
      std::printf("  step buffer memory: in %s, out %s\n", step.in_vram() ? "VRAM (BAR)" : "host memory", res.in_vram() ? "VRAM (BAR)" : "host memory");
      check(all, "step buffer: 50 replays of one command buffer with new CPU-written inputs");
    }
    if (g_bad) {
      std::printf("RESULT: FAIL (%d)\n", g_bad);
      return 1;
    }
    std::printf("RESULT: PASS\n");
    return 0;
  } catch (const rue::Error& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
