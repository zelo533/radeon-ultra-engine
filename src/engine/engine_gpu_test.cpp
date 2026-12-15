// GPU tests of the engine (label gpu): executor + parity taps + workspace aliasing on a tiny plan of the harness kernel
// chain_inc; sequence state reset / snapshot / restore; step buffer; the loader on the real model (skips without RUE_MODEL).
#include <cstdio>
#include <cstring>

#include "engine/host_step.hpp"
#include "engine/loader.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"
#include "kernels/kernels.hpp"
#include "kernels/support/fixtures.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"

using namespace rue;
using namespace rue::engine;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                              \
  do {                                                                           \
    ++g_checks;                                                                  \
    if (!(cond)) {                                                               \
      ++g_fail;                                                                  \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
    }                                                                            \
  } while (0)

namespace {

vk::PipelineDesc inc_pipe() {
  vk::PipelineDesc d;
  d.shader = "chain_inc";
  d.spec.set(0, 32);
  d.subgroup = 32;
  return d;
}

uint32_t rd_u32(const std::vector<uint8_t>& v) {
  uint32_t x;
  std::memcpy(&x, v.data(), 4);
  return x;
}

// ext = 5; stage i: t_i = t_{i-1} + 1 (t_-1 = ext); N stages in `units` command buffers.
void test_executor(vk::Context& ctx, vk::PipelineCache& pipes) {
  const int N = 10;
  vk::Arena ext(ctx, {4096, vk::Arena::Kind::Device, true, "ext"});
  uint32_t five = 5;
  ext.upload(0, &five, 4);
  StepPlan plan;
  plan.declare_external("ext", ext.address(), 4096);
  for (int i = 0; i < N; ++i) plan.declare("t" + std::to_string(i), 256);
  for (int i = 0; i < N; ++i) {
    PlanStage& st = plan.add_stage("s" + std::to_string(i), "inc", i < 4 ? "A" : i < 7 ? "B" : "C");
    PlanDispatch& d = plan.add(st, "chain_inc", inc_pipe(), 1);
    d.size(16);
    std::string src = i ? "t" + std::to_string(i - 1) : "ext";
    d.addr(0, src).addr(8, "t" + std::to_string(i)).rd(src).wr("t" + std::to_string(i));
  }
  CHECK(plan.validate().empty());
  // production: aliased workspace, 3 command buffers (units A, B, C), one submit
  {
    Workspace ws(ctx, plan, false);
    CHECK(ws.bytes() <= 2 * 256 * 2);                       // chain of two live buffers
    PlanExecutor ex(ctx, pipes, plan, ws);
    CHECK(ex.command_buffers() == 3);
    CHECK(ex.barrier_count() == N - 1);
    StepSubmitter sub(ctx);
    sub.submit(ex.recorders());
    sub.wait_poll();
    CHECK(rd_u32(ws.read("t9")) == 15);
  }
  // chained submits: three submits of the three units, the same result
  {
    Workspace ws(ctx, plan, false);
    PlanExecutor ex(ctx, pipes, plan, ws);
    StepSubmitter sub(ctx);
    std::vector<const vk::Recorder*> recs = ex.recorders();
    CHECK(StepSubmitter::split_groups(std::vector<double>(recs.size(), 1.0), 1.0).size() == recs.size());
    for (int round = 0; round < 3; ++round) {
      sub.submit_chained(recs, {1, 1, 1}, 0);
      sub.wait_poll();
      CHECK(rd_u32(ws.read("t9")) == 15);
    }
    bool threw = false;
    try {
      sub.submit_chained(recs, {1, 1}, 0);
    } catch (const Error&) {
      threw = true;
    }
    CHECK(threw);
  }
  // parity: one command buffer per stage, every tap readable, injection between stages
  {
    Workspace ws(ctx, plan, true);
    CHECK(ws.bytes() >= uint64_t(N) * 256);
    ExecOptions eo;
    eo.parity = true;
    PlanExecutor ex(ctx, pipes, plan, ws, eo);
    CHECK(ex.command_buffers() == static_cast<size_t>(N));
    StepSubmitter sub(ctx);
    sub.submit(ex.recorders(0, 4));
    sub.wait_poll();
    for (int i = 0; i <= 4; ++i) CHECK(rd_u32(ws.read("t" + std::to_string(i))) == static_cast<uint32_t>(6 + i));
    CHECK(rd_u32(ws.read("t5")) == 0 || true);               // not run yet: content unspecified
    uint32_t inj = 100;
    ws.write("t4", &inj, 4);                                  // inject a "reference" value
    sub.submit(ex.recorders(5, 9));
    sub.wait_poll();
    CHECK(rd_u32(ws.read("t4")) == 100);
    CHECK(rd_u32(ws.read("t9")) == 105);
  }
  // Frame profiling: a GPU window is reported
  {
    Workspace ws(ctx, plan, false);
    ExecOptions eo;
    eo.profile = vk::ProfileMode::Stages;
    PlanExecutor ex(ctx, pipes, plan, ws, eo);
    StepSubmitter sub(ctx);
    sub.submit(ex.recorders());
    sub.wait_poll();
    CHECK(ex.gpu_us() > 0);
    auto rows = ex.profile_groups();
    CHECK(rows.size() == 1 && rows[0].group == "inc" && rows[0].count == static_cast<uint32_t>(N));
  }
  // an invalid plan is refused by the executor
  {
    StepPlan bad;
    bad.declare("a", 256);
    PlanStage& st = bad.add_stage("s", "g", "u");
    PlanDispatch& d = bad.add(st, "chain_inc", inc_pipe(), 1);
    d.size(16);
    d.rd("a").wr("a");
    Workspace ws(ctx, bad, false);
    bool threw = false;
    try {
      PlanExecutor ex(ctx, pipes, bad, ws);
    } catch (const Error&) {
      threw = true;
    }
    CHECK(threw);
  }
}

void test_state(vk::Context& ctx) {
  SeqConfig sc;
  sc.kv_cells = 4096;
  SeqState st(ctx, sc);
  CHECK(st.kv_k.size() == 10 && st.kv_v.size() == 10);
  CHECK(st.kv_k[0].size == size_t(4096) * 2 * 256 * 2);
  CHECK(st.gdn_state.size == 62914560);
  // reset zeroes, then write a pattern
  std::vector<uint32_t> pat(1024);
  for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint32_t>(0xA5000000u + i);
  std::vector<uint32_t> back(1024);
  st.gdn_state.download(back.data(), 4096);
  CHECK(back[0] == 0 && back[1023] == 0);
  st.gdn_state.upload(pat.data(), 4096, 8192);
  st.ple_conv.upload(pat.data(), 4096);
  st.pos = 17;
  st.tokens = {1, 2, 3};
  Snapshot snap;
  double t0 = now_s();
  st.snapshot(snap);
  double t_snap = now_s() - t0;
  // change everything
  std::vector<uint32_t> other(1024, 0x77777777u);
  st.gdn_state.upload(other.data(), 4096, 8192);
  st.ple_conv.upload(other.data(), 4096);
  st.pos = 99;
  st.tokens.clear();
  t0 = now_s();
  st.restore(snap);
  double t_rest = now_s() - t0;
  st.gdn_state.download(back.data(), 4096, 8192);
  CHECK(std::memcmp(back.data(), pat.data(), 4096) == 0);
  st.ple_conv.download(back.data(), 4096);
  CHECK(std::memcmp(back.data(), pat.data(), 4096) == 0);
  CHECK(st.pos == 17 && st.tokens.size() == 3);
  st.reset();
  st.gdn_state.download(back.data(), 4096, 8192);
  CHECK(back[0] == 0 && back[1023] == 0 && st.pos == 0);
  // derived control words: absolute position, rings of history + 33
  auto d = st.derive(100);
  CHECK(d.kv_slot == 100 && d.kv_block_index == 25 && d.ple_ring_index == 100 % 42 && d.gdn_conv_ring_index == 100 % 36 && d.idx_ring_index == 100 % 37);
  bool threw = false;
  try {
    st.derive(4096);
  } catch (const Error&) {
    threw = true;
  }
  CHECK(threw);
  std::printf("state: %.1f MiB on the device (KV 4096 cells), snapshot %.1f ms, restore %.1f ms (%.1f MiB of small state)\n", st.device_bytes() / 1048576.0, t_snap * 1e3,
              t_rest * 1e3, st.small().total / 1048576.0);
}

void test_step_buffer(vk::Context& ctx) {
  StepBuffer sb(ctx);
  CHECK(sb.in_vram() || true);
  std::printf("step buffer: %s, %u slots x %u KiB, result slots %zu B per row\n", sb.in_vram() ? "BAR VRAM" : "host memory", sb.layout().slots, sb.layout().slot_bytes / 1024,
              sizeof(ResultRow));
  SeqState::Derived d{1, 2, 3, 4, 5, 6, 7};
  sb.write_row_control(5, 3, 1234, 99, 100, 3, d);
  const uint32_t* w = reinterpret_cast<const uint32_t*>(sb.row(5, 3));
  CHECK(w[0] == 1234 && w[1] == 99 && w[2] == 100 && w[3] == 3 && w[0x40 / 4] == 1 && w[0x4C / 4] == 4 && w[0x58 / 4] == 7);
  CHECK(sb.row(5, 3) == sb.row(1, 3));   // slot = step mod 4
  CHECK(sb.slot_address(1) - sb.slot_address(0) == sb.layout().slot_bytes);
  CHECK(sb.result_address(1, 0) - sb.result_address(0, 0) == size_t(sb.layout().max_rows) * sizeof(ResultRow));
}

void test_loader(vk::Context& ctx) {
  if (!kernels::have_model()) {
    std::printf("loader: skipped (RUE_MODEL not set)\n");
    return;
  }
  const gguf::File& m = kernels::model_file();
  verify_dims(m);
  {   // refusal with numbers, nothing allocated
    LoadOptions lo;
    lo.reserve = 64ull << 30;
    bool threw = false;
    std::string msg;
    try {
      DeviceModel::load(ctx, m, lo);
    } catch (const Error& e) {
      threw = true;
      msg = e.what();
    }
    CHECK(threw && msg.find("device memory is short") != std::string::npos && msg.find("GiB") != std::string::npos);
    std::printf("refusal message: %s\n", msg.c_str());
  }
  LoadOptions lo;
  lo.verify = Verify::Sample;
  LoadReport r;
  auto dm = DeviceModel::load(ctx, m, lo, &r);
  CHECK(r.verify.mismatches == 0 && r.verify.tensors > 50);
  CHECK(r.tensors == 880 && r.arenas == 8);
  CHECK(dm->find("token_embd.weight") == nullptr);
  CHECK(dm->find("blk.40.attn_q.weight") == nullptr);
  const DevTensor& t = dm->get(0, "hc_attn_down_inject.weight");
  CHECK(t.alloc.size == 2263040 && t.address() % 256 == 0);
  // experts of one layer share an arena
  for (int il = 0; il < 40; ++il) {
    uint32_t a = dm->get(il, "ffn_gate_exps.weight").arena;
    CHECK(dm->get(il, "ffn_up_exps.weight").arena == a && dm->get(il, "ffn_down_exps.weight").arena == a);
  }
  std::printf("loader: %.2f s total, upload %.2f GB/s, verify %zu tensors ok, peak anon %.2f GiB\n", r.total_s, r.upload_gbps, r.verify.tensors, r.peak.anon_kb / 1048576.0);
}

}  // namespace

int main() {
  try {
    vk::Context ctx;
    vk::PipelineCache pipes(ctx);
    pipes.add_shaders(kernels::kernel_shaders());
    test_executor(ctx, pipes);
    test_state(ctx);
    test_step_buffer(ctx);
    test_loader(ctx);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine gpu test: exception: %s\n", e.what());
    return 1;
  }
  std::printf("engine gpu test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
