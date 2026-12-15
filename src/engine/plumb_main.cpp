// rue-plumb: proves the plumbing of a token step with a SYNTHETIC plan built from kernels that exist today.
//
// 40 "layers" of the real hyper-connection matrices (hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up) and the
// real shared-expert matrices (gate, up, down) of the model, run through the harness kernel mv_q8, with the same barrier
// structure as a real token: 10 stages per layer (6 mat-vec stages + 4 tiny dependent stages standing for router / top-8 /
// scale / write), plus a start stage and a head stage = 402 stages, 442 dispatches, one command buffer per layer (42), ONE submit.
// Data flow is only declared (the activations are constant buffers: there is no act32 producer kernel yet), except the
// start stage, whose activations are read from the STEP BUFFER (row 1 of the slot): the host writes token-dependent int8
// activations there every step, the first mat-vec writes 512 floats into a host-visible probe buffer, and every N steps the
// host compares probe values with a CPU reference (real Q8_0 row decoded by src/quant) => the step buffer, the upload of real
// weights, the push-constant patching and the replay are all exercised. The last stage increments a step counter in the probe.
//
// The loop is the simple loop of DESIGN 8.3 (a): write step buffer (real hash, real gather of 16 n-gram rows, real embedding
// row), submit, poll the fence, read the probe. Host time per part and the total are reported next to the GPU timestamps.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "engine/host_step.hpp"
#include "engine/loader.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"
#include "kernels/kernel.hpp"
#include "kernels/kernels.hpp"
#include "quant/quant.hpp"
#include "vk/context.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

struct McPush {   // mirrors glsl/mv_q8.comp (48 bytes with the C++ tail padding, as the harness pushes it)
  uint64_t w, xq, xd, y;
  uint32_t rows, nb, mat_dw;
  uint32_t pad;
};

vk::PipelineDesc mv_pipe() {
  vk::PipelineDesc d;
  d.shader = "mv_q8";
  d.spec.set(0, 128).set(1, 32).set(2, 0);   // wg 128, 32 lanes per row, xor-shuffle reduction
  d.subgroup = 32;
  return d;
}
vk::PipelineDesc inc_pipe() {
  vk::PipelineDesc d;
  d.shader = "chain_inc";
  d.spec.set(0, 32);
  d.subgroup = 32;
  return d;
}

// One mat-vec dispatch of tensor `wname` (device address patched from the buffer of that name).
PlanDispatch& matvec(StepPlan& p, PlanStage& st, const std::string& wname, const gguf::Tensor& t, const std::string& xq, uint64_t xq_off, const std::string& xd,
                     uint64_t xd_off, const std::string& y) {
  if (t.type != gguf::Type::Q8_0) fail("%s is not Q8_0", t.name.c_str());
  const uint32_t K = static_cast<uint32_t>(t.dims[0]), rows = static_cast<uint32_t>(t.dims[1]);
  PlanDispatch& d = p.add(st, "mv_q8", mv_pipe(), (rows + 3) / 4, 1, 1);
  d.size(sizeof(McPush));
  d.addr(0, wname).addr(8, xq, xq_off).addr(16, xd, xd_off).addr(24, y);
  d.u32(32, rows).u32(36, K / 32).u32(40, static_cast<uint32_t>(t.nbytes / 4));
  d.rd(wname).rd(xq).rd(xd).wr(y);
  return d;
}

struct Stats {
  double med = 0, mean = 0, p99 = 0, mx = 0;
};
Stats stats(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  s.med = v[v.size() / 2];
  s.p99 = v[v.size() * 99 / 100];
  s.mx = v.back();
  double t = 0;
  for (double x : v) t += x;
  s.mean = t / static_cast<double>(v.size());
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int steps = 1000, layers = 40, pad = 4, stretch = 1;
    double split_us = 0;   // > 0: cut the step into chained submits of at most this many microseconds of GPU time
    unsigned threads = 8;
    bool prefault = true, one_cb = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return std::atoi(argv[++i]); };
      if (a == "--steps") steps = val();
      else if (a == "--layers") layers = val();
      else if (a == "--pad") pad = val();
      else if (a == "--stretch") stretch = val();
      else if (a == "--split-us") split_us = val();
      else if (a == "--threads") threads = static_cast<unsigned>(val());
      else if (a == "--no-prefault") prefault = false;
      else if (a == "--one-cb") one_cb = true;
      else fail("usage: rue-plumb [--steps N] [--layers L] [--pad P] [--threads T] [--no-prefault] [--one-cb] [--stretch R] [--split-us US]");
    }
    const std::string mp = env_str("RUE_MODEL"), np = env_str("RUE_NGRAM");
    if (mp.empty() || np.empty()) fail("RUE_MODEL and RUE_NGRAM must be set");
    gguf::File model = gguf::File::open(mp), ngram = gguf::File::open(np);
    verify_dims(model);
    vk::Context ctx;
    LoadOptions lo;
    lo.threads = threads;
    lo.verify = Verify::None;
    LoadReport lr;
    auto dm = DeviceModel::load(ctx, model, lo, &lr);
    std::printf("model: %.2f s, %.2f GB/s upload\n", lr.total_s, lr.upload_gbps);

    HostStep hs(model, ngram);
    std::printf("host RSS after the load: %.2f GiB (file pages mapped %.2f GiB)\n", read_mem_status().rss_kb / 1048576.0, read_mem_status().file_kb / 1048576.0);
    ResidencyReport rr = hs.prefault_ngram(prefault);
    std::printf("n-gram table: %.1f%% resident%s (pre-fault %.2f s)\n", 100 * rr.fraction_before, prefault ? ", mapped by MADV_POPULATE_READ" : "", rr.populate_s);

    SeqConfig sc;
    sc.kv_cells = 4096;
    SeqState seq(ctx, sc);
    StepBuffer sb(ctx);
    vk::HostBuffer probe(ctx, 4096, vk::HostBuffer::Use::FromDevice, "probe");
    std::memset(probe.data(), 0, 4096);
    vk::Arena act(ctx, {1 << 16, vk::Arena::Kind::Device, true, "act"});
    {   // constant activations for the stages that only declare their data flow: int8 ones, scale 0.01
      std::vector<uint8_t> q(8192, 1);
      std::vector<float> d(256, 0.01f);
      act.upload(0, q.data(), q.size());
      act.upload(8192, d.data(), d.size() * 4);
    }

    // ---- the plan ------------------------------------------------------------------------------------------------------
    StepPlan plan;
    plan.declare_external("step", sb.slot_address(0), sb.layout().slot_bytes);
    plan.declare_external("probe", probe.address(), 4096);
    plan.declare_external("act.q", act.address(0), 8192);
    plan.declare_external("act.d", act.address(8192), 1024);
    auto wext = [&](int il, const char* role) {
      const DevTensor& t = dm->get(il, role);
      std::string n = strf("L%d.%s", il, role);
      plan.declare_external(n, t.address(), t.alloc.size);
      return std::make_pair(n, t.src);
    };
    {
      PlanStage& st = plan.add_stage("start", "step_begin", "start");
      auto w = wext(0, "ffn_gate_shexp.weight");
      // activations of this stage come from the step buffer slot (row 1: q at kEmb, scales 2048 bytes behind it)
      PlanDispatch& d = matvec(plan, st, w.first, *w.second, "step", step::kRowStride + step::kEmb, "step", step::kRowStride + step::kEmb + 2048, "probe");
      (void)d;
    }
    std::string prev = "probe";
    for (int rep = 0; rep < stretch; ++rep)
    for (int il = 0; il < layers; ++il) {
      const std::string L = stretch > 1 ? strf("R%d.L%d", rep, il) : strf("L%d", il);
      auto buf = [&](const char* n, uint64_t bytes) {
        std::string b = L + "." + n;
        plan.declare(b, bytes);
        return b;
      };
      auto a_dn = wext(il, "hc_attn_down_inject.weight"), a_up = wext(il, "hc_attn_up.weight"), f_dn = wext(il, "hc_ffn_down_inject.weight"),
           f_up = wext(il, "hc_ffn_up.weight"), s_g = wext(il, "ffn_gate_shexp.weight"), s_u = wext(il, "ffn_up_shexp.weight"), s_d = wext(il, "ffn_down_shexp.weight");
      std::string z1 = buf("hca.z", 260 * 4), g1 = buf("hca.g", 8192 * 4), sg = buf("sh.gate", 512 * 4), su = buf("sh.up", 512 * 4), so = buf("sh.out", 2048 * 4),
                  z2 = buf("hcf.z", 260 * 4), g2 = buf("hcf.g", 8192 * 4);
      PlanStage& s1 = plan.add_stage(L + ".hc_attn_down", "hc_down", L);
      matvec(plan, s1, a_dn.first, *a_dn.second, "act.q", 0, "act.d", 0, z1).rd(prev);
      PlanStage& s2 = plan.add_stage(L + ".hc_attn_up", "hc_up", L);
      matvec(plan, s2, a_up.first, *a_up.second, "act.q", 0, "act.d", 0, g1).rd(z1);
      PlanStage& s3 = plan.add_stage(L + ".shared_gu", "shared_gu", L);
      matvec(plan, s3, s_g.first, *s_g.second, "act.q", 0, "act.d", 0, sg).rd(g1);
      matvec(plan, s3, s_u.first, *s_u.second, "act.q", 0, "act.d", 0, su).rd(g1);
      PlanStage& s4 = plan.add_stage(L + ".shared_down", "shared_down", L);
      matvec(plan, s4, s_d.first, *s_d.second, "act.q", 0, "act.d", 0, so).rd(sg).rd(su);
      PlanStage& s5 = plan.add_stage(L + ".hc_ffn_down", "hc_down", L);
      matvec(plan, s5, f_dn.first, *f_dn.second, "act.q", 0, "act.d", 0, z2).rd(so);
      PlanStage& s6 = plan.add_stage(L + ".hc_ffn_up", "hc_up", L);
      matvec(plan, s6, f_up.first, *f_up.second, "act.q", 0, "act.d", 0, g2).rd(z2);
      std::string last = g2;
      for (int j = 0; j < pad; ++j) {   // tiny dependent stages (0.5 us each on the card): router, top-8, scale, write
        std::string b = buf(strf("small%d", j).c_str(), 256);
        PlanStage& sp = plan.add_stage(L + strf(".small%d", j), "small", L);
        PlanDispatch& d = plan.add(sp, "chain_inc", inc_pipe(), 1);
        d.size(16);
        d.addr(0, last).addr(8, b).rd(last).wr(b);
        last = b;
      }
      prev = last;
    }
    {
      PlanStage& st = plan.add_stage("head", "head", "head");
      PlanDispatch& d = plan.add(st, "chain_inc", inc_pipe(), 1);
      d.size(16);
      d.addr(0, "probe", 4000).addr(8, "probe", 4000).rd(prev).rd("probe").wr("probe");   // probe word 1000 = step counter
    }
    auto bad = plan.validate();
    if (!bad.empty()) fail("plan invalid: %s", bad[0].c_str());
    std::printf("plan: %zu stages, %zu dispatches, validator clean\n", plan.stages().size(), plan.dispatch_count());

    vk::PipelineCache pipes(ctx);
    pipes.add_shaders(kernels::kernel_shaders());
    Workspace ws(ctx, plan, false);
    Workspace wsp(ctx, plan, true);
    std::printf("workspace: %.2f MiB aliased vs %.2f MiB without aliasing (parity mode %.2f MiB)\n", ws.bytes() / 1048576.0, ws.sum_of_buffers() / 1048576.0, wsp.bytes() / 1048576.0);

    // one executor per slot of the step buffer ring (the slot address is baked into the payloads)
    auto build = [&](vk::ProfileMode pm) {
      std::vector<std::unique_ptr<PlanExecutor>> v;
      ExecOptions eo;
      eo.profile = pm;
      eo.single_cb = one_cb;
      for (uint32_t s = 0; s < sb.layout().slots; ++s) {
        std::map<std::string, uint64_t> ext;
        ext["step"] = sb.slot_address(s);
        v.push_back(std::make_unique<PlanExecutor>(ctx, pipes, plan, ws, eo, ext));
      }
      return v;
    };
    double t0 = now_s();
    auto ex = build(vk::ProfileMode::Off);
    std::printf("%s: recorded %zu command buffers x %u slots in %.1f ms; %u barriers per step; %zu pipelines in %.1f ms\n", one_cb ? "one command buffer" : "one command buffer per layer", ex[0]->command_buffers(), sb.layout().slots,
                (now_s() - t0) * 1e3, ex[0]->barrier_count(), pipes.pipeline_count(), pipes.total_create_ms());

    // ---- CPU reference for the start stage ---------------------------------------------------------------------------------
    const gguf::Tensor& w0 = *dm->get(0, "ffn_gate_shexp.weight").src;
    std::vector<std::vector<float>> wrows(3, std::vector<float>(2048));
    const uint32_t check_rows[3] = {0, 1, 511};
    for (int i = 0; i < 3; ++i) quant::dequantize_rows(w0, check_rows[i], 1, wrows[static_cast<size_t>(i)].data());
    auto make_act = [&](uint32_t token, int8_t* q, float* d) {
      for (uint32_t i = 0; i < 2048; ++i) q[i] = static_cast<int8_t>(static_cast<int>((token * 31u + i * 7u) % 255u) - 127);
      for (uint32_t b = 0; b < 64; ++b) d[b] = 0.02f + 0.001f * static_cast<float>((token + b) % 13u);
    };

    // ---- the host loop -------------------------------------------------------------------------------------------------------
    kernels::Rng rng(99);
    std::vector<uint32_t> tokens(static_cast<size_t>(steps) + 8);
    for (auto& t : tokens) t = rng.below(40) == 0 ? hs.hasher().eos() : rng.below(248320);
    StepSubmitter sub(ctx, 1);
    std::vector<uint32_t> groups;   // empty = one submit
    auto host_step = [&](std::vector<std::unique_ptr<PlanExecutor>>& exs, int n, bool timed, std::vector<double>* wr, std::vector<double>* sm, std::vector<double>* wt,
                         std::vector<double>* rb, std::vector<double>* gpu, int* checked, int* wrong) {
      for (int step = 0; step < n; ++step) {
        const uint32_t slot = static_cast<uint32_t>(step) % sb.layout().slots;
        const size_t i = static_cast<size_t>(step);
        const uint32_t pos = static_cast<uint32_t>(step % 4000);
        int8_t q[2048];
        float d[64];
        make_act(tokens[i], q, d);   // test data for the start stage (not part of the engine's host work: outside the timed part)
        double a = now_s();
        // 1. step buffer: control words, embedding row, 16 n-gram rows (real work), activations for the start stage
        hs.write_row(sb, slot, 0, tokens.data(), i, seq.derive(pos), pos + 1);
        std::memcpy(sb.row(slot, 1) + step::kEmb, q, 2048);
        std::memcpy(sb.row(slot, 1) + step::kEmb + 2048, d, 256);
        sb.set_rows(slot, 1);
        double b = now_s();
        // 2. submit: ONE vkQueueSubmit2 with the 42 command buffers
        if (groups.empty()) sub.submit(exs[slot]->recorders(), 0);
        else sub.submit_chained(exs[slot]->recorders(), groups, 0);
        double c = now_s();
        // 3. wait: poll the fence
        sub.wait_poll(0);
        double e = now_s();
        // 4. read-back: probe values and the step counter
        volatile const float* pf = reinterpret_cast<volatile const float*>(probe.data());
        float y0 = pf[0], y1 = pf[1], y511 = pf[511];
        volatile const uint32_t* pu = reinterpret_cast<volatile const uint32_t*>(probe.data());
        uint32_t counter = pu[1000];
        double f = now_s();
        if (timed) {
          wr->push_back((b - a) * 1e6);
          sm->push_back((c - b) * 1e6);
          wt->push_back((e - c) * 1e6);
          rb->push_back((f - e) * 1e6);
          if (gpu) gpu->push_back(exs[slot]->gpu_us());
        }
        if (counter != static_cast<uint32_t>(step + 1) && timed) { if (wrong) ++*wrong; }
        if (checked && step % 50 == 0) {
          ++*checked;
          const float got[3] = {y0, y1, y511};
          for (int k = 0; k < 3; ++k) {
            double ref = 0, absum = 0;
            for (uint32_t j = 0; j < 2048; ++j) {
              double term = static_cast<double>(wrows[static_cast<size_t>(k)][j]) * static_cast<double>(q[j]) * static_cast<double>(d[j / 32]);
              ref += term;
              absum += std::fabs(term);
            }
            if (std::fabs(got[k] - ref) > 2e-5 * absum + 1e-12) {
              if (wrong) ++*wrong;
              std::fprintf(stderr, "step %d row %u: probe %.9g, reference %.9g (tolerance %.3g)\n", step, check_rows[k], got[k], ref, 2e-5 * absum);
            }
          }
        }
      }
    };
    if (split_us > 0) {   // measure the command buffers once (timestamps), then cut the step into submits of <= split_us
      auto exm = build(vk::ProfileMode::Frame);
      std::memset(probe.data() + 4000, 0, 4);
      host_step(exm, 40, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
      groups = StepSubmitter::split_groups(exm[(40 - 1) % sb.layout().slots]->recorder_us(), static_cast<double>(split_us));
      std::printf("chained submits: %zu submits of at most %.0f us GPU time each (command buffers per submit:", groups.size(), split_us);
      for (uint32_t g : groups) std::printf(" %u", g);
      std::printf(")\n");
    }
    // warm-up (clocks up, pages mapped)
    host_step(ex, 200, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    // counter restarts: the probe counter counts every executed step
    std::memset(probe.data() + 4000, 0, 4);
    std::vector<double> wr, sm, wt, rb, tot;
    int checked = 0, wrong = 0;
    host_step(ex, steps, true, &wr, &sm, &wt, &rb, nullptr, &checked, &wrong);
    // per-step totals are the sum of the parts
    for (size_t i = 0; i < wr.size(); ++i) tot.push_back(wr[i] + sm[i] + wt[i] + rb[i]);
    // GPU timestamps: a second pass with 2 timestamps per command buffer
    auto exf = build(vk::ProfileMode::Frame);
    std::memset(probe.data() + 4000, 0, 4);
    std::vector<double> wr2, sm2, wt2, rb2, gpu2;
    int wrong2 = 0;
    host_step(exf, 300, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    std::memset(probe.data() + 4000, 0, 4);
    host_step(exf, steps, true, &wr2, &sm2, &wt2, &rb2, &gpu2, nullptr, &wrong2);
    std::vector<double> tot2, ovh;
    for (size_t i = 0; i < wr2.size(); ++i) {
      tot2.push_back(wr2[i] + sm2[i] + wt2[i] + rb2[i]);
      ovh.push_back(tot2.back() - gpu2[i]);
    }
    auto line = [](const char* n, const Stats& s) { std::printf("  %-34s median %8.2f   mean %8.2f   p99 %8.2f   max %9.2f us\n", n, s.med, s.mean, s.p99, s.mx); };
    std::printf("\nsimple host loop, %d steps (profile off): checked %d steps against the CPU reference, %d problems\n", steps, checked, wrong);
    line("step buffer write (hash+gather+emb)", stats(wr));
    line("submit (vkQueueSubmit2 call(s))", stats(sm));
    line("wait (poll the fence)", stats(wt));
    line("read-back (probe + counter)", stats(rb));
    line("TOTAL per step", stats(tot));
    std::printf("with GPU timestamps (2 per command buffer), %d steps, %d problems:\n", steps, wrong2);
    line("GPU window (sum of cb frame times)", stats(gpu2));
    line("TOTAL per step", stats(tot2));
    line("host overhead = total - GPU window", stats(ovh));
    Stats sw = stats(wr2), ss = stats(sm2);
    std::printf("  host-side work before the GPU starts (write + submit): median %.2f us\n", sw.med + ss.med);

    // ---- per stage-group profile (one run with a timestamp per stage) -----------------------------------------------------------
    auto exs = build(vk::ProfileMode::Stages);
    std::memset(probe.data() + 4000, 0, 4);
    std::vector<double> d1;
    host_step(exs, 20, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    std::memset(probe.data() + 4000, 0, 4);
    host_step(exs, 8, false, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);   // last executed slot = (8-1)%4 = 3
    std::printf("\nprofile table of one step (slot 3, a timestamp before every stage; timestamps drain the pipeline so the sum exceeds the plain GPU window):\n%s",
                exs[3]->profile_table().c_str());
    std::printf("\ndevice memory: weights %.2f GiB (%zu arenas), sequence state %.1f MiB, workspace %.2f MiB, step buffer %s\n", lr.arena_bytes / 1073741824.0, lr.arenas,
                seq.device_bytes() / 1048576.0, ws.bytes() / 1048576.0, sb.in_vram() ? "in BAR VRAM" : "in host memory");
    return (wrong || wrong2) ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-plumb: %s\n", e.what());
    return 1;
  }
}
