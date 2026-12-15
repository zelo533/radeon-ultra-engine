// head_e2e: the two-stage head against the full head on recorded x_final vectors, on the GPU, through the real kernels.
//
//   head_e2e --x NAME=FILE.f32 ... --kappa kappa_g_hi3.f32 [--mult 1.5] [--pb 3] [--nc 32] [--npos 12000] [--sample 0|1] [--kmerge 20]
//
// For every batch of 8 positions (one column per position):
//   full head   head_exact(mode 0, 8 columns, kout 20) -> head_final                    = reference result
//   two-stage   head_pre -> head_rescore -> head_guard -> head_plan -> head_exact(mode 1, fallback pairs) -> head_final
// and compares, per position, the result slot of head_final (token, logit, exact top-20 ids and logit bits). In greedy mode the token
// is compared; in sampling mode (--sample 1: temperature 0.8, top-k 20, top-p 0.95, random words) the top-20 list and the token are compared.
// The fallback dispatch has no indirect form in the current harness Recorder: the grid is the maximum (ncols * nwg) and the workgroups beyond
// cnt[0] return at once (head_exact checks cnt); the cost of that choice is reported by the timing mode of the kernels bench.
// Prints one summary: positions, disagreements, unsafe workgroups per position (mean, distribution), columns with any fallback.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kernels/defs/head_common.hpp"
#include "kernels/kernel.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"
#include "vk/recorder.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
struct PreP { uint64_t pre, b3, xq, xd, xs, cand_id, cand_sc, low, kappa, uflag, pairs, cnt, ctrl, result, samp; uint32_t rows, nwg, samp_stride, pad0; };
struct ResP { uint64_t pre, low, xq, xd, xs, cand_id, lst_id, lst_val; uint32_t rows, nwg; };
struct GuardP { uint64_t lst_id, lst_val, cand_sc, xq, xd, kappa, uflag, ucount, lstar; uint32_t nwg, k_guard; };
struct PlanP { uint64_t uflag, pairs, pair_of, cnt, args; uint32_t nwg, ncols; };
struct ExactP { uint64_t pre, low, xq, xd, xs, logits, lst_id, lst_val, pairs, cnt, samp, lse; uint32_t rows, nwg, samp_stride, pad0; };
struct FinalP { uint64_t lst_id, lst_val, full_id, full_val, pair_of, ucount, counts, params, result, samp, lse; uint32_t nwg, kmerge, samp_stride, pad0; };

struct Set { std::string name; std::string path; long n; };
}  // namespace

int main(int argc, char** argv) {
  std::vector<Set> sets;
  std::string kappa_path;
  double mult = 1.5;
  uint32_t pb = 3, nc = 32, npos = 12000, kmerge = 20;
  bool sample = false, profile = false;
  uint32_t C = 8;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
    if (a == "--x") { std::string v = need(); auto e = v.find('='); sets.push_back({v.substr(0, e), v.substr(e + 1), 0}); }
    else if (a == "--kappa") kappa_path = need();
    else if (a == "--mult") mult = std::atof(need().c_str());
    else if (a == "--pb") pb = std::atoi(need().c_str());
    else if (a == "--nc") nc = std::atoi(need().c_str());
    else if (a == "--npos") npos = std::atoi(need().c_str());
    else if (a == "--sample") sample = std::atoi(need().c_str()) != 0;
    else if (a == "--kmerge") kmerge = std::atoi(need().c_str());
    else if (a == "--cols") C = std::atoi(need().c_str());
    else if (a == "--profile") profile = std::atoi(need().c_str()) != 0;
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (!have_model() || sets.empty() || kappa_path.empty()) { std::fprintf(stderr, "need RUE_MODEL, --x and --kappa\n"); return 77; }
  constexpr uint32_t CMAX = 8, NWG = 243, ROWS = kVocab;
  if (C < 1 || C > CMAX) { std::fprintf(stderr, "--cols 1..8\n"); return 2; }
  // ---- positions: stride sample over all sets
  long total = 0;
  for (auto& s : sets) {
    FILE* f = std::fopen(s.path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", s.path.c_str()); return 2; }
    std::fseek(f, 0, SEEK_END);
    s.n = std::ftell(f) / (kK * 4);
    std::fclose(f);
    total += s.n;
  }
  std::vector<std::pair<int, long>> pos;   // (set, index)
  {
    double step = double(total) / std::min<long>(npos, total);
    std::vector<std::pair<int, long>> all;
    for (size_t si = 0; si < sets.size(); ++si) for (long i = 0; i < sets[si].n; ++i) all.push_back({int(si), i});
    for (double t = 0; t < total && pos.size() < npos; t += step) pos.push_back(all[size_t(t)]);
  }
  std::vector<float> kap(NWG);
  {
    FILE* f = std::fopen(kappa_path.c_str(), "rb");
    if (!f || std::fread(kap.data(), 4, NWG, f) != NWG) { std::fprintf(stderr, "bad kappa file\n"); return 2; }
    std::fclose(f);
    for (auto& k : kap) k = float(k * mult);
  }
  // ---- weights
  const gguf::Tensor& t = model_file().get("output.weight");
  std::fprintf(stderr, "splitting output.weight ...\n");
  Split w = split_q6k(t.data, ROWS);
  vk::Context ctx;
  vk::ArenaSet::Options so;
  so.chunk = 1u << 30;
  so.name = "e2e";
  vk::ArenaSet set(ctx, so);
  auto up = [&](const void* p, size_t bytes) { vk::Allocation a = set.alloc(bytes + 256); a.upload(p, bytes); return a; };
  auto zeros = [&](size_t bytes) { std::vector<uint8_t> z(bytes, 0); return up(z.data(), bytes); };
  vk::Allocation a_pre = up(w.pre.data(), w.pre.size()), a_low = up(w.low.data(), w.low.size()), a_b3 = up(w.b3.data(), w.b3.size());
  w = Split{};
  vk::Allocation a_xq = zeros(CMAX * kK), a_xd = zeros(CMAX * 256), a_xs = zeros(CMAX * 512);
  vk::Allocation a_cid = zeros(size_t(CMAX) * NWG * nc * 4), a_csc = zeros(size_t(CMAX) * NWG * nc * 4);
  vk::Allocation a_lid = zeros(size_t(CMAX) * NWG * 80), a_lval = zeros(size_t(CMAX) * NWG * 80);
  vk::Allocation a_kap = up(kap.data(), NWG * 4), a_uflag = zeros(size_t(CMAX) * NWG * 4), a_ucnt = zeros(CMAX * 4), a_lstar = zeros(CMAX * 4);
  vk::Allocation a_pairs = zeros(size_t(CMAX) * NWG * 4), a_pof = zeros(size_t(CMAX) * NWG * 4), a_cnt = zeros(16), a_args = zeros(16);
  vk::Allocation a_fid = zeros(size_t(CMAX) * NWG * 80), a_fval = zeros(size_t(CMAX) * NWG * 80);   // fallback lists (pair mode)
  vk::Allocation a_params = zeros(CMAX * 64), a_counts = zeros(size_t(kVocab) * 2), a_res2 = zeros(CMAX * 192), a_res1 = zeros(CMAX * 192);
  vk::Allocation a_fullid = zeros(size_t(CMAX) * NWG * 80), a_fullval = zeros(size_t(CMAX) * NWG * 80), a_dummy = zeros(1024);

  vk::PipelineCache pc(ctx);
  pc.add_shaders(kernel_shaders());
  auto P = [&](const char* name, std::initializer_list<std::pair<uint32_t, uint32_t>> sp) {
    vk::SpecConsts s;
    for (auto& kv : sp) s.set(kv.first, kv.second);
    return &pc.get(name, s, 32);
  };
  const vk::Pipeline* p_pre = P("head_pre", {{1, C}, {2, nc}, {3, pb}, {5, 4}});
  const vk::Pipeline* p_res = P("head_rescore", {{1, 1}, {2, nc}, {3, 20}});
  const vk::Pipeline* p_guard = P("head_guard", {{1, nc}});
  const vk::Pipeline* p_plan = P("head_plan", {});
  const vk::Pipeline* p_fb = P("head_exact", {{1, 1}, {2, 20}, {3, 1}, {4, 0}, {5, 4}});
  const vk::Pipeline* p_full = P("head_exact", {{1, C}, {2, 20}, {3, 0}, {4, 0}, {5, 4}});
  const vk::Pipeline* p_final = P("head_final", {});

  Rng rng(2024);
  struct Cnt { long pos = 0, tok_dis = 0, list_dis = 0, any_fb = 0, unsafe_sum = 0, unsafe_max = 0; std::vector<int> hist; };
  std::vector<Cnt> per(sets.size());
  for (auto& c : per) c.hist.assign(NWG + 1, 0);
  Cnt all;
  all.hist.assign(NWG + 1, 0);
  std::vector<FILE*> files;
  for (auto& s : sets) files.push_back(std::fopen(s.path.c_str(), "rb"));
  vk::Recorder::Options ro;
  if (profile) ro.profile = vk::ProfileMode::Dispatches;
  vk::Recorder rec1(ctx, ro), rec2(ctx, ro);
  struct Acc { double us = 0; long n = 0; };
  std::map<std::string, Acc> prof;
  vk::Submitter sub(ctx);

  for (size_t b0 = 0; b0 < pos.size(); b0 += C) {
    const uint32_t nb = uint32_t(std::min<size_t>(C, pos.size() - b0));
    std::vector<uint8_t> xq(CMAX * kK), xd(CMAX * 256), xs(CMAX * 512);
    std::vector<uint32_t> params(CMAX * 16, 0);
    for (uint32_t c = 0; c < CMAX; ++c) {
      auto [si, idx] = pos[b0 + std::min(c, nb - 1)];
      std::vector<float> x(kK);
      std::fseek(files[si], idx * kK * 4L, SEEK_SET);
      if (std::fread(x.data(), 4, kK, files[si]) != kK) return 3;
      Act32 a = act32_quantize(x.data(), kK);
      std::memcpy(&xq[c * kK], a.q.data(), kK);
      std::memcpy(&xd[c * 256], a.d.data(), 256);
      std::memcpy(&xs[c * 512], a.s.data(), 512);
      SampleParams sp;
      if (sample) { sp.flags = 1; sp.top_k = 20; sp.inv_temp = 1.0f / 0.8f; sp.top_p = 0.95f; sp.rnd = rng.u32(); }
      sp.pack(&params[c * 16]);
    }
    a_xq.upload(xq.data(), xq.size()); a_xd.upload(xd.data(), xd.size()); a_xs.upload(xs.data(), xs.size());
    a_params.upload(params.data(), params.size() * 4);
    const uint32_t dummy_counts = 0;
    (void)dummy_counts;
    // full head
    rec1.begin();
    rec1.dispatch(*p_full, ExactP{a_pre.address, a_low.address, a_xq.address, a_xd.address, a_xs.address, a_dummy.address, a_fullid.address, a_fullval.address, a_dummy.address, a_dummy.address, 0, 0, ROWS, NWG, 0, 0}, NWG, 1, 1, "full_head");
    rec1.barrier();
    rec1.dispatch(*p_final, FinalP{a_fullid.address, a_fullval.address, 0, 0, 0, 0, 0, a_params.address, a_res1.address, 0, 0, NWG, kmerge, 0, 0}, C, 1, 1, "final_full");
    rec1.end();
    // two-stage
    rec2.begin();
    rec2.dispatch(*p_pre, PreP{a_pre.address, a_b3.address, a_xq.address, a_xd.address, a_xs.address, a_cid.address, a_csc.address, 0, 0, 0, 0, 0, 0, 0, 0, ROWS, NWG, 0, 0}, NWG, 1, 1, "pre");
    rec2.barrier();
    rec2.dispatch(*p_res, ResP{a_pre.address, a_low.address, a_xq.address, a_xd.address, a_xs.address, a_cid.address, a_lid.address, a_lval.address, ROWS, NWG}, NWG, C, 1, "rescore");
    rec2.barrier();
    rec2.dispatch(*p_guard, GuardP{a_lid.address, a_lval.address, a_csc.address, a_xq.address, a_xd.address, a_kap.address, a_uflag.address, a_ucnt.address, a_lstar.address, NWG, kmerge}, C, 1, 1, "guard");
    rec2.barrier();
    rec2.dispatch(*p_plan, PlanP{a_uflag.address, a_pairs.address, a_pof.address, a_cnt.address, a_args.address, NWG, C}, 1, 1, 1, "plan");
    rec2.barrier();
    rec2.dispatch(*p_fb, ExactP{a_pre.address, a_low.address, a_xq.address, a_xd.address, a_xs.address, a_dummy.address, a_fid.address, a_fval.address, a_pairs.address, a_cnt.address, 0, 0, ROWS, NWG, 0, 0}, C * NWG, 1, 1, "fallback");
    rec2.barrier();
    rec2.dispatch(*p_final, FinalP{a_lid.address, a_lval.address, a_fid.address, a_fval.address, a_pof.address, a_ucnt.address, 0, a_params.address, a_res2.address, 0, 0, NWG, kmerge, 0, 0}, C, 1, 1, "final_2stage");
    rec2.end();
    sub.submit(rec1);
    sub.wait(vk::Submitter::Wait::Block, 120.0);
    sub.submit(rec2);
    sub.wait(vk::Submitter::Wait::Block, 120.0);
    if (profile) {
      for (vk::Recorder* r : {&rec1, &rec2})
        for (auto& e : r->profile()) { Acc& a = prof[e.name]; a.us += e.total_us; a.n += e.calls; }
    }
    std::vector<uint32_t> r1(C * 48), r2(C * 48);
    a_res1.download(r1.data(), r1.size() * 4);
    a_res2.download(r2.data(), r2.size() * 4);
    for (uint32_t c = 0; c < nb; ++c) {
      const uint32_t* x1 = &r1[c * 48];
      const uint32_t* x2 = &r2[c * 48];
      bool list_same = true;
      for (int j = 0; j < 20; ++j) list_same &= x1[8 + j] == x2[8 + j] && x1[28 + j] == x2[28 + j];
      bool tok_same = x1[0] == x2[0];
      Cnt& pc_ = per[pos[b0 + c].first];
      for (Cnt* k : {&pc_, &all}) {
        k->pos++;
        k->tok_dis += !tok_same;
        k->list_dis += !list_same;
        uint32_t nun = x2[3];
        k->any_fb += nun > 0;
        k->unsafe_sum += nun;
        k->unsafe_max = std::max<long>(k->unsafe_max, nun);
        k->hist[std::min<uint32_t>(nun, NWG)]++;
      }
      if (!list_same || !tok_same) {
        if (all.list_dis + all.tok_dis <= 5)
          std::fprintf(stderr, "DISAGREE set %s idx %ld: token %u vs %u, unsafe wgs %u, full top1 %u (%.6f) two-stage top1 %u (%.6f)\n", sets[pos[b0 + c].first].name.c_str(), pos[b0 + c].second, x1[0], x2[0], x2[3],
                       x1[8], *reinterpret_cast<const float*>(&x1[28]), x2[8], *reinterpret_cast<const float*>(&x2[28]));
      }
    }
    if ((b0 / C) % 200 == 0) std::fprintf(stderr, "... %zu / %zu positions, disagreements %ld\n", b0, pos.size(), all.tok_dis + all.list_dis);
  }
  auto pct = [](const std::vector<int>& h, long n, double q) { long acc = 0; for (size_t i = 0; i < h.size(); ++i) { acc += h[i]; if (acc >= q * n) return int(i); } return int(h.size() - 1); };
  std::printf("# head_e2e: pb=%u nc=%u kmerge=%u sample=%d kappa mult %.2f (table %s), batches of %u columns\n", pb, nc, kmerge, sample ? 1 : 0, mult, kappa_path.c_str(), C);
  std::printf("%-8s %8s %12s %12s %10s %10s %6s %6s %6s %6s\n", "set", "pos", "tok disagree", "list disagr", "fb cols %", "unsafe avg", "p50", "p90", "p99", "max");
  for (size_t i = 0; i <= sets.size(); ++i) {
    const Cnt& k = i < sets.size() ? per[i] : all;
    std::printf("%-8s %8ld %12ld %12ld %9.2f%% %10.2f %6d %6d %6d %6ld\n", i < sets.size() ? sets[i].name.c_str() : "ALL", k.pos, k.tok_dis, k.list_dis, 100.0 * k.any_fb / std::max(1L, k.pos),
                double(k.unsafe_sum) / std::max(1L, k.pos), pct(k.hist, k.pos, .5), pct(k.hist, k.pos, .9), pct(k.hist, k.pos, .99), k.unsafe_max);
  }
  if (profile) {
    std::printf("# per-dispatch GPU time on real data, %u column(s) per call (profile mode: each dispatch timed separately, barrier included), mean over %ld calls:\n", C, prof.empty() ? 0L : prof.begin()->second.n);
    for (auto& kv : prof) std::printf("  %-14s %8.2f us\n", kv.first.c_str(), kv.second.us / std::max(1L, kv.second.n));
  }
  return (all.tok_dis + all.list_dis) ? 1 : 0;
}
