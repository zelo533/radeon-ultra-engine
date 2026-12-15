// head_fused_e2e: the fused two-stage head (head_pre FUSE=1 + head_fb) with and without sampling noise, on recorded x_final vectors, on the GPU,
// through the real kernels. For every position:
//   twin   head_exact (full head, COLS columns, exact logits written) -> the CPU twin token: argmax_i fma(z_i, 1/T, g(seed, pos, i))  (head_gumbel.hpp)
//          (T = 0: plain argmax of the logits, ties to the lowest id)
//   fused  head_pre FUSE=1 (COLS columns of one pass) -> head_fb, the token in the result slot, the unsafe workgroups in result word 3
//   solo   the same chain with COLS = 1, one column at a time: the row-exact check (a column's bits do not depend on how many columns share the pass)
// and compares the tokens: fused vs twin (must be equal), fused vs solo (must be equal). Reports per temperature: positions, disagreements, share of
// positions that needed the fallback, mean / p50 / p99 / max unsafe workgroups, and the mean GPU time of the front and fb dispatches (profile mode:
// each dispatch timed separately, the barrier after it included).
//   head_fused_e2e --x NAME=FILE.f32 ... --kappa kappa_g_hi2.f32 [--mult 1.5] [--npos 3000] [--temps 0,0.6,1,1.5] [--cols 1] [--nc 32] [--ncw 16]
//                  [--dump-logits FILE --ndump 10] [--profile 1]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "kernels/defs/head_common.hpp"
#include "kernels/head_gumbel.hpp"
#include "kernels/kernel.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"
#include "vk/recorder.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
struct FrontP { uint64_t pre, b3, xq, xd, xs, wgtop, tau, low, kappa, uflag, pairs, cnt, ctrl, result, samp; uint32_t rows, nwg, samp_stride, pad0; };
struct FbP { uint64_t pre, low, xq, xd, xs, wgtop, pairs, cnt, subtop, done, result, samp; uint32_t rows, nwg, samp_stride, pad0; };
struct ExactP { uint64_t pre, low, xq, xd, xs, logits, lst_id, lst_val, pairs, cnt, samp, lse; uint32_t rows, nwg, samp_stride, pad0; };
struct Set { std::string name, path; long n; };
constexpr uint32_t kStride = 64;
}  // namespace

int main(int argc, char** argv) {
  std::vector<Set> sets;
  std::string kappa_path, dump_path;
  double mult = 1.5;
  uint32_t npos = 3000, C = 1, nc = 32, ncw = 16, ndump = 0;
  bool profile = true;
  std::vector<double> temps = {0.0, 0.6, 1.0, 1.5};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
    if (a == "--x") { std::string v = need(); auto e = v.find('='); sets.push_back({v.substr(0, e), v.substr(e + 1), 0}); }
    else if (a == "--kappa") kappa_path = need();
    else if (a == "--mult") mult = std::atof(need().c_str());
    else if (a == "--npos") npos = std::atoi(need().c_str());
    else if (a == "--cols") C = std::atoi(need().c_str());
    else if (a == "--nc") nc = std::atoi(need().c_str());
    else if (a == "--ncw") ncw = std::atoi(need().c_str());
    else if (a == "--profile") profile = std::atoi(need().c_str()) != 0;
    else if (a == "--dump-logits") dump_path = need();
    else if (a == "--ndump") ndump = std::atoi(need().c_str());
    else if (a == "--temps") { temps.clear(); std::stringstream ss(need()); std::string t; while (std::getline(ss, t, ',')) temps.push_back(std::atof(t.c_str())); }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (!have_model() || sets.empty() || kappa_path.empty()) { std::fprintf(stderr, "need RUE_MODEL, --x and --kappa\n"); return 77; }
  constexpr uint32_t CMAX = 8, NWG = 243, ROWS = kVocab, SUBS = 8;
  if (C < 1 || C > CMAX) { std::fprintf(stderr, "--cols 1..8\n"); return 2; }
  long total = 0;
  for (auto& s : sets) {
    FILE* f = std::fopen(s.path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", s.path.c_str()); return 2; }
    std::fseek(f, 0, SEEK_END);
    s.n = std::ftell(f) / (kK * 4);
    std::fclose(f);
    total += s.n;
  }
  std::vector<std::pair<int, long>> pos;
  {
    std::vector<std::pair<int, long>> all;
    for (size_t si = 0; si < sets.size(); ++si) for (long i = 0; i < sets[si].n; ++i) all.push_back({int(si), i});
    double step = double(total) / std::min<long>(npos, total);
    for (double t = 0; t < total && pos.size() < npos; t += step) pos.push_back(all[size_t(t)]);
  }
  std::vector<float> kap(NWG);
  {
    FILE* f = std::fopen(kappa_path.c_str(), "rb");
    if (!f || std::fread(kap.data(), 4, NWG, f) != NWG) { std::fprintf(stderr, "bad kappa file\n"); return 2; }
    std::fclose(f);
    for (auto& k : kap) k = float(k * mult);
  }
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
  vk::Allocation a_pre = up(w.pre.data(), w.pre.size()), a_low = up(w.low.data(), w.low.size());
  w = Split{};
  vk::Allocation a_b3 = zeros(64);
  vk::Allocation a_xq = zeros(CMAX * kK), a_xd = zeros(CMAX * 256), a_xs = zeros(CMAX * 512);
  vk::Allocation a_wgtop = zeros(size_t(CMAX) * NWG * 8), a_tau = zeros(size_t(CMAX) * NWG * 4), a_kap = up(kap.data(), NWG * 4), a_uflag = zeros(size_t(CMAX) * NWG * 4);
  vk::Allocation a_pairs = zeros(size_t(CMAX) * NWG * 4), a_cnt = zeros(64), a_ctrl = zeros(64), a_res = zeros(CMAX * 192), a_samp = zeros(CMAX * kStride);
  vk::Allocation a_sub = zeros(size_t(CMAX) * NWG * SUBS * 8), a_logits = zeros(size_t(CMAX) * ROWS * 4), a_dummy = zeros(4096);
  vk::Allocation a_lid = zeros(size_t(CMAX) * NWG * 80), a_lval = zeros(size_t(CMAX) * NWG * 80);

  vk::PipelineCache pc(ctx);
  pc.add_shaders(kernel_shaders());
  auto P = [&](const char* name, std::initializer_list<std::pair<uint32_t, uint32_t>> sp) {
    vk::SpecConsts s;
    for (auto& kv : sp) s.set(kv.first, kv.second);
    return &pc.get(name, s, 32);
  };
  const vk::Pipeline* p_front[CMAX + 1] = {};
  p_front[C] = P("head_pre", {{1, C}, {2, nc}, {3, 2}, {5, 4}, {6, 1}, {7, ncw}});
  p_front[1] = P("head_pre", {{1, 1}, {2, nc}, {3, 2}, {5, 4}, {6, 1}, {7, ncw}});
  const vk::Pipeline* p_fb = P("head_fb", {{1, 1}, {5, 4}, {9, SUBS}});
  const vk::Pipeline* p_full = P("head_exact", {{1, C}, {2, 1}, {3, 0}, {4, 1}, {5, 4}});

  vk::Recorder::Options ro;
  if (profile) ro.profile = vk::ProfileMode::Dispatches;
  vk::Recorder rec(ctx, ro);
  vk::Submitter sub(ctx);
  std::map<std::string, std::pair<double, long>> prof;
  auto run = [&](vk::Recorder& r, bool take) {
    sub.submit(r);
    sub.wait(vk::Submitter::Wait::Block, 120.0);
    if (take && profile)
      for (auto& e : r.profile()) { auto& a = prof[e.name]; a.first += e.total_us; a.second += e.calls; }
  };
  auto record_front = [&](uint32_t cols, const vk::Pipeline* pf, uint64_t samp_addr, uint64_t xq, uint64_t xd, uint64_t xs, uint64_t res) {
    rec.begin();
    rec.dispatch(*pf, FrontP{a_pre.address, a_b3.address, xq, xd, xs, a_wgtop.address, a_tau.address, a_low.address, a_kap.address, a_uflag.address, a_pairs.address, a_cnt.address, a_ctrl.address, res,
                             samp_addr, ROWS, NWG, kStride, 0}, NWG, 1, 1, "front");
    rec.barrier();
    rec.dispatch(*p_fb, FbP{a_pre.address, a_low.address, xq, xd, xs, a_wgtop.address, a_pairs.address, a_cnt.address, a_sub.address, a_ctrl.address + 32, res, samp_addr, ROWS, NWG, kStride, 0},
                 NWG * SUBS, cols, 1, "fb");
    rec.end();
  };

  std::vector<FILE*> files;
  for (auto& s : sets) files.push_back(std::fopen(s.path.c_str(), "rb"));
  auto load_batch = [&](size_t b0, uint32_t nb, std::vector<float>* xs_out) {
    std::vector<uint8_t> xq(CMAX * kK), xd(CMAX * 256), xs(CMAX * 512);
    for (uint32_t c = 0; c < CMAX; ++c) {
      auto [si, idx] = pos[b0 + std::min(c, nb - 1)];
      std::vector<float> x(kK);
      std::fseek(files[si], idx * kK * 4L, SEEK_SET);
      if (std::fread(x.data(), 4, kK, files[si]) != kK) std::exit(3);
      Act32 a = act32_quantize(x.data(), kK);
      std::memcpy(&xq[c * kK], a.q.data(), kK);
      std::memcpy(&xd[c * 256], a.d.data(), 256);
      std::memcpy(&xs[c * 512], a.s.data(), 512);
    }
    a_xq.upload(xq.data(), xq.size()); a_xd.upload(xd.data(), xd.size()); a_xs.upload(xs.data(), xs.size());
    (void)xs_out;
  };

  // ---- optional: dump the exact logits of the first ndump positions (for the chi-square tool)
  if (ndump > 0 && !dump_path.empty()) {
    FILE* df = std::fopen(dump_path.c_str(), "wb");
    const vk::Pipeline* p1 = P("head_exact", {{1, 1}, {2, 1}, {3, 0}, {4, 1}, {5, 4}});
    for (uint32_t i = 0; i < ndump && i < pos.size(); ++i) {
      size_t at = size_t(i) * pos.size() / ndump;
      load_batch(at, 1, nullptr);
      rec.begin();
      rec.dispatch(*p1, ExactP{a_pre.address, a_low.address, a_xq.address, a_xd.address, a_xs.address, a_logits.address, a_lid.address, a_lval.address, a_dummy.address, a_dummy.address, 0, 0, ROWS, NWG, 0, 0}, NWG, 1, 1, "dump");
      rec.end();
      run(rec, false);
      std::vector<float> lg(ROWS);
      a_logits.download(lg.data(), ROWS * 4);
      std::fwrite(lg.data(), 4, ROWS, df);
    }
    std::fclose(df);
    std::fprintf(stderr, "dumped %u logit vectors to %s\n", ndump, dump_path.c_str());
  }

  struct Cnt { long pos = 0, vs_twin = 0, vs_solo = 0, any_fb = 0, unsafe_sum = 0, unsafe_max = 0; std::vector<int> hist; };
  std::printf("# head_fused_e2e: COLS=%u nc=%u ncw=%u kappa mult %.2f, %zu positions, noise at the temperatures below (T = 0: greedy)\n", C, nc, ncw, mult, pos.size());
  std::printf("%-6s %8s %10s %10s %10s %10s %6s %6s %6s %6s %12s %12s\n", "T", "pos", "!= twin", "!= solo", "fb pos %", "unsafe avg", "p50", "p99", "max", "", "front us", "fb us");
  long all_bad = 0;
  for (double T : temps) {
    Cnt cn;
    cn.hist.assign(NWG + 1, 0);
    prof.clear();
    const float inv_t = T > 0 ? 1.0f / float(T) : 1.0f;
    for (size_t b0 = 0; b0 < pos.size(); b0 += C) {
      const uint32_t nb = uint32_t(std::min<size_t>(C, pos.size() - b0));
      load_batch(b0, nb, nullptr);
      // sampling records: column c of the batch = position b0 + c; seed from the position index; the noise position is a pseudo-random "absolute position"
      std::vector<uint32_t> rec_w(CMAX * kStride / 4, 0);
      std::vector<uint64_t> seeds(CMAX);
      std::vector<uint32_t> npos_(CMAX);
      for (uint32_t c = 0; c < CMAX; ++c) {
        uint64_t idx = b0 + std::min(c, nb - 1);
        seeds[c] = 0x9E3779B97F4A7C15ull * (idx + 1) ^ 0xA5A5A5A5ull;
        npos_[c] = uint32_t(1 + (idx * 7919) % 30000);
        uint32_t* w = &rec_w[c * kStride / 4];
        w[0] = T > 0 ? 1u : 0u;
        std::memcpy(&w[1], &inv_t, 4);
        w[2] = npos_[c]; w[3] = uint32_t(seeds[c]); w[4] = uint32_t(seeds[c] >> 32);
      }
      a_samp.upload(rec_w.data(), rec_w.size() * 4);
      // twin: the exact logits of every column -> CPU
      rec.begin();
      rec.dispatch(*p_full, ExactP{a_pre.address, a_low.address, a_xq.address, a_xd.address, a_xs.address, a_logits.address, a_lid.address, a_lval.address, a_dummy.address, a_dummy.address, 0, 0, ROWS, NWG, 0, 0},
                   NWG, 1, 1, "full");
      rec.end();
      run(rec, false);
      std::vector<uint32_t> twin(nb);
      {
        std::vector<float> lg(size_t(C) * ROWS);
        a_logits.download(lg.data(), lg.size() * 4);
        for (uint32_t c = 0; c < nb; ++c) {
          const float* z = &lg[size_t(c) * ROWS];
          if (T > 0) twin[c] = rue::gumbel::sample_row(z, ROWS, inv_t, seeds[c], npos_[c]);
          else { uint32_t b = 0; for (uint32_t i = 1; i < ROWS; ++i) if (z[i] > z[b]) b = i; twin[c] = b; }
        }
      }
      // fused, COLS = C
      record_front(C, p_front[C], a_samp.address, a_xq.address, a_xd.address, a_xs.address, a_res.address);
      run(rec, true);
      std::vector<uint32_t> res(C * 48);
      a_res.download(res.data(), res.size() * 4);
      std::vector<uint32_t> tok(nb), nun(nb);
      for (uint32_t c = 0; c < nb; ++c) {
        tok[c] = res[c * 48];
        // the unsafe count is in word 3 when the fallback ran; with nothing unsafe the front wrote 0 there
        nun[c] = res[c * 48 + 3];
      }
      // solo: one column at a time (COLS = 1, the record, activations and result slot of that column)
      for (uint32_t c = 0; c < nb; ++c) {
        record_front(1, p_front[1], a_samp.address + c * kStride, a_xq.address + c * kK, a_xd.address + c * 256, a_xs.address + c * 512, a_res.address + 192 * 7);
        run(rec, false);
        uint32_t solo[2];
        a_res.download(solo, 8, 192 * 7);
        cn.vs_solo += solo[0] != tok[c];
      }
      for (uint32_t c = 0; c < nb; ++c) {
        cn.pos++;
        cn.vs_twin += tok[c] != twin[c];
        cn.any_fb += nun[c] > 0;
        cn.unsafe_sum += nun[c];
        cn.unsafe_max = std::max<long>(cn.unsafe_max, nun[c]);
        cn.hist[std::min<uint32_t>(nun[c], NWG)]++;
        if (tok[c] != twin[c] && cn.vs_twin <= 5) std::fprintf(stderr, "DISAGREE T=%.2f set %s idx %ld: card %u, twin %u\n", T, sets[pos[b0 + c].first].name.c_str(), pos[b0 + c].second, tok[c], twin[c]);
      }
    }
    auto pct = [&](double q) { long acc = 0; for (size_t i = 0; i < cn.hist.size(); ++i) { acc += cn.hist[i]; if (acc >= q * cn.pos) return int(i); } return int(cn.hist.size() - 1); };
    std::printf("%-6.2f %8ld %10ld %10ld %9.2f%% %10.3f %6d %6d %6ld %6s %12.2f %12.2f\n", T, cn.pos, cn.vs_twin, cn.vs_solo, 100.0 * cn.any_fb / std::max(1L, cn.pos), double(cn.unsafe_sum) / std::max(1L, cn.pos),
                pct(0.5), pct(0.99), cn.unsafe_max, "", prof.count("front") ? prof["front"].first / std::max(1L, prof["front"].second) : 0.0, prof.count("fb") ? prof["fb"].first / std::max(1L, prof["fb"].second) : 0.0);
    all_bad += cn.vs_twin + cn.vs_solo;
  }
  std::printf("%s\n", all_bad ? "FAIL: disagreements" : "OK: the fused head picks the token of the CPU twin at every position and is row-exact");
  return all_bad ? 1 : 0;
}
