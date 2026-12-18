// rue-dflash2-gpu: test and benchmark of the DFlash2 drafter on the card (label gpu + model).
//
//   rue-dflash2-gpu parity  [--text code] [--anchors N]     per-stage parity against the CPU reference (src/draft/dflash2_*.cpp) with the reference's inputs injected:
//                                                           ring of K/V cells after an inject, every layer alone (the reference's residual injected at the layer start),
//                                                           the nodes of layer 0, the final norm, then the whole forecast: proposals against the reference
//   rue-dflash2-gpu accept  [--text code,think,edit,...]    acceptance replay on the recorded captures (taps A and greedy tokens): inject + forecast on the card for every anchor,
//                                                           tokens per round exactly as rue-dflash2-accept counts them, and the share of proposals that differ from the reference
//   rue-dflash2-gpu cost    [--pos N]                       microseconds per round (GPU window, wall clock, by stage group), stages, bytes
//   common: --shortlist N (head rows, 0 = every row; default 32768)  --recent N (recent-token ring rows)  --sel-host (selector tables in host memory)  --nsub N  --tol X  --drafter F  --drafter-name NAME (a file of RUE_DRAFTER_DIR; 77 = skipped when it is not there)  --captures DIR  --reps N
//
// Needs RUE_MODEL (the target's token_embd and output.weight), RUE_DRAFTER_DIR, and the captures / traces of rue-dflash2-capture / -accept (RUE_D2CAP_DIR).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/dflash2.hpp"
#include "draft/dflash2_trace.hpp"
#include "engine/dflash2_gpu.hpp"
#include "engine/dflash2_plan.hpp"
#include "kernels/kernel.hpp"
#include "vk/context.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

struct Args {
  std::string mode = "parity", texts, drafter, drafter_name, captures;
  uint32_t shortlist = 32768;
  bool sel_vram = true;
  double tol = 0.08;
  int anchors = 6, reps = 200;
  int64_t pos = 400;
  int64_t max_anchors = 1 << 30;
  bool unfused = false;
  uint32_t nsub = 2;
  bool loo = false;
  std::string poss, nsubs;
  uint32_t recent = 4096;
  std::string dump;   // accept: PREFIX of the anchors tables to write (the format of RUE_ANATOMY_SHADOW, read by rue-anatomy-sim)
};

std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> v;
  size_t i = 0;
  while (i <= s.size()) {
    size_t j = s.find(c, i);
    if (j == std::string::npos) j = s.size();
    if (j > i) v.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return v;
}

std::string slurp(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot read %s", path.c_str());
  std::string s;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  std::fclose(f);
  return s;
}

// ---- reference traces (d2trace-1 lines of type "pos") ----------------------------------------------------------------------------------------------------
struct TraceRow {
  int prop[8] = {}, truth[8] = {}, match = 0;
  float conf[8] = {};
  int cand[8][16] = {};
  float margin[8] = {};   // measuring (--dump): top-1 minus top-2 head logit; choice = rank of the chosen candidate
  int choice[8] = {};
};
std::vector<double> numbers_in(const std::string& s, size_t from, size_t to) {
  std::vector<double> v;
  to = std::min(to, s.size());
  for (size_t i = from; i < to;) {
    const char c = s[i];
    if ((c >= '0' && c <= '9') || c == '-') {
      char* end;
      v.push_back(std::strtod(s.c_str() + i, &end));
      i = static_cast<size_t>(end - s.c_str());
    } else {
      ++i;
    }
  }
  return v;
}
std::map<int64_t, TraceRow> read_trace(const std::string& path) {
  std::map<int64_t, TraceRow> out;
  const std::string all = slurp(path);
  size_t i = 0;
  while (i < all.size()) {
    size_t e = all.find('\n', i);
    if (e == std::string::npos) e = all.size();
    if (all.compare(i, 16, "{\"t\":\"pos\",\"pos\"") == 0) {
      const std::string line = all.substr(i, e - i);
      auto arr = [&](const char* key) {
        const size_t k = line.find(std::string("\"") + key + "\":[");
        const size_t a = line.find('[', k), b = line.find(']', a);
        return numbers_in(line, a + 1, b);
      };
      TraceRow r;
      const size_t kp = line.find("\"pos\":");
      const int64_t pos = std::strtoll(line.c_str() + kp + 6, nullptr, 10);
      const size_t km = line.find("\"match\":");
      r.match = static_cast<int>(std::strtol(line.c_str() + km + 8, nullptr, 10));
      auto p = arr("prop"), c = arr("conf"), t = arr("truth");
      for (int j = 0; j < 7; ++j) { r.prop[j + 1] = static_cast<int>(p[j]); r.conf[j + 1] = static_cast<float>(c[j]); r.truth[j + 1] = static_cast<int>(t[j]); }
      const size_t kc = line.find("\"cand\":[");
      auto cd = numbers_in(line, kc + 8, line.size());
      for (int j = 0; j < 7; ++j)
        for (int b = 0; b < 16; ++b) r.cand[j + 1][b] = static_cast<int>(cd[j * 16 + b]);
      out[pos] = r;
    }
    i = e + 1;
  }
  return out;
}

double rel_rms(const float* a, const float* b, size_t n) {
  double s2 = 0, b2 = 0;
  for (size_t i = 0; i < n; ++i) {
    s2 += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i]));
    b2 += double(b[i]) * double(b[i]);
  }
  return std::sqrt(s2 / std::max(b2, 1e-30));
}
std::vector<float> as_floats(const std::vector<uint8_t>& raw, size_t n = 0) {
  std::vector<float> v((n ? n : raw.size() / 4));
  std::memcpy(v.data(), raw.data(), v.size() * 4);
  return v;
}

// ---- the world: device, files, drafter, plans, a tap buffer ----------------------------------------------------------------------------------------------
struct World {
  Args args;
  std::unique_ptr<vk::Context> ctx;
  std::unique_ptr<vk::PipelineCache> pipes;
  gguf::File drafter_file, target_file;
  std::unique_ptr<DrafterGpu> drafter;
  std::unique_ptr<vk::Arena> tap_arena;
  uint64_t tap_addr = 0;
  uint32_t tap_rows = 0;
  std::unique_ptr<StepSubmitter> sub;

  void open_files() {
    std::string dp = args.drafter;
    if (dp.empty()) dp = env_str("RUE_DRAFTER_DIR") + "/Qwen4-35B-A3B-DFlash2-Q8_0.gguf";
    const std::string model = env_str("RUE_MODEL");
    if (model.empty()) fail("RUE_MODEL not set");
    drafter_file = gguf::File::open(dp);
    target_file = gguf::File::open(model);
    ctx = std::make_unique<vk::Context>();
    pipes = std::make_unique<vk::PipelineCache>(*ctx);
    pipes->add_shaders(kernels::kernel_shaders());
    sub = std::make_unique<StepSubmitter>(*ctx, 1);
  }
  void make_drafter(const std::vector<uint32_t>& corpus, uint32_t rows) {
    drafter.reset();
    DrafterOptions o;
    o.shortlist = args.shortlist;
    o.shortlist_corpus = corpus;
    o.selector_in_vram = args.sel_vram;
    o.tap_rows = rows;
    o.recent_rows = args.recent;
    drafter = std::make_unique<DrafterGpu>(*ctx, drafter_file, target_file, o);
    tap_rows = rows;
  }
  void make_taps(const float* taps, uint32_t rows) {
    tap_arena.reset();
    vk::Arena::Options ao;
    ao.bytes = size_t(rows) * dfl::kTapRow * 4 + 4096;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "taps";
    tap_arena = std::make_unique<vk::Arena>(*ctx, ao);
    // upload in pieces (the arena maps directly or stages)
    const size_t per = dfl::kTapRow * 4;
    for (uint32_t r = 0; r < rows; r += 256) tap_arena->upload(size_t(r) * per, taps + size_t(r) * dfl::kTapRow, size_t(std::min<uint32_t>(256, rows - r)) * per);
    tap_addr = tap_arena->address(0);
  }
  void run(const std::vector<const vk::Recorder*>& recs) {
    sub->submit(recs, 0);
    sub->wait_poll(0, 60.0);
  }
};

// stage index range whose names start with `prefix`
std::pair<int, int> stage_range(const StepPlan& p, const std::string& prefix) {
  int a = -1, b = -1;
  const auto& st = p.stages();
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i].name.rfind(prefix, 0) == 0) { if (a < 0) a = static_cast<int>(i); b = static_cast<int>(i); }
  return {a, b};
}

// the GPU's inject of n rows [pos0, pos0 + n) from the tap rows (row index = position), in passes of 8; all passes in ONE submit
void gpu_inject(World& W, DrafterPlans& pl, int64_t pos0, int n, std::vector<const vk::Recorder*> extra = {}, bool wait = true) {
  dfl::Ctl* c = W.drafter->ctl();
  std::vector<const vk::Recorder*> recs;
  int pass = 0;
  for (int done = 0; done < n; done += 8, ++pass) {
    const int m = std::min(8, n - done);
    c->inj_pos0[pass] = static_cast<uint32_t>(pos0 + done);
    c->inj_tap_row0[pass] = static_cast<uint32_t>(pos0 + done);
    auto r = pl.inject_recorders(m, pass);
    recs.insert(recs.end(), r.begin(), r.end());
    if (pass == 3) {   // 32 rows per submit
      W.run(recs);
      recs.clear();
      pass = -1;
    }
  }
  recs.insert(recs.end(), extra.begin(), extra.end());
  if (!recs.empty() && wait) W.run(recs);
}

struct GpuForecast {
  int token[8], choice[8], cand[8][16];
  float conf[8], logit[8][16];
};
GpuForecast read_out(DrafterGpu& D) {
  GpuForecast g;
  const volatile dfl::Out* o = D.out();
  for (int i = 0; i < 8; ++i) { g.token[i] = o->token[i]; g.choice[i] = o->choice[i]; g.conf[i] = o->conf[i]; }
  for (int i = 0; i < 8; ++i)
    for (int b = 0; b < 16; ++b) { g.cand[i][b] = o->cand[i][b]; g.logit[i][b] = o->logit[i][b]; }
  return g;
}

std::vector<uint32_t> corpus_ids(const std::vector<std::string>& skip, const std::string& dir) {
  std::set<uint32_t> ids;
  const char* names[] = {"code", "think", "prose", "edit", "codellama"};
  for (const char* n : names) {
    if (std::find(skip.begin(), skip.end(), n) != skip.end()) continue;
    const std::string p = dir + "/" + n + ".d2cap";
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f) continue;
    std::fclose(f);
    const draft::Capture c = draft::read_capture(p);
    for (int32_t t : c.tokens) if (t >= 0) ids.insert(static_cast<uint32_t>(t));
  }
  const std::string cd = env_str("RUE_LAB") + "/dev/df2ref/corpus";
  const char* cf[] = {"ctx40k.request.ids.txt", "edit8k.request.ids.txt"};
  for (const char* n : cf) {
    FILE* f = std::fopen((cd + "/" + n).c_str(), "rb");
    if (!f) continue;
    std::fclose(f);
    for (double v : numbers_in(slurp(cd + "/" + n), 0, std::string::npos)) if (v >= 0) ids.insert(static_cast<uint32_t>(v));
  }
  return std::vector<uint32_t>(ids.begin(), ids.end());
}

// ============================================================================================================================================================================
int mode_parity(World& W) {
  const Args& A = W.args;
  const std::string text = A.texts.empty() ? "code" : split(A.texts, ',')[0];
  const draft::Capture cap = draft::read_capture(A.captures + "/" + text + ".d2cap");
  const int T = draft::kTapLayers * draft::kTapDim;
  const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1;
  W.make_drafter(corpus_ids({text}, A.captures), static_cast<uint32_t>(cap.n_rows));
  W.make_taps(cap.tap_a.data(), cap.n_rows);
  std::fprintf(stderr, "%s\n", W.drafter->describe().c_str());
  auto ref_w = draft::Dflash2Weights::load(W.drafter_file.path(), W.target_file.path());
  draft::Dflash2Options ro;
  ro.threads = 16;
  draft::Dflash2 ref(*ref_w, ro);
  DrafterPlanOptions po;
  po.parity = true;
  po.fuse_norm = false;
  po.taps = W.tap_addr;
  po.tap_rows = W.tap_rows;
  DrafterPlans pl(*W.ctx, *W.pipes, *W.drafter, po);
  DrafterPlanOptions po2 = po;   // production form (fused norms, aliased workspace, one command buffer): the end-to-end result must be identical
  po2.parity = false;
  po2.fuse_norm = true;
  po.attn_nsub = po2.attn_nsub = A.nsub;
  DrafterPlans pl_prod(*W.ctx, *W.pipes, *W.drafter, po2);
  int bad = 0;
  auto check = [&](const char* what, double v, double tol) {
    const bool ok = v <= tol;
    std::printf("  %-44s %10.3e  %s\n", what, v, ok ? "ok" : "FAIL");
    if (!ok) ++bad;
  };
  std::printf("== parity on %s (tap A, prompt %u tokens), shortlist %u rows\n", text.c_str(), cap.n_prompt, W.drafter->head_n);

  // 1. inject: the ring after the prompt rows 0 .. P-1
  draft::Dflash2State st = ref.new_state();
  int64_t P = p0;
  std::printf("inject of %lld rows (reference: batches of 64; GPU: passes of 8, 32 rows per submit)\n", static_cast<long long>(P));
  for (int64_t r = 0; r < P; r += 64) ref.inject(st, cap.tap_a.data() + size_t(r) * T, static_cast<int>(std::min<int64_t>(64, P - r)), r);
  gpu_inject(W, pl, 0, static_cast<int>(P));
  {
    const size_t layer_halves = size_t(dfl::kRing) * 256;
    std::vector<uint16_t> kr(layer_halves * dfl::kLayers), vr(layer_halves * dfl::kLayers);
    W.drafter->ring_arena().download(0, kr.data(), kr.size() * 2);
    W.drafter->ring_arena().download(kr.size() * 2, vr.data(), vr.size() * 2);
    double worst_k = 0, worst_v = 0;
    for (uint32_t l = 0; l < dfl::kLayers; ++l) {
      std::vector<float> gk(size_t(P) * 256), gv(size_t(P) * 256), rk(size_t(P) * 256), rv(size_t(P) * 256);
      for (int64_t p = 0; p < P; ++p)
        for (int i = 0; i < 256; ++i) {
          const size_t src = l * layer_halves + size_t(p % dfl::kRing) * 256 + i;
          gk[p * 256 + i] = kernels::f16_to_f32(kr[src]);
          gv[p * 256 + i] = kernels::f16_to_f32(vr[src]);
          rk[p * 256 + i] = st.k[l][size_t(p % dfl::kRing) * 256 + i];
          rv[p * 256 + i] = st.v[l][size_t(p % dfl::kRing) * 256 + i];
        }
      worst_k = std::max(worst_k, rel_rms(gk.data(), rk.data(), gk.size()));
      worst_v = std::max(worst_v, rel_rms(gv.data(), rv.data(), gv.size()));
    }
    check("ring K cells, worst layer rms-rel", worst_k, 0.02);
    check("ring V cells, worst layer rms-rel", worst_v, 0.02);
  }

  // 2. forecast at the anchor P, the reference's inputs injected at the start of every layer
  const int anchor = cap.tokens[P];
  W.drafter->set_anchor(anchor, static_cast<uint32_t>(P));
  draft::ForecastDebug dbg;
  const draft::Forecast rf = ref.forecast(st, anchor, P, &dbg);
  auto& U = pl.forecast();
  const StepPlan& fp = *U.plan;
  Workspace& ws = *U.ws;
  PlanExecutor& ex = *U.ex;
  const size_t RD = size_t(8) * 2048;
  auto run_range = [&](const std::string& a, const std::string& b) {
    const int s0 = stage_range(fp, a).first, s1 = stage_range(fp, b).second;
    if (s0 < 0 || s1 < 0) fail("no stage range %s .. %s", a.c_str(), b.c_str());
    W.run(ex.recorders(static_cast<size_t>(s0), static_cast<size_t>(s1)));
  };
  std::printf("layers alone (the reference's residual injected at the start of every layer), anchor position %lld\n", static_cast<long long>(P));
  for (uint32_t l = 0; l < dfl::kLayers; ++l) {
    if (l > 0) ws.write("h", dbg.layer_out.data() + (l - 1) * RD, RD * 4);
    if (l == 0) run_range("start", "L0.resid");
    else run_range(strf("L%u.norm", l), strf("L%u.resid", l));
    auto h = as_floats(ws.read("h"), RD);
    char nm[64];
    std::snprintf(nm, sizeof nm, "layer %u output (residual), rms-rel", l);
    check(nm, rel_rms(h.data(), dbg.layer_out.data() + l * RD, RD), A.tol);
    if (l == 0) {
      auto node = [&](const char* buf, const char* ref_name, const char* what, size_t n = 0) {
        const auto& rr = dbg.nodes0.at(ref_name);
        if (n == 0) n = RD;
        auto g = as_floats(ws.read(buf), n);
        std::snprintf(nm, sizeof nm, "layer 0 %s", what);
        check(nm, rel_rms(g.data(), rr.data(), std::min(n, rr.size())), A.tol);
      };
      node("nn", "noise_norm-0", "attention norm (noise_norm)");
      node("a", "kqv_out-0", "attention output projection (kqv_out)");
      node("h1", "ffn_inp-0", "residual after attention (ffn_inp)");
      node("m", "ffn_norm-0", "FFN norm");
      node("gt", "ffn_gate-0", "ffn gate", size_t(8) * 6144);
      node("up", "ffn_up-0", "ffn up", size_t(8) * 6144);
      node("f", "ffn_out-0", "FFN down (ffn_out)");
    }
  }
  ws.write("h", dbg.layer_out.data() + 4 * RD, RD * 4);
  {
    auto hn = as_floats(ws.read("hn"), RD);
    // hn is bf16-rounded on the GPU: compare rows 1..7 with the reference's norm of the GPU's own layer 4 output
    check("final norm hn rows 1..7 (bf16 rounded), rms-rel", rel_rms(hn.data() + 2048, dbg.hn.data() + 2048, 7 * 2048), A.tol);
  }
  // 3. the whole forecast through the parity plan (own intermediates), then the production plan; both against the reference
  auto cmp_out = [&](const char* tag, DrafterGpu& D) {
    const GpuForecast g = read_out(D);
    int same_tok = 0, same_cand0 = 0, cand_overlap = 0;
    for (int r = 1; r <= 7; ++r) {
      same_tok += g.token[r] == rf.token[r];
      same_cand0 += g.cand[r][0] == rf.cand[r][0];
      std::set<int> a(rf.cand[r], rf.cand[r] + 16);
      for (int b = 0; b < 16; ++b) cand_overlap += a.count(g.cand[r][b]);
    }
    std::printf("  %s: tokens equal %d/7, top-1 candidate equal %d/7, candidate overlap %d/112; conf GPU/ref:", tag, same_tok, same_cand0, cand_overlap);
    for (int r = 1; r <= 7; ++r) std::printf(" %.3f/%.3f", g.conf[r], rf.conf[r]);
    std::printf("\n    GPU tokens:");
    for (int r = 1; r <= 7; ++r) std::printf(" %d", g.token[r]);
    std::printf("\n    ref tokens:");
    for (int r = 1; r <= 7; ++r) std::printf(" %d", rf.token[r]);
    std::printf("\n");
    double dl = 0;
    int n = 0;
    for (int r = 1; r <= 7; ++r)
      for (int b = 0; b < 16; ++b)
        for (int c = 0; c < 16; ++c)
          if (g.cand[r][b] == rf.cand[r][c]) { dl = std::max(dl, double(std::fabs(g.logit[r][b] - rf.logit[r][c]))); ++n; }
    std::printf("    max |logit difference| over %d shared candidates: %.3f\n", n, dl);
    return std::pair<int, int>(same_tok, cand_overlap);
  };
  W.run(ex.recorders());
  std::printf("whole forecast, parity plan (%zu stages, one command buffer each):\n", fp.stages().size());
  auto r1 = cmp_out("parity plan", *W.drafter);
  // production plan on the same ring
  GpuForecast keep = read_out(*W.drafter);
  W.drafter->set_anchor(anchor, static_cast<uint32_t>(P));
  std::memset(const_cast<dfl::Out*>(reinterpret_cast<const volatile dfl::Out*>(W.drafter->out())), 0, sizeof(dfl::Out));
  W.run(pl_prod.forecast_recorders());
  std::printf("production plan (fused norms, aliased workspace, one command buffer):\n");
  cmp_out("production plan", *W.drafter);
  const GpuForecast g2 = read_out(*W.drafter);
  int identical = 1;
  for (int r = 1; r <= 7; ++r) identical &= (g2.token[r] == keep.token[r]) && (g2.conf[r] == keep.conf[r]);
  check("production plan == parity plan (tokens and conf bit equal), mismatches", identical ? 0 : 1, 0);
  (void)r1;
  std::printf("%s: %d check(s) failed\n", bad ? "PARITY FAIL" : "PARITY OK", bad);
  return bad ? 1 : 0;
}

// ============================================================================================================================================================================
struct AcceptResult {
  std::string text;
  size_t anchors = 0, rounds = 0;
  double tpr = 0, se = 0;
  double ref_tpr = 0, ref_se = 0;
  long props = 0, props_diff = 0, rows_diff_first = 0;
  double us_mean = 0, us_median = 0;
};

AcceptResult accept_one(World& W, const std::string& text) {
  const Args& A = W.args;
  const draft::Capture cap = draft::read_capture(A.captures + "/" + text + ".d2cap");
  if (!cap.has_a) fail("capture %s has no tap A", text.c_str());
  const int64_t n_tok = static_cast<int64_t>(cap.tokens.size());
  const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1, p_last = n_tok - 1 - 7;
  if (A.loo || !W.drafter) {   // leave-one-out: the id list of every text excludes its own tokens; else one list for all (campaign prompts + the specials + id order)
    W.make_drafter(corpus_ids(A.loo ? std::vector<std::string>{text} : std::vector<std::string>{"code", "think", "prose", "edit", "codellama"}, A.captures), static_cast<uint32_t>(cap.n_rows));
    std::fprintf(stderr, "[%s] %s\n", text.c_str(), W.drafter->describe().c_str());
  }
  W.drafter->ctl()->tap_ring_rows = static_cast<uint32_t>(cap.n_rows);
  W.tap_rows = static_cast<uint32_t>(cap.n_rows);
  W.make_taps(cap.tap_a.data(), cap.n_rows);
  W.drafter->reset();
  W.drafter->clear_recent();
  int64_t noted = 0;   // tokens 0 .. noted-1 are known to the recent-token ring
  std::map<int64_t, TraceRow> trace;
  {
    FILE* f = std::fopen((A.captures + "/" + text + ".A.Q8_0.jsonl").c_str(), "rb");
    if (f) { std::fclose(f); trace = read_trace(A.captures + "/" + text + ".A.Q8_0.jsonl"); }
  }
  DrafterPlanOptions po;
  po.taps = W.tap_addr;
  po.tap_rows = W.tap_rows;
  po.fuse_norm = !A.unfused;
  po.attn_nsub = A.nsub;
  DrafterPlans pl(*W.ctx, *W.pipes, *W.drafter, po);
  AcceptResult R;
  R.text = text;
  // prompt rows 0 .. p0-1
  gpu_inject(W, pl, 0, static_cast<int>(p0));
  std::map<int64_t, std::pair<int, std::array<int, 8>>> gpu_prop;   // match, tokens
  std::map<int64_t, TraceRow> mine;
  std::vector<double> us;
  for (int64_t P = p0; P <= p_last && static_cast<int64_t>(R.anchors) < A.max_anchors; ++P) {
    for (; noted <= P; ++noted) W.drafter->note_token(static_cast<uint32_t>(cap.tokens[noted]));   // the request so far, up to and including the anchor
    W.drafter->set_anchor(cap.tokens[P], static_cast<uint32_t>(P));
    const double t0 = now_s();
    if (P > p0) {
      // the round's committed row P-1 and the forecast in ONE submit (as in the round loop)
      dfl::Ctl* c = W.drafter->ctl();
      c->inj_pos0[0] = static_cast<uint32_t>(P - 1);
      c->inj_tap_row0[0] = static_cast<uint32_t>(P - 1);
      auto recs = pl.inject_recorders(1, 0);
      auto fr = pl.forecast_recorders();
      recs.insert(recs.end(), fr.begin(), fr.end());
      W.run(recs);
    } else {
      W.run(pl.forecast_recorders());
    }
    us.push_back((now_s() - t0) * 1e6);
    const GpuForecast g = read_out(*W.drafter);
    TraceRow r;
    r.match = 0;
    bool prefix = true;
    for (int j = 1; j <= 7; ++j) {
      r.prop[j] = g.token[j];
      r.truth[j] = cap.tokens[P + j];
      r.conf[j] = g.conf[j];
      r.margin[j] = g.logit[j][0] - g.logit[j][1];
      r.choice[j] = g.choice[j];
      for (int b = 0; b < 16; ++b) r.cand[j][b] = g.cand[j][b];
      if (prefix && r.prop[j] == r.truth[j]) ++r.match; else prefix = false;
    }
    mine[P] = r;
    ++R.anchors;
  }
  // rounds walk (no confidence cutoff, 7 proposals)
  auto walk = [&](const std::map<int64_t, TraceRow>& tab, double& mean, double& se, size_t& rounds) {
    double s = 0, s2 = 0;
    size_t n = 0;
    for (int64_t P = p0; tab.count(P);) {
      const int acc = tab.at(P).match;
      const double tk = acc + 1;
      s += tk; s2 += tk * tk; ++n;
      P += acc + 1;
    }
    mean = n ? s / n : 0;
    const double var = n > 1 ? (s2 - s * s / n) / (n - 1) : 0;
    se = n ? std::sqrt(var / n) : 0;
    rounds = n;
  };
  walk(mine, R.tpr, R.se, R.rounds);
  if (!A.dump.empty()) {   // the proposals at every anchor with the capture's own text (measuring: rue-anatomy-sim)
    const std::string fn = A.dump + "." + text + ".anchors.tsv";
    if (FILE* f = std::fopen(fn.c_str(), "w")) {
      std::fprintf(f, "# prompt_len %u content_len %zu think_open -1 think_close -1 regime0 %d\n# text", cap.n_prompt, cap.tokens.size(), text == "think" ? 0 : 1);
      for (int64_t i = p0; i < n_tok; ++i) std::fprintf(f, " %d", cap.tokens[static_cast<size_t>(i)]);
      std::fprintf(f, "\npos\tn\tt1\tt2\tt3\tt4\tt5\tt6\tt7\tc1\tc2\tc3\tc4\tc5\tc6\tc7\tm1\tm2\tm3\tm4\tm5\tm6\tm7\tr1\tr2\tr3\tr4\tr5\tr6\tr7\n");
      for (const auto& kv : mine) {
        std::fprintf(f, "%lld\t7", static_cast<long long>(kv.first));
        for (int j = 1; j <= 7; ++j) std::fprintf(f, "\t%d", kv.second.prop[j]);
        for (int j = 1; j <= 7; ++j) std::fprintf(f, "\t%.6f", kv.second.conf[j]);
        for (int j = 1; j <= 7; ++j) std::fprintf(f, "\t%.4f", kv.second.margin[j]);
        for (int j = 1; j <= 7; ++j) std::fprintf(f, "\t%d", kv.second.choice[j]);
        std::fprintf(f, "\n");
      }
      std::fclose(f);
    }
  }
  size_t rr;
  if (!trace.empty()) walk(trace, R.ref_tpr, R.ref_se, rr);
  for (const auto& kv : mine) {
    auto it = trace.find(kv.first);
    if (it == trace.end()) continue;
    for (int j = 1; j <= 7; ++j) { ++R.props; R.props_diff += kv.second.prop[j] != it->second.prop[j]; }
    R.rows_diff_first += kv.second.prop[1] != it->second.prop[1];
  }
  std::sort(us.begin(), us.end());
  double sum = 0;
  for (double u : us) sum += u;
  R.us_mean = sum / std::max<size_t>(1, us.size());
  R.us_median = us.empty() ? 0 : us[us.size() / 2];
  return R;
}

int mode_accept(World& W) {
  const Args& A = W.args;
  std::vector<std::string> texts = split(A.texts.empty() ? "code,think,edit" : A.texts, ',');
  std::printf("== acceptance replay on the card: tap A, Q8_0 drafter, greedy captures; shortlist %u rows (%s)\n", A.shortlist, A.loo ? "leave-one-out id corpus" : "ids of the campaign prompts, specials, then id order: no capture text on the list");
  std::printf("recent-token ring: %u rows\n", A.recent);
  std::printf("%-10s %7s %7s  %-18s  %-18s  %-30s  %s\n", "text", "anchors", "rounds", "GPU tok/round", "reference", "proposals differing (rows 1..7)", "ms per anchor (wall: inject 1 + forecast, submit..fence)");
  int bad = 0;
  for (const std::string& t : texts) {
    AcceptResult R = accept_one(W, t);
    std::printf("%-10s %7zu %7zu  %5.2f +- %-5.2f      %5.2f +- %-5.2f      %5ld of %5ld = %5.1f %% (first row %ld)  mean %.0f us, median %.0f us\n", R.text.c_str(), R.anchors, R.rounds,
                R.tpr, R.se, R.ref_tpr, R.ref_se, R.props_diff, R.props, R.props ? 100.0 * R.props_diff / R.props : 0.0, R.rows_diff_first, R.us_mean, R.us_median);
    if (R.ref_tpr > 0 && std::fabs(R.tpr - R.ref_tpr) > 2.0 * std::hypot(R.se, R.ref_se) + 0.3) { std::printf("  FAIL: tokens per round differ from the reference beyond the statistical error\n"); ++bad; }
  }
  std::printf("%s\n", bad ? "ACCEPT FAIL" : "ACCEPT OK");
  return bad ? 1 : 0;
}

// ============================================================================================================================================================================
int mode_cost(World& W) {
  const Args& A = W.args;
  W.make_drafter(corpus_ids({}, A.captures), 8);
  std::vector<float> taps(size_t(8) * dfl::kTapRow);
  for (size_t i = 0; i < taps.size(); ++i) taps[i] = std::sin(0.001f * float(i)) * 3.0f + 0.5f * std::cos(0.37f * float(i % 2048));
  W.make_taps(taps.data(), 8);
  std::printf("%s\n", W.drafter->describe().c_str());
  const dfl::Out zero{};
  (void)zero;
  W.drafter->set_anchor(1000, static_cast<uint32_t>(A.pos));
  W.drafter->ctl()->inj_pos0[0] = static_cast<uint32_t>(A.pos - 8);
  for (int p = 0; p < 4; ++p) { W.drafter->ctl()->inj_pos0[p] = static_cast<uint32_t>(A.pos - 8); W.drafter->ctl()->inj_tap_row0[p] = 0; }
  auto bench = [&](DrafterPlans& pl, int m, bool with_inject, bool with_forecast, int reps) {
    std::vector<const vk::Recorder*> recs;
    if (with_inject) { auto r = pl.inject_recorders(m, 0); recs.insert(recs.end(), r.begin(), r.end()); }
    if (with_forecast) { auto r = pl.forecast_recorders(); recs.insert(recs.end(), r.begin(), r.end()); }
    std::vector<double> wall, gpu;
    for (int i = 0; i < 20 + reps; ++i) {
      const double t0 = now_s();
      W.run(recs);
      const double t1 = now_s();
      if (i >= 20) {
        wall.push_back((t1 - t0) * 1e6);
        double g = 0;
        for (const auto* r : recs) g += r->frame_us();
        gpu.push_back(g);
      }
    }
    std::sort(wall.begin(), wall.end());
    std::sort(gpu.begin(), gpu.end());
    return std::pair<double, double>(gpu[gpu.size() / 2], wall[wall.size() / 2]);
  };
  if (!A.nsubs.empty() || !A.poss.empty()) {   // sweep: attention split x position (ring fill)
    std::printf("== sweep (median of %d; GPU window = sum of the command buffers' timestamps, wall = submit .. fence)\n%-6s %-6s %14s %10s %22s %10s\n", A.reps, "nsub", "pos", "forecast GPU", "wall", "round (inject 6 + forecast)", "wall");
    for (const std::string& ns : split(A.nsubs.empty() ? std::to_string(A.nsub) : A.nsubs, ',')) {
      DrafterPlanOptions pq;
      pq.taps = W.tap_addr; pq.tap_rows = W.tap_rows; pq.profile = vk::ProfileMode::Frame; pq.fuse_norm = !A.unfused;
      pq.attn_nsub = static_cast<uint32_t>(std::atoi(ns.c_str()));
      DrafterPlans pq_pl(*W.ctx, *W.pipes, *W.drafter, pq);
      for (const std::string& ps : split(A.poss.empty() ? std::to_string(A.pos) : A.poss, ',')) {
        const int64_t pos = std::atoll(ps.c_str());
        W.drafter->set_anchor(1000, static_cast<uint32_t>(pos));
        for (int q = 0; q < 4; ++q) { W.drafter->ctl()->inj_pos0[q] = static_cast<uint32_t>(pos - 8); W.drafter->ctl()->inj_tap_row0[q] = 0; }
        auto f = bench(pq_pl, 0, false, true, A.reps);
        auto r = bench(pq_pl, 6, true, true, A.reps);
        std::printf("%-6s %-6lld %14.1f %10.1f %22.1f %10.1f\n", ns.c_str(), static_cast<long long>(pos), f.first, f.second, r.first, r.second);
      }
    }
    W.drafter->set_anchor(1000, static_cast<uint32_t>(A.pos));
    for (int q = 0; q < 4; ++q) { W.drafter->ctl()->inj_pos0[q] = static_cast<uint32_t>(A.pos - 8); W.drafter->ctl()->inj_tap_row0[q] = 0; }
  }
  DrafterPlanOptions po;
  po.taps = W.tap_addr;
  po.tap_rows = W.tap_rows;
  po.profile = vk::ProfileMode::Frame;
  po.fuse_norm = !A.unfused;
  po.attn_nsub = A.nsub;
  DrafterPlans pl(*W.ctx, *W.pipes, *W.drafter, po);
  std::printf("== cost per round at position %lld (ring %s), median of %d, production plan (fused norms, aliased workspace, one command buffer per plan)\n", static_cast<long long>(A.pos),
              A.pos >= 2048 ? "full" : "partly filled", A.reps);
  {
    auto& u = pl.forecast();
    std::printf("forecast: %zu stages, %zu dispatches, %u barriers; workspace %.2f MiB (aliased by lifetime; %.2f MiB without)\n", u.plan->stages().size(), u.plan->dispatch_count(), u.ex->barrier_count(),
                u.ws->bytes() / 1048576.0, u.ws->sum_of_buffers() / 1048576.0);
    for (int m : {1, 8}) {
      auto& ui = pl.inject(static_cast<uint32_t>(m), 0);
      std::printf("inject(%d rows): %zu stages, %zu dispatches, %u barriers; workspace %.2f MiB\n", m, ui.plan->stages().size(), ui.plan->dispatch_count(), ui.ex->barrier_count(), ui.ws->bytes() / 1048576.0);
    }
    uint64_t ws_all = 0;
    for (uint32_t m = 1; m <= 8; ++m) ws_all += pl.inject(m, 0).ws->bytes();
    std::printf("device memory of the drafter: %.1f MiB (weights, ring, head, selector, control) + workspaces %.1f MiB (forecast + inject 1..8 rows) = %.1f MiB of the 614 MiB (0.6 GiB) budget\n",
                W.drafter->memory.device_total() / 1048576.0, (u.ws->bytes() + ws_all) / 1048576.0, (W.drafter->memory.device_total() + u.ws->bytes() + ws_all) / 1048576.0);
  }
  std::printf("%-26s %12s %12s\n", "what", "GPU window us", "wall us");
  auto fc = bench(pl, 0, false, true, A.reps);
  std::printf("%-26s %12.1f %12.1f\n", "forecast", fc.first, fc.second);
  for (int m = 1; m <= 8; ++m) {
    auto ij = bench(pl, m, true, false, A.reps);
    std::printf("%-26s %12.1f %12.1f\n", strf("inject %d row%s", m, m > 1 ? "s" : "").c_str(), ij.first, ij.second);
  }
  for (int m : {1, 3, 6, 8}) {
    auto rd = bench(pl, m, true, true, A.reps);
    std::printf("%-26s %12.1f %12.1f\n", strf("round: inject %d + forecast", m).c_str(), rd.first, rd.second);
  }
  // by stage group (profile = Stages: a timestamp per stage drains the pipeline, so the sum is a little above the window)
  {
    DrafterPlanOptions ps = po;
    ps.profile = vk::ProfileMode::Stages;
    ps.single_cb = true;
    DrafterPlans pls(*W.ctx, *W.pipes, *W.drafter, ps);
    std::vector<const vk::Recorder*> recs;
    { auto r = pls.inject_recorders(6, 0); recs.insert(recs.end(), r.begin(), r.end()); }
    { auto r = pls.forecast_recorders(); recs.insert(recs.end(), r.begin(), r.end()); }
    for (int i = 0; i < 10; ++i) W.run(recs);
    std::map<std::string, std::pair<int, double>> grp;
    auto add = [&](DrafterPlans::Unit& u, const std::string& pre) {
      for (const auto& g : u.ex->profile_groups()) { grp[pre + g.group].first += g.count; grp[pre + g.group].second += g.total_us; }
    };
    add(pls.inject(6, 0), "inject  ");
    add(pls.forecast(), "forecast");
    std::printf("\nper stage group (Stages profile, one timestamp per stage: includes the drain, about 1 us per stage), inject 6 rows + forecast:\n%-24s %7s %10s %10s\n", "group", "stages", "us", "us/stage");
    std::vector<std::pair<std::string, std::pair<int, double>>> rows(grp.begin(), grp.end());
    std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.second.second > b.second.second; });
    double tot = 0;
    int tn = 0;
    for (auto& r : rows) {
      std::printf("%-24s %7d %10.1f %10.2f\n", r.first.c_str(), r.second.first, r.second.second, r.second.second / r.second.first);
      tot += r.second.second; tn += r.second.first;
    }
    std::printf("%-24s %7d %10.1f\n", "total", tn, tot);
  }
  // bytes
  const double MB = 1e6;
  const double w_layer = 4456448.0 * 2 + 557056 * 2 + 13369344.0 * 3 + 1114112.0 * 2;
  std::printf("\nbytes read per round: forecast weights %.1f MB (5 layers x %.1f MB) + head shortlist %.1f MB + selector rows 0.1 MB; inject: fc 22.3 MB + wk/wv 5.6 MB\n", 5 * w_layer / MB, w_layer / MB,
              double(W.drafter->head_n) * 1680 / MB);
  const double bytes = 5 * w_layer + double(W.drafter->head_n) * 1680 + 22282240 + 5570560 + 120000;
  std::printf("roofline at 790 GB/s: %.0f us for %.1f MB (inject + forecast)\n", bytes / 790e3, bytes / MB);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    World W;
    Args& A = W.args;
    if (argc > 1 && argv[1][0] != '-') A.mode = argv[1];
    for (int i = (argc > 1 && argv[1][0] != '-') ? 2 : 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--text" || a == "--texts") A.texts = need();
      else if (a == "--shortlist") A.shortlist = static_cast<uint32_t>(std::atol(need().c_str()));
      else if (a == "--sel-vram") A.sel_vram = true;
      else if (a == "--sel-host") A.sel_vram = false;
      else if (a == "--unfused") A.unfused = true;
      else if (a == "--recent") A.recent = static_cast<uint32_t>(std::atoi(need().c_str()));
      else if (a == "--nsub") A.nsub = static_cast<uint32_t>(std::atoi(need().c_str()));
      else if (a == "--loo") A.loo = true;
      else if (a == "--dump") A.dump = need();
      else if (a == "--poss") A.poss = need();
      else if (a == "--nsubs") A.nsubs = need();
      else if (a == "--tol") A.tol = std::atof(need().c_str());
      else if (a == "--anchors") A.anchors = std::atoi(need().c_str());
      else if (a == "--max-anchors") A.max_anchors = std::atoll(need().c_str());
      else if (a == "--reps") A.reps = std::atoi(need().c_str());
      else if (a == "--pos") A.pos = std::atoll(need().c_str());
      else if (a == "--drafter") A.drafter = need();
      else if (a == "--drafter-name") A.drafter_name = need();
      else if (a == "--captures") A.captures = need();
      else fail("unknown option %s", a.c_str());
    }
    if (A.captures.empty()) A.captures = env_str("RUE_D2CAP_DIR", env_str("RUE_LAB") + "/dev/df2ref/traces");
    if (env_str("RUE_MODEL").empty() || env_str("RUE_DRAFTER_DIR").empty()) {
      std::fprintf(stderr, "rue-dflash2-gpu: RUE_MODEL / RUE_DRAFTER_DIR not set: skipped\n");
      return 77;
    }
    if (!A.drafter_name.empty()) {   // a drafter file of the drafter directory by name; the test is skipped when the directory does not have it
      A.drafter = env_str("RUE_DRAFTER_DIR") + "/" + A.drafter_name;
      FILE* df = std::fopen(A.drafter.c_str(), "rb");
      if (!df) { std::fprintf(stderr, "rue-dflash2-gpu: no %s: skipped\n", A.drafter.c_str()); return 77; }
      std::fclose(df);
    }
    if (A.mode != "cost") {
      FILE* f = std::fopen((A.captures + "/code.d2cap").c_str(), "rb");
      if (!f) { std::fprintf(stderr, "rue-dflash2-gpu: no captures in %s: skipped\n", A.captures.c_str()); return 77; }
      std::fclose(f);
    }
    W.open_files();
    if (A.mode == "parity") return mode_parity(W);
    if (A.mode == "accept") return mode_accept(W);
    if (A.mode == "cost") return mode_cost(W);
    fail("unknown mode %s (parity | accept | cost)", A.mode.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-gpu: %s\n", e.what());
    return 1;
  }
}
