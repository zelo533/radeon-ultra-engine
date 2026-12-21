// rue-mtpparity: tests and benchmark of the MTP drafter. Labels gpu + model.
//
//   --mode feed      every tap of Reference::draft_step (act32 mode, taps of docs/TAPS.md) at --tokens positions of a real sequence, with the REFERENCE's inputs (the
//                    trunk residual h of the row before, the token) injected into the draft chain plan (depth 1, parity executor: one command buffer per stage);
//                    --inject 1 (default) additionally replaces the residual by the reference's at the block boundaries (after eh_proj, after the attention half, after the
//                    FFN half) so that every part is compared ALONE (the method of rue-gpuparity --mode feed); inject 0 shows the error of the whole block.
//   --mode feeddump  (CPU only) the reference side of feed written to --out; feed --h FILE reads it instead of running the reference (keeps the GPU job short)
//   --mode catchup   the cache cells (K, V, pooled keys) written by the catch-up pass over m = 1, 3, 8 rows against the ones the draft chain writes for the same rows
//   --mode hdump     (GPU) the plain engine over a sequence, writes the trunk residual h_p (R after block 39, f32 [8192]) of every position to --out
//   --mode refchain  (CPU only) the reference draft_step: catch-up over every row and chained proposals (d steps, shortlist head, act32 mode) at the anchors, from h of --h
//   --mode chain     (GPU) the card: catch-up + draft chain at the same anchors, compared with --ref (or with an in-process reference when --ref is absent)
//   --mode bench     (GPU) cost of the chain (depth 1..4) and of the catch-up (1..8 rows): wall, GPU window, stage-group profile
//
//   rue-mtpparity --mode M [--seq code|think|FILE] [--tokens N] [--anchors A0:A1:STEP] [--depth D] [--h FILE] [--ref FILE] [--out FILE] [--kv CELLS] [--tol X]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <unordered_set>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/mtp_plan.hpp"
#include "engine/mtp_state.hpp"
#include "kernels/kernel.hpp"
#include "ref/ref.hpp"

#ifndef RUE_MTP_DATA_DIR
#define RUE_MTP_DATA_DIR ""
#endif

using namespace rue;
using namespace rue::engine;

namespace {

// ---------------------------------------------------------------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------------------------------------------------------------
std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<long> parse_ints(const std::string& s, size_t from, size_t to) {
  std::vector<long> v;
  to = std::min(to, s.size());
  for (size_t i = from; i < to;) {
    if (s[i] >= '0' && s[i] <= '9') {
      long x = 0;
      while (i < to && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}
std::vector<long> json_array(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("key %s not found", key);
  size_t a = s.find('[', k), b = s.find(']', a);
  return parse_ints(s, a + 1, b);
}

struct Seq {
  std::vector<int32_t> tok;
  size_t n_prompt = 0;
};
Seq load_seq(const std::string& which) {
  std::string path = which;
  if (which == "code" || which == "think") {
    std::string dir = env_str("RUE_SRC").empty() ? std::string(RUE_MTP_DATA_DIR) : env_str("RUE_SRC") + "/src/engine/data";
    path = dir + "/mtp_" + which + "_gen.json";
  }
  const std::string js = slurp(path);
  Seq s;
  for (long v : json_array(js, "prompt_ids")) s.tok.push_back(static_cast<int32_t>(v));
  s.n_prompt = s.tok.size();
  for (long v : json_array(js, "generated_ids")) s.tok.push_back(static_cast<int32_t>(v));
  return s;
}

std::vector<float> read_floats(const std::string& path, size_t n_per, size_t* count) {
  const std::string raw = slurp(path);
  std::vector<float> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), raw.size());
  *count = v.size() / n_per;
  return v;
}

struct Err {
  double max_rel = 0, rms_rel = 0;
};
Err compare(const float* a, const float* b, size_t n) {
  double mx = 0, mb = 0, s2 = 0, b2 = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i])) return {1e30, 1e30};
    const double d = std::fabs(double(a[i]) - double(b[i]));
    mx = std::max(mx, d);
    mb = std::max(mb, std::fabs(double(b[i])));
    s2 += d * d;
    b2 += double(b[i]) * double(b[i]);
  }
  return {mx / std::max(mb, 1e-30), std::sqrt(s2 / std::max(b2, 1e-30))};
}

struct Stat {
  double worst_max = 0, worst_rms = 0, sum_rms = 0;
  int n = 0;
  void add(const Err& e) {
    worst_max = std::max(worst_max, e.max_rel);
    worst_rms = std::max(worst_rms, e.rms_rel);
    sum_rms += e.rms_rel;
    ++n;
  }
};

std::vector<float> floats_of(const std::vector<uint8_t>& raw, size_t n = 0) {
  std::vector<float> v((n ? n : raw.size() / 4));
  std::memcpy(v.data(), raw.data(), v.size() * 4);
  return v;
}
std::vector<float> dequant(Workspace& ws, const std::string& base, size_t n) {   // act32 arrays "<base>.q/.d/.s" -> floats
  const std::vector<uint8_t> q = ws.read(base + ".q"), d = ws.read(base + ".d");
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) {
    float dv;
    std::memcpy(&dv, d.data() + (i / 32) * 4, 4);
    out[i] = float(int8_t(q[i])) * dv;
  }
  return out;
}

using RawTaps = std::map<std::string, std::vector<uint8_t>>;
struct TapMap {
  const RawTaps& m;
  explicit TapMap(const RawTaps& t) : m(t) {}
  const float* get(const std::string& name, size_t floats) const {
    auto it = m.find(name);
    if (it == m.end()) fail("reference tap '%s' was not recorded", name.c_str());
    if (it->second.size() != floats * 4) fail("reference tap '%s' has %zu floats, expected %zu", name.c_str(), it->second.size() / 4, floats);
    return reinterpret_cast<const float*>(it->second.data());
  }
  const int32_t* geti(const std::string& name, size_t n) const { return reinterpret_cast<const int32_t*>(get(name, n)); }
};

// what the reference produced at one position (the feed dump: written by --mode feeddump on the CPU, read by --mode feed on the card)
struct PosDump {
  int p = 0;
  int32_t token = 0;
  std::vector<float> h_prev, logits;
  RawTaps taps;
};
void write_dump(std::ostream& f, const PosDump& d) {
  auto w = [&](const void* x, size_t n) { f.write(reinterpret_cast<const char*>(x), std::streamsize(n)); };
  uint64_t u = d.p; w(&u, 8);
  int64_t t = d.token; w(&t, 8);
  w(d.h_prev.data(), 8192 * 4);
  u = d.logits.size(); w(&u, 8);
  w(d.logits.data(), d.logits.size() * 4);
  u = d.taps.size(); w(&u, 8);
  for (auto& kv : d.taps) {
    u = kv.first.size(); w(&u, 8); w(kv.first.data(), kv.first.size());
    u = kv.second.size(); w(&u, 8); w(kv.second.data(), kv.second.size());
  }
}
bool read_dump(std::istream& f, PosDump* d) {
  auto r = [&](void* x, size_t n) { f.read(reinterpret_cast<char*>(x), std::streamsize(n)); return bool(f); };
  uint64_t u;
  if (!r(&u, 8)) return false;
  d->p = int(u);
  int64_t t;
  r(&t, 8);
  d->token = int32_t(t);
  d->h_prev.resize(8192);
  r(d->h_prev.data(), 8192 * 4);
  r(&u, 8);
  d->logits.resize(u);
  r(d->logits.data(), u * 4);
  r(&u, 8);
  d->taps.clear();
  for (uint64_t i = 0, n = u; i < n; ++i) {
    r(&u, 8);
    std::string name(u, '\0');
    r(name.data(), u);
    r(&u, 8);
    std::vector<uint8_t> raw(u);
    r(raw.data(), u);
    d->taps[name] = std::move(raw);
  }
  return bool(f);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// device side shared by feed / chain / bench
// ---------------------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kHStride = 8192 * 4, kEStride = 4096, kRowsMax = 8;
bool g_two_stage = true;   // --head exact|two
uint32_t g_ring_slots = 8192;   // --ring-slots N (a small ring exercises the FIFO wrap-around)
bool g_one_submit = false;   // --one-submit: catch-up and chain of an anchor in ONE vkQueueSubmit2 (chain input in row 7 of the input buffer)
bool g_ring = false;       // --ring: the recent ring holds every token of the sequence seen so far that is not in the static list (reference side: the same members)

struct Dev {
  vk::Context* ctx = nullptr;
  std::unique_ptr<vk::Context> own_ctx;
  const gguf::File* weights = nullptr;
  std::unique_ptr<gguf::File> own_weights;
  std::unique_ptr<MtpModel> model;
  std::unique_ptr<MtpState> state;
  std::unique_ptr<vk::PipelineCache> pipes;
  std::unique_ptr<StepSubmitter> sub;
  std::unique_ptr<vk::HostBuffer> in, res;
  uint64_t h_addr(uint32_t r = 0) const { return in->address(size_t(r) * kHStride); }
  uint64_t e_addr(uint32_t r = 0) const { return in->address(size_t(kRowsMax) * kHStride + size_t(r) * kEStride); }

  void init(vk::Context* external_ctx, const gguf::File* external_weights, uint32_t kv_cells, const MtpModelOptions& mo = {}) {
    if (external_ctx) ctx = external_ctx;
    else { own_ctx = std::make_unique<vk::Context>(); ctx = own_ctx.get(); }
    if (external_weights) weights = external_weights;
    else { own_weights = std::make_unique<gguf::File>(gguf::File::open(env_str("RUE_MODEL"))); weights = own_weights.get(); }
    model = MtpModel::load(*ctx, *weights, mo);
    MtpStateConfig sc;
    sc.kv_cells = kv_cells;
    sc.kv = parse_kv_format("auto");   // RUE_KV=q8 runs this tool on the 8-bit cache
    state = std::make_unique<MtpState>(*ctx, sc);
    pipes = std::make_unique<vk::PipelineCache>(*ctx);
    pipes->add_shaders(kernels::kernel_shaders());
    pipes->add_shaders(decode_shaders());
    sub = std::make_unique<StepSubmitter>(*ctx, 1);
    in = std::make_unique<vk::HostBuffer>(*ctx, size_t(kRowsMax) * (kHStride + kEStride) + 4096, vk::HostBuffer::Use::ToDevice, "mtp-in");
    res = std::make_unique<vk::HostBuffer>(*ctx, 4096, vk::HostBuffer::Use::FromDevice, "mtp-res");
    std::memset(in->data(), 0, in->size());
    std::memset(res->data(), 0, res->size());
  }
  void set_row(uint32_t r, const float* h, int32_t token) {   // h = nullptr: zeros
    float* hp = in->as<float>(size_t(r) * kHStride);
    if (h) std::memcpy(hp, h, kHStride);
    else std::memset(hp, 0, kHStride);
    std::memcpy(in->data() + size_t(kRowsMax) * kHStride + size_t(r) * kEStride, weights->get("token_embd.weight").data + size_t(token) * kEStride, kEStride);
  }
  double run(const std::vector<const vk::Recorder*>& recs) {
    sub->submit(recs, 0);
    const double t = now_s();
    sub->wait_poll(0);
    return (now_s() - t) * 1e6;
  }
  MtpStepRecord record(uint32_t j) const {
    MtpStepRecord r;
    std::memcpy(&r, res->data() + size_t(j) * 32, 32);
    return r;
  }
};

// ---------------------------------------------------------------------------------------------------------------------------------
// feed mode
// ---------------------------------------------------------------------------------------------------------------------------------
// the reference side of the feed test: the trunk (act32) over the first ntok tokens and the draft row at every position, taps recorded
std::vector<PosDump> feed_reference(const Seq& seq, int ntok) {
  ref::Options ro;
  ro.mode = ref::Mode::Act32;
  auto R = ref::Reference::load(env_str("RUE_MODEL"), env_str("RUE_NGRAM"), ro);
  ref::State rst = R->new_state();
  ref::MtpState mst = R->new_mtp_state();
  std::vector<float> h_prev(8192, 0.0f), h_cur(8192), logits(ref::kVocab), h_out(8192);
  std::vector<PosDump> out;
  for (int p = 0; p < ntok; ++p) {
    R->step(rst, seq.tok[p], nullptr, nullptr, h_cur.data());
    ref::Taps taps("^(mtp\\.|L40\\.(?!attn\\.state))");
    R->draft_step(mst, seq.tok[p], h_prev.data(), logits.data(), h_out.data(), &taps);
    PosDump d;
    d.p = p;
    d.token = seq.tok[p];
    d.h_prev = h_prev;
    d.logits = logits;
    for (const auto& e : taps.entries) d.taps[e.name] = e.raw;
    out.push_back(std::move(d));
    h_prev = h_cur;
    if ((p + 1) % 4 == 0) std::fprintf(stderr, "feed reference: %d / %d positions\n", p + 1, ntok);
  }
  return out;
}

int mode_feed(const std::string& seq_name, int ntok, bool inject_only, double tol, const std::string& dump_in) {
  const Seq seq = load_seq(seq_name);
  if (size_t(ntok) > seq.tok.size()) fail("--tokens %d > %zu", ntok, seq.tok.size());
  std::vector<PosDump> dumps;
  if (dump_in.empty()) dumps = feed_reference(seq, ntok);
  else {
    std::ifstream f(dump_in, std::ios::binary);
    if (!f) fail("cannot read %s", dump_in.c_str());
    PosDump d;
    while (int(dumps.size()) < ntok && read_dump(f, &d)) dumps.push_back(d);
    if (int(dumps.size()) < ntok) fail("%s holds %zu positions, --tokens %d", dump_in.c_str(), dumps.size(), ntok);
  }
  Dev dev;
  dev.init(nullptr, nullptr, 1024);
  MtpChainConfig cc;
  cc.depth = 1;
  cc.two_stage_head = g_two_stage;
  MtpChain chain(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address(), /*parity*/ true);
  const MtpChainPlan& pl = chain.plan();
  auto S = [&](const char* name) {
    const int i = pl.stage_index(std::string("S0.") + name);
    if (i < 0) fail("no stage S0.%s", name);
    return size_t(i);
  };
  std::map<std::string, Stat> stats[2];     // [inject]
  std::map<std::string, int> intstats[2];
  int top_agree[2] = {0, 0}, n_pos = 0;
  double margin_diff_max = 0;
  const std::vector<int32_t>& ids = dev.model->static_ids();
  for (int p = 0; p < ntok; ++p) {
    const PosDump& dp = dumps[p];
    const std::vector<float>& logits = dp.logits;
    const std::vector<float>& h_prev = dp.h_prev;
    TapMap tm(dp.taps);
    const MtpTop ref_top = mtp_top_over(logits.data(), ids);
    // card, twice: with the residual injected at the block boundaries, and free-running
    for (int inject = 1; inject >= 0; --inject) {
      if (inject_only && !inject) continue;
      auto& st = stats[inject];
      dev.set_row(0, p == 0 ? nullptr : h_prev.data(), seq.tok[p]);
      chain.bind(uint32_t(p), dev.h_addr(), dev.e_addr());
      PlanExecutor& ex = chain.exec();
      Workspace& ws = chain.ws();
      size_t done = 0;   // stages run so far
      auto run_to = [&](size_t stage) {
        if (stage + 1 > done) {
          dev.run(ex.recorders(done, stage));
          done = stage + 1;
        }
      };
      auto cmp = [&](const char* tap_name, const std::vector<float>& gpu, const float* ref_v, size_t n) { st[tap_name].add(compare(gpu.data(), ref_v, n)); };
      // ---- input stage
      run_to(S("in"));
      cmp("mtp.in.a32", dequant(ws, "mtp.in", 4 * 4096), tm.get("mtp.in.a32", 4 * 4096), 4 * 4096);
      run_to(S("eh"));
      cmp("mtp.eh", floats_of(ws.read("R"), 8192), tm.get("mtp.eh", 8192), 8192);
      if (inject) ws.write("R", tm.get("mtp.eh", 8192), 8192 * 4);
      // ---- attention half
      auto hc_checks = [&](const std::string& pre, const std::string& tap, const char* side, bool head) {
        run_to(S((pre + ".norm").c_str()));
        if (!head) cmp((tap + "xn.a32").c_str(), dequant(ws, "hc.xn", 8192), tm.get(tap + "xn.a32", 8192), 8192);
        run_to(S((pre + ".down").c_str()));
        {
          std::vector<float> lo = floats_of(ws.read("hc.lo"));
          const size_t nz = head ? 256 : 260;
          lo.resize(nz);
          for (float& v : lo) v *= 0.25f;
          cmp((tap + "z").c_str(), lo, tm.get(tap + "z", nz), nz);
        }
        run_to(S((pre + ".up").c_str()));
        cmp((tap + "x").c_str(), floats_of(ws.read("x"), 2048), tm.get(tap + "x", 2048), 2048);
        cmp((tap + "x.a32").c_str(), dequant(ws, "x.a", 2048), tm.get(tap + "x.a32", 2048), 2048);
        (void)side;
      };
      hc_checks("attn.hc", "L40.hc_attn.", "attn", false);
      run_to(S("attn.proj"));
      cmp("L40.attn.qfull", floats_of(ws.read("qraw"), 8192), tm.get("L40.attn.qfull", 8192), 8192);
      cmp("L40.attn.k_proj", floats_of(ws.read("kraw"), 512), tm.get("L40.attn.k_proj", 512), 512);
      cmp("L40.attn.v", floats_of(ws.read("vraw"), 512), tm.get("L40.attn.v", 512), 512);
      cmp("L40.attn.idx.k_raw", floats_of(ws.read("ikraw"), 128), tm.get("L40.attn.idx.k_raw", 128), 128);
      run_to(S("attn.prep"));
      cmp("L40.attn.q", floats_of(ws.read("qn"), 4096), tm.get("L40.attn.q", 4096), 4096);
      {
        const std::vector<uint16_t> kc = kv_read_f16(dev.state->kv_k, dev.state->kv_format().k, p, 1);   // the 8-bit cache: the cell as the readers dequantise it
        std::vector<float> kf(512);
        for (int i = 0; i < 512; ++i) kf[i] = kernels::f16_to_f32(kc[i]);
        cmp("L40.attn.k (cache)", kf, tm.get("L40.attn.k", 512), 512);
        if ((p + 1) % 4 == 0) {
          std::vector<uint16_t> pc(128);
          dev.state->pooled.download(pc.data(), 256, size_t(p / 4) * 256);
          std::vector<float> pf(128);
          for (int i = 0; i < 128; ++i) pf[i] = kernels::f16_to_f32(pc[i]);
          cmp("L40.attn.idx.pool_new", pf, tm.get("L40.attn.idx.pool_new", 128), 128);
        }
      }
      run_to(S("attn.merge"));
      cmp("L40.attn.gated.a32", dequant(ws, "attn.o", 4096), tm.get("L40.attn.gated.a32", 4096), 4096);
      run_to(S("attn.out"));
      cmp("L40.attn.out", floats_of(ws.read("y"), 2048), tm.get("L40.attn.out", 2048), 2048);
      run_to(S("attn.write"));
      cmp("L40.res.after_attn", floats_of(ws.read("R"), 8192), tm.get("L40.res.after_attn", 8192), 8192);
      if (inject) ws.write("R", tm.get("L40.res.after_attn", 8192), 8192 * 4);
      // ---- feed-forward half
      hc_checks("ffn.hc", "L40.hc_ffn.", "ffn", false);
      run_to(S("ffn.router"));
      cmp("L40.ffn.router_logits", floats_of(ws.read("moe.logits"), 256), tm.get("L40.ffn.router_logits", 256), 256);
      run_to(S("ffn.gate_up"));
      {
        std::vector<uint32_t> gi(8);
        const std::vector<uint8_t> raw = ws.read("moe.ids");
        std::memcpy(gi.data(), raw.data(), 32);
        const int32_t* ri = tm.geti("L40.ffn.top8", 8);
        int same = 0;
        for (int i = 0; i < 8; ++i)
          for (int k = 0; k < 8; ++k)
            if (int32_t(gi[i]) == ri[k]) ++same;
        intstats[inject]["top8 set agreement (of 8)"] += same;
        intstats[inject]["top8 positions"] += 8;
        cmp("L40.ffn.wts", floats_of(ws.read("moe.wts"), 8), tm.get("L40.ffn.wts", 8), 8);
        if (same == 8) {   // same expert set: compare the hidden activations slot by slot (the slot order follows the router)
          bool same_order = true;
          for (int i = 0; i < 8; ++i) same_order &= int32_t(gi[i]) == ri[i];
          if (same_order) cmp("L40.ffn.swiglu.a32", dequant(ws, "moe.hid", 8 * 512), tm.get("L40.ffn.swiglu.a32", 8 * 512), 8 * 512);
        }
        std::vector<float> sh = dequant(ws, "sh.hid", 512);
        const float gsig = tm.get("L40.ffn.sh_gsig", 1)[0];
        const float* ssw = tm.get("L40.ffn.sh_swiglu", 512);
        std::vector<float> want(512);
        for (int i = 0; i < 512; ++i) want[i] = ssw[i] * gsig;   // the card scales the shared hidden vector by the gate before its down projection
        cmp("L40.ffn.sh_swiglu*gsig (a32)", sh, want.data(), 512);
      }
      run_to(S("ffn.down"));
      cmp("L40.ffn.moe (routed)", floats_of(ws.read("y"), 2048), tm.get("L40.ffn.moe", 2048), 2048);
      cmp("L40.ffn.sh_out", floats_of(ws.read("sh.out"), 2048), tm.get("L40.ffn.sh_out", 2048), 2048);
      run_to(S("ffn.write"));
      cmp("L40.res.after_ffn", floats_of(ws.read("R"), 8192), tm.get("L40.res.after_ffn", 8192), 8192);
      if (inject) ws.write("R", tm.get("L40.res.after_ffn", 8192), 8192 * 4);
      // ---- head mixer and proposal
      {
        run_to(S("head.hc.norm"));
        run_to(S("head.hc.down"));
        {
          std::vector<float> lo = floats_of(ws.read("hc.lo"));
          lo.resize(256);
          for (float& v : lo) v *= 0.25f;
          cmp("mtp.head.z", lo, tm.get("mtp.head.z", 256), 256);
        }
        run_to(S("head.hc.up"));
        cmp("mtp.head.x", floats_of(ws.read("x"), 2048), tm.get("mtp.head.x", 2048), 2048);
        cmp("mtp.head.x.a32", dequant(ws, "x.a", 2048), tm.get("mtp.head.x.a32", 2048), 2048);
      }
      run_to(S("head.pick"));
      const MtpStepRecord rec = dev.record(0);
      if (inject) {
        ++n_pos;
        const bool agree = int32_t(rec.token) == ref_top.id;
        top_agree[1] += agree;
        const double dm = std::fabs(double(rec.margin) - ref_top.margin());
        margin_diff_max = std::max(margin_diff_max, dm);
        // the logit of the card's proposal against the reference's logit of that token
        st["proposal logit (card vs ref logits[tok])"].add(compare(&rec.logit, &logits[rec.token], 1));
        if (!agree)
          std::printf("  position %d: proposal card %u (margin %.3f, logit %.3f), reference %d (margin %.3f, logit %.3f)\n", p, rec.token, double(rec.margin), double(rec.logit), ref_top.id,
                      double(ref_top.margin()), double(ref_top.l1));
      } else {
        top_agree[0] += int32_t(rec.token) == ref_top.id;
      }
    }
  }
  bool bad = false;
  for (int inject = 1; inject >= 0; --inject) {
    if (inject_only && !inject) continue;
    std::printf("\nfeed parity, %d positions of '%s'%s (act32 reference, taps of docs/TAPS.md):\n", n_pos, seq_name.c_str(), inject ? ", residual injected at the block boundaries" : ", free-running through the block");
    std::printf("  %-44s %10s %10s %10s\n", "tap", "worst max", "worst rms", "mean rms");
    for (auto& kv : stats[inject]) {
      std::printf("  %-44s %10.3g %10.3g %10.3g\n", kv.first.c_str(), kv.second.worst_max, kv.second.worst_rms, kv.second.sum_rms / std::max(kv.second.n, 1));
      if (inject && kv.second.worst_rms > tol) {
        bad = true;
        std::printf("    ^ FAIL (> %.3g)\n", tol);
      }
    }
    for (auto& kv : intstats[inject]) std::printf("  %-44s %d\n", kv.first.c_str(), kv.second);
    std::printf("  proposal agreement with the reference's shortlist argmax: %d / %d\n", top_agree[inject], n_pos);
  }
  std::printf("max |margin(card) - margin(ref)| over the positions (injected run): %.4g\n", margin_diff_max);
  std::printf("feed parity %s\n", bad ? "FAILED" : "ok");
  return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// catch-up mode: the cache cells written by the catch-up pass over m rows against the ones the draft chain (depth 1) writes for the same rows
// ---------------------------------------------------------------------------------------------------------------------------------
int mode_catchup(const std::string& seq_name, int ntok, const std::string& dump_in) {
  const Seq seq = load_seq(seq_name);
  std::vector<PosDump> dumps;
  if (dump_in.empty()) dumps = feed_reference(seq, ntok);
  else {
    std::ifstream f(dump_in, std::ios::binary);
    if (!f) fail("cannot read %s", dump_in.c_str());
    PosDump d;
    while (int(dumps.size()) < ntok && read_dump(f, &d)) dumps.push_back(d);
    if (int(dumps.size()) < ntok) fail("%s holds %zu positions, --tokens %d", dump_in.c_str(), dumps.size(), ntok);
  }
  Dev dev;
  dev.init(nullptr, nullptr, 1024);
  MtpStateConfig sc;
  sc.kv_cells = 1024;
  sc.kv = dev.state->kv_format();
  MtpState state2(*dev.ctx, sc);
  MtpChainConfig cc;
  cc.depth = 1;
  cc.two_stage_head = g_two_stage;
  MtpChain chain(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address());
  for (int p = 0; p < ntok; ++p) {
    dev.set_row(0, p == 0 ? nullptr : dumps[p].h_prev.data(), seq.tok[p]);
    chain.bind(uint32_t(p), dev.h_addr(), dev.e_addr());
    dev.run(chain.recorders());
  }
  const size_t nb = size_t(ntok / 4);
  std::vector<uint16_t> k0 = kv_read_f16(dev.state->kv_k, dev.state->kv_format().k, 0, ntok), v0 = kv_read_f16(dev.state->kv_v, dev.state->kv_format().v, 0, ntok), pl0(nb * 128);
  dev.state->pooled.download(pl0.data(), pl0.size() * 2);
  bool bad = false;
  std::printf("catch-up pass vs draft chain (depth 1), cache cells of %d positions of '%s' (K, V: %zu f16 words each; pooled keys: %zu words):\n", ntok, seq_name.c_str(), k0.size(), pl0.size());
  for (uint32_t m : {1u, 3u, 8u}) {
    std::map<uint32_t, std::unique_ptr<MtpCatchup>> cu;
    for (int p0 = 0; p0 < ntok; p0 += int(m)) {
      const uint32_t r = uint32_t(std::min<int>(int(m), ntok - p0));
      for (uint32_t i = 0; i < r; ++i) dev.set_row(i, p0 + int(i) == 0 ? nullptr : dumps[p0 + i].h_prev.data(), seq.tok[p0 + int(i)]);
      auto& c = cu[r];
      if (!c) c = std::make_unique<MtpCatchup>(*dev.ctx, *dev.pipes, *dev.model, state2, r);
      c->bind(uint32_t(p0), dev.h_addr(), kHStride, dev.e_addr(), kEStride);
      dev.run(c->recorders());
    }
    std::vector<uint16_t> k1 = kv_read_f16(state2.kv_k, state2.kv_format().k, 0, ntok), v1 = kv_read_f16(state2.kv_v, state2.kv_format().v, 0, ntok), pl1(pl0.size());
    state2.pooled.download(pl1.data(), pl1.size() * 2);
    auto count = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, double* maxd) {
      size_t n = 0;
      *maxd = 0;
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
          ++n;
          *maxd = std::max(*maxd, std::fabs(double(kernels::f16_to_f32(a[i])) - double(kernels::f16_to_f32(b[i]))));
        }
      return n;
    };
    double dk, dv, dp;
    const size_t nk = count(k0, k1, &dk), nv = count(v0, v1, &dv), np = count(pl0, pl1, &dp);
    std::printf("  m = %u rows per pass: K differs in %zu words (max |diff| %.3g), V in %zu (%.3g), pooled keys in %zu (%.3g)\n", m, nk, dk, nv, dv, np, dp);
    // the cells must agree up to rounding ties of the activation quantiser: a few words at most, each off by one F16 step of a tie, never a different cell
    if (nk > k0.size() / 50 || nv > v0.size() / 50 || np > pl0.size() / 20) bad = true;
  }
  std::printf("catch-up parity %s\n", bad ? "FAILED" : "ok");
  return bad ? 1 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// hdump / refchain / chain
// ---------------------------------------------------------------------------------------------------------------------------------
int mode_hdump(const std::string& seq_name, int ntok, const std::string& out) {
  const Seq seq = load_seq(seq_name);
  if (size_t(ntok) > seq.tok.size()) ntok = static_cast<int>(seq.tok.size());
  GpuCoreOptions go;
  go.kv_cells = uint32_t((ntok + 64 + 3) / 4 * 4);
  go.parity = false;
  GpuCore core(go);
  std::ofstream f(out, std::ios::binary);
  if (!f) fail("cannot write %s", out.c_str());
  const double t0 = now_s();
  for (int p = 0; p < ntok; ++p) {
    core.step(uint32_t(seq.tok[p]), HeadMode::None);
    DecodeExec& e = core.exec(p >= 2051, HeadMode::None);
    const std::vector<uint8_t> raw = e.ws->read("R2");
    f.write(reinterpret_cast<const char*>(raw.data()), 8192 * 4);
  }
  std::printf("hdump: %d positions of '%s' (%zu prompt tokens) through the plain engine in %.1f s -> %s\n", ntok, seq_name.c_str(), seq.n_prompt, now_s() - t0, out.c_str());
  return 0;
}

struct Anchors {
  std::vector<int> list;   // ascending
  int first() const { return list.front(); }
  int last() const { return list.back(); }
};
// "A0:A1:STEP[,A0:A1:STEP...]"
Anchors parse_anchors(const std::string& s0) {
  const std::string s = s0.empty() ? "74:674:4" : s0;
  Anchors a;
  size_t at = 0;
  while (at < s.size()) {
    size_t e = s.find(',', at);
    if (e == std::string::npos) e = s.size();
    std::vector<long> v = parse_ints(s, at, e);
    if (v.size() != 3 || v[2] < 1) fail("--anchors A0:A1:STEP[,A0:A1:STEP...]");
    for (long x = v[0]; x <= v[1]; x += v[2]) a.list.push_back(int(x));
    at = e + 1;
  }
  std::sort(a.list.begin(), a.list.end());
  a.list.erase(std::unique(a.list.begin(), a.list.end()), a.list.end());
  return a;
}

struct ChainRow {
  int a = 0;
  std::vector<uint32_t> tok, tok2;
  std::vector<float> margin, l1;
};

// the reference side: catch-up over all rows and the chains at the anchors
std::vector<ChainRow> ref_chains(const Seq& seq, const std::vector<float>& H, const Anchors& an, int depth, const std::vector<int32_t>& static_ids) {
  ref::Options ro;
  ro.mode = ref::Mode::Act32;
  auto R = ref::Reference::load(env_str("RUE_MODEL"), env_str("RUE_NGRAM"), ro);
  ref::MtpState mst = R->new_mtp_state();
  std::vector<float> logits(ref::kVocab), hout(8192), zeros(8192, 0.0f);
  auto h_of = [&](int q) -> const float* { return q == 0 ? zeros.data() : &H[size_t(q - 1) * 8192]; };   // h of the row before position q
  std::vector<ChainRow> out;
  std::vector<int32_t> members = static_ids;   // the shortlist: static rows, then (--ring) the tokens seen so far (FIFO of g_ring_slots)
  std::unordered_set<int32_t> member_set(static_ids.begin(), static_ids.end());
  std::deque<int32_t> ring_fifo;
  int observed = 0;
  int filled = 0;   // rows [0, filled) are in the reference's MTP cache
  const double t0 = now_s();
  for (int a : an.list) {
    for (; filled < a; ++filled) R->draft_step(mst, seq.tok[filled], h_of(filled), logits.data(), hout.data(), nullptr);   // catch-up rows
    if (g_ring)
      for (; observed <= a; ++observed)
        if (member_set.insert(seq.tok[observed]).second) {
          members.push_back(seq.tok[observed]);
          ring_fifo.push_back(seq.tok[observed]);
          if (ring_fifo.size() > g_ring_slots) {   // the oldest ring slot is replaced
            const int32_t old = ring_fifo.front();
            ring_fifo.pop_front();
            member_set.erase(old);
            members.erase(std::find(members.begin() + std::ptrdiff_t(static_ids.size()), members.end(), old));
          }
        }
    ref::MtpState cp = mst;   // the chain writes speculative cells into a copy
    ChainRow row;
    row.a = a;
    int32_t tok = seq.tok[a];
    std::vector<float> h(h_of(a), h_of(a) + 8192);
    for (int j = 0; j < depth; ++j) {
      R->draft_step(cp, tok, h.data(), logits.data(), hout.data(), nullptr);
      const MtpTop t = mtp_top_over(logits.data(), members);
      row.tok.push_back(uint32_t(t.id)); row.tok2.push_back(uint32_t(t.id2)); row.margin.push_back(t.margin()); row.l1.push_back(t.l1);
      tok = t.id;
      h.assign(hout.begin(), hout.end());
    }
    // the chain's first step wrote the exact cell of position a: keep it (it equals the catch-up row a)
    R->draft_step(mst, seq.tok[a], h_of(a), logits.data(), hout.data(), nullptr);
    filled = a + 1;
    out.push_back(std::move(row));
    if (out.size() % 20 == 0) std::fprintf(stderr, "refchain: %zu anchors, position %d, %.0f s\n", out.size(), a, now_s() - t0);
  }
  return out;
}

void write_chains(const std::string& path, const std::vector<ChainRow>& v) {
  std::ofstream f(path);
  for (const ChainRow& r : v) {
    f << r.a << '\t' << r.tok.size();
    for (size_t j = 0; j < r.tok.size(); ++j) f << '\t' << r.tok[j] << '\t' << r.tok2[j] << '\t' << strf("%.6f", double(r.margin[j])) << '\t' << strf("%.6f", double(r.l1[j]));
    f << '\n';
  }
}
std::vector<ChainRow> read_chains(const std::string& path) {
  std::vector<ChainRow> v;
  std::ifstream f(path);
  if (!f) fail("cannot read %s", path.c_str());
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    ChainRow r;
    size_t d;
    ss >> r.a >> d;
    for (size_t j = 0; j < d; ++j) {
      uint32_t t, t2;
      float m, l;
      ss >> t >> t2 >> m >> l;
      r.tok.push_back(t); r.tok2.push_back(t2); r.margin.push_back(m); r.l1.push_back(l);
    }
    v.push_back(std::move(r));
  }
  return v;
}

int mode_refchain(const std::string& seq_name, const Anchors& an, int depth, const std::string& hfile, const std::string& out) {
  const Seq seq = load_seq(seq_name);
  size_t n = 0;
  std::vector<float> H = read_floats(hfile, 8192, &n);
  if (size_t(an.last() + depth + 1) > n) fail("h file has %zu positions, anchors need %d", n, an.last() + depth + 1);
  gguf::File weights = gguf::File::open(env_str("RUE_MODEL"));
  MtpModelOptions mo;
  // the static list only (the CPU model of the shortlist head: no device needed)
  std::vector<int32_t> ids;
  {
    std::string p = env_str("RUE_MTP_SHORTLIST");
    if (p.empty()) p = (env_str("RUE_SRC").empty() ? std::string(RUE_MTP_DATA_DIR) : env_str("RUE_SRC") + "/src/engine/data") + "/mtp_static_ids.txt";
    std::ifstream f(p);
    long long v;
    while (f >> v) ids.push_back(int32_t(v));
    if (ids.empty()) fail("cannot read the static shortlist %s", p.c_str());
  }
  std::vector<ChainRow> rows = ref_chains(seq, H, an, depth, ids);
  write_chains(out, rows);
  std::printf("refchain: %zu anchors (%d..%d), depth %d -> %s\n", rows.size(), an.first(), an.last(), depth, out.c_str());
  return 0;
}

struct ChainCfgKey {
  uint32_t depth, first_sparse;
  bool operator<(const ChainCfgKey& o) const { return depth != o.depth ? depth < o.depth : first_sparse < o.first_sparse; }
};

int mode_chain(const std::string& seq_name, const Anchors& an, int depth, const std::string& hfile, const std::string& reffile, uint32_t kv, double min_agree) {
  const Seq seq = load_seq(seq_name);
  size_t n = 0;
  std::vector<float> H;
  std::unique_ptr<GpuCore> core;
  Dev dev;
  if (hfile.empty()) {   // in-process: the plain engine over the sequence gives h
    GpuCoreOptions go;
    go.kv_cells = kv;
    go.parity = false;
    core = std::make_unique<GpuCore>(go);
    const int need = an.last() + depth + 1;
    H.resize(size_t(need) * 8192);
    for (int p = 0; p < need; ++p) {
      core->step(uint32_t(seq.tok[p]), HeadMode::None);
      const std::vector<uint8_t> raw = core->exec(p >= 2051, HeadMode::None).ws->read("R2");
      std::memcpy(&H[size_t(p) * 8192], raw.data(), 8192 * 4);
    }
    n = size_t(need);
    MtpModelOptions mo;
    mo.ring_slots = g_ring_slots;
    dev.init(&core->ctx(), &core->weights_file(), kv, mo);
  } else {
    H = read_floats(hfile, 8192, &n);
    MtpModelOptions mo;
    mo.ring_slots = g_ring_slots;
    dev.init(nullptr, nullptr, kv, mo);
  }
  if (size_t(an.last() + depth + 1) > n) fail("h has %zu positions, anchors need %d", n, an.last() + depth + 1);
  std::vector<ChainRow> ref_rows;
  if (reffile.empty()) ref_rows = ref_chains(seq, H, an, depth, dev.model->static_ids());
  else ref_rows = read_chains(reffile);
  // the card
  std::vector<float> zeros(8192, 0.0f);
  auto h_of = [&](int q) -> const float* { return q == 0 ? zeros.data() : &H[size_t(q - 1) * 8192]; };
  std::map<uint32_t, std::unique_ptr<MtpCatchup>> catchups;
  std::map<ChainCfgKey, std::unique_ptr<MtpChain>> chains;
  int filled = 0, observed = 0, ring_props = 0;
  if (g_ring) dev.model->reset_ring();
  std::vector<ChainRow> card;
  double catch_us = 0, chain_us = 0;
  for (const ChainRow& rr : ref_rows) {
    const int a = rr.a;
    // catch-up: rows [filled, a) in chunks of up to 8
    std::vector<const vk::Recorder*> pending;   // --one-submit: the catch-up of this anchor joins the chain's submit
    while (filled < a) {
      const uint32_t m = uint32_t(std::min(8, a - filled));
      const bool join = g_one_submit && a - filled <= 6;
      for (uint32_t r = 0; r < m; ++r) dev.set_row(r, h_of(filled + int(r)) == zeros.data() ? nullptr : h_of(filled + int(r)), seq.tok[filled + int(r)]);
      auto& cu = catchups[m];
      if (!cu) cu = std::make_unique<MtpCatchup>(*dev.ctx, *dev.pipes, *dev.model, *dev.state, m);
      cu->bind(uint32_t(filled), dev.h_addr(), kHStride, dev.e_addr(), kEStride);
      if (join) {
        for (const vk::Recorder* r : cu->recorders()) pending.push_back(r);
      } else {
        catch_us += dev.run(cu->recorders());
      }
      filled += int(m);
    }
    const uint32_t d = uint32_t(rr.tok.size());
    const uint32_t fs = a >= 2051 ? 0u : (a + int(d) > 2051 ? uint32_t(2051 - a) : 0xFFFFFFFFu);
    auto& ch = chains[ChainCfgKey{d, fs}];
    if (!ch) {
      MtpChainConfig cc;
      cc.depth = d;
      cc.first_sparse = fs;
      cc.two_stage_head = g_two_stage;
      ch = std::make_unique<MtpChain>(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address());
    }
    if (g_ring)
      for (; observed <= a; ++observed) dev.model->observe(uint32_t(seq.tok[observed]));
    const uint32_t crow = g_one_submit ? 7u : 0u;
    dev.set_row(crow, h_of(a) == zeros.data() ? nullptr : h_of(a), seq.tok[a]);
    ch->bind(uint32_t(a), dev.h_addr(crow), dev.e_addr(crow));
    {
      for (const vk::Recorder* r : ch->recorders()) pending.push_back(r);
      chain_us += dev.run(pending);
    }
    ChainRow row;
    row.a = a;
    for (uint32_t j = 0; j < d; ++j) {
      const MtpStepRecord r = dev.record(j);
      row.tok.push_back(r.token); row.tok2.push_back(r.token2); row.margin.push_back(r.margin); row.l1.push_back(r.logit);
      ring_props += r.slot >= dev.model->static_rows();
    }
    card.push_back(std::move(row));
    filled = a + 1;
  }
  // ---- compare ----
  std::printf("chain parity, '%s': %zu anchors (%d..%d), depth %d; card catch-up + chain wall %.1f ms total\n", seq_name.c_str(), card.size(), an.first(), an.last(), depth,
              (catch_us + chain_us) / 1e3);
  std::vector<int> same(depth, 0), cond(depth, 0), tot(depth, 0), nd(depth, 0);
  std::vector<double> dmj(depth, 0.0), dmjmax(depth, 0.0), dlj(depth, 0.0), dljmax(depth, 0.0);
  double dm_sum = 0, dm_max = 0;
  long dm_n = 0;
  std::vector<std::string> diffs;
  for (size_t i = 0; i < card.size(); ++i) {
    bool all = true;
    for (int j = 0; j < depth && j < int(card[i].tok.size()); ++j) {
      ++tot[j];
      const bool eq = card[i].tok[j] == ref_rows[i].tok[j];
      same[j] += eq;
      if (all && eq) ++cond[j];
      if (eq) {
        const double dm = std::fabs(double(card[i].margin[j]) - double(ref_rows[i].margin[j]));
        dm_sum += dm; dm_max = std::max(dm_max, dm); ++dm_n;
        if (all) {   // the chain is on the same tokens up to here: the difference is arithmetic only
          const double dl = std::fabs(double(card[i].l1[j]) - double(ref_rows[i].l1[j]));
          ++nd[j]; dmj[j] += dm; dmjmax[j] = std::max(dmjmax[j], dm); dlj[j] += dl; dljmax[j] = std::max(dljmax[j], dl);
        }
      } else if (all && diffs.size() < 40) {
        diffs.push_back(strf("   anchor %d depth %d: ref token %u (margin %.4f, logit %.3f, second %u)   card token %u (margin %.4f, logit %.3f, second %u)", card[i].a, j + 1, ref_rows[i].tok[j],
                             double(ref_rows[i].margin[j]), double(ref_rows[i].l1[j]), ref_rows[i].tok2[j], card[i].tok[j], double(card[i].margin[j]), double(card[i].l1[j]), card[i].tok2[j]));
      }
      all &= eq;
    }
  }
  bool ok = true;
  for (int j = 0; j < depth; ++j) {
    std::printf("  depth %d: same token in %d / %d anchors (%.2f %%); same token with all earlier depths equal: %d\n", j + 1, same[j], tot[j], 100.0 * same[j] / std::max(tot[j], 1), cond[j]);
    if (j == 0 && 100.0 * same[j] / std::max(tot[j], 1) < min_agree) ok = false;
  }
  if (g_ring) std::printf("  recent ring: %u rows in use at the end, %d proposals of the card came from ring rows\n", dev.model->ring_used(), ring_props);
  for (int j = 0; j < depth; ++j)
    std::printf("  depth %d, chains still on the reference's tokens (%d): |margin card - ref| mean %.4g max %.4g, |logit1 card - ref| mean %.4g max %.4g\n", j + 1, nd[j], nd[j] ? dmj[j] / nd[j] : 0.0, dmjmax[j],
                nd[j] ? dlj[j] / nd[j] : 0.0, dljmax[j]);
  std::printf("  margin differences on agreeing steps: mean %.4g, max %.4g (n = %ld)\n", dm_n ? dm_sum / dm_n : 0.0, dm_max, dm_n);
  std::printf("  first disagreements (each is where the chains first differ):\n");
  for (const std::string& s : diffs) std::printf("%s\n", s.c_str());
  double max_diff_margin = 0;
  int near_ties = 0;
  for (size_t i = 0; i < card.size(); ++i) {
    bool all = true;
    for (int j = 0; j < depth && all; ++j)
      if (card[i].tok[j] != ref_rows[i].tok[j]) {
        all = false;
        const double mm = std::max(double(ref_rows[i].margin[j]), double(card[i].margin[j]));
        max_diff_margin = std::max(max_diff_margin, mm);
        near_ties += mm < 0.5;
      }
  }
  std::printf("  first disagreements: %zu chains, largest margin among them (max of the two sides) %.4g, with both margins < 0.5: %d\n",
              size_t(std::count_if(card.begin(), card.end(), [&](const ChainRow& r) { return r.tok != ref_rows[&r - card.data()].tok; })), max_diff_margin, near_ties);
  std::printf("chain parity %s\n", ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------------------------------------------------------------
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

int mode_bench(const std::string& seq_name, const std::string& hfile, uint32_t kv) {
  Dev dev;
  dev.init(nullptr, nullptr, kv);
  const Seq seq = load_seq(seq_name);
  std::vector<float> H;
  size_t nh = 0;
  const bool real = !hfile.empty();
  if (real) H = read_floats(hfile, 8192, &nh);
  else {   // synthetic h (no real data: the indexer plan is not timed, its selection needs finite scores)
    nh = 4096;
    H.resize(nh * 8192);
    uint64_t x = 88172645463325252ull;
    for (float& v : H) {
      x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      v = float((double(x >> 11) / 9007199254740992.0 - 0.5) * 2.0);
    }
  }
  std::vector<float> zeros(8192, 0.0f);
  auto h_of = [&](size_t q) -> const float* { return q == 0 ? nullptr : &H[(q - 1) * 8192]; };
  auto warm = [&](uint32_t upto) {   // catch-up rows [0, upto) on real data
    MtpCatchup cu(*dev.ctx, *dev.pipes, *dev.model, *dev.state, 8);
    for (uint32_t p = 0; p < upto; p += 8) {
      for (uint32_t r = 0; r < 8; ++r) dev.set_row(r, h_of(p + r), seq.tok[(p + r) % seq.tok.size()]);
      cu.bind(p, dev.h_addr(), kHStride, dev.e_addr(), kEStride);
      dev.run(cu.recorders());
    }
  };
  // the card's clocks follow the load: a short job starts at the lowest memory clock (96 MHz) and every number measured there is 1.5-2x too high. Keep a
  // depth-3 chain running for `ms` milliseconds before each table (the same work as the measurement).
  auto warm_gpu = [&](double ms) {
    MtpChainConfig wc;
    wc.depth = 3;
    MtpChain wch(*dev.ctx, *dev.pipes, *dev.model, *dev.state, wc, dev.res->address());
    wch.bind(600, dev.h_addr(), dev.e_addr());
    const double t0 = now_s();
    while ((now_s() - t0) * 1e3 < ms) dev.run(wch.recorders());
  };
  std::printf("MTP drafter cost, RX 7900 XT (gpu = timestamps around the command buffer; wall = host submit to fence, busy-poll), %s data\n", real ? "real" : "synthetic");
  const uint32_t pos0 = 600;
  warm(pos0);
  warm_gpu(1500);
  // the chain inputs: row pos0 (h of the row before, its token)
  dev.set_row(0, h_of(pos0), seq.tok[pos0]);
  for (uint32_t r = 1; r < 8; ++r) dev.set_row(r, h_of(pos0 + r), seq.tok[pos0 + r]);
  // The trunk's window between two chains streams gigabytes through the infinity cache (80 MB), so a chain in a real round starts COLD: its first step reads
  // every weight from VRAM; the steps behind it find the 46 MB of the block (and, with the two-stage head, the 27 MB "pre" array) in the cache. Both are measured:
  // cold = a 512 MB read before every run (not timed), warm = the chain back to back with itself.
  // the flush READS 512 MB (the streaming-read roofline kernel): the trunk's window mostly reads (weights) and writes little, so the lines left in the cache are clean;
  // a fill (writes) would leave dirty lines whose write-back competes with the chain's first reads (measured: head_pre 99 us instead of 42 us after a fill)
  vk::Arena::Options fo;
  fo.bytes = (512ull << 20) + (4ull << 20);
  fo.kind = vk::Arena::Kind::Device;
  fo.prefer_mapped = false;
  fo.name = "flush";
  vk::Arena flush(*dev.ctx, fo);
  vk::Allocation fsrc = flush.alloc(512ull << 20), fdst = flush.alloc(1ull << 20);
  flush.fill_zero(0, flush.capacity());
  vk::PipelineDesc fd;
  fd.shader = "stream_read_vec2";
  fd.spec.set(0, 1024);
  fd.spec.set(1, 1);
  fd.spec.set(2, 2);
  fd.spec.set(3, 0);
  fd.subgroup = 32;
  const vk::Pipeline& fpipe = dev.pipes->get(fd);
  vk::Recorder frec(*dev.ctx);
  {
    struct { uint64_t src, dst; } fpc{fsrc.address, fdst.address};
    frec.begin();
    frec.dispatch(fpipe, fpc, uint32_t((512ull << 20) / (1024ull * 2 * 8)));
    frec.end();
  }
  auto do_flush = [&]() { dev.run({&frec}); };
  std::printf("\n%-40s %9s %9s %9s %9s\n", "draft chain, one submit", "wall us", "gpu us", "bind us", "us/step");
  double tprev = 0, t1 = 0;
  for (int cold = 1; cold >= 0; --cold)
  for (int variant = 0; variant < 2; ++variant) {
    if (!cold && variant == 1) continue;
    tprev = 0;
    for (uint32_t d = 1; d <= 4; ++d) {
      warm_gpu(250);
      MtpChainConfig cc;
      cc.depth = d;
      cc.two_stage_head = variant == 0;
      MtpChain ch(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address(), false, vk::ProfileMode::Frame);
      std::vector<double> wall, gpu, bind;
      for (int it = 0; it < 60; ++it) {
        if (cold) do_flush();
        const double a = now_s();
        ch.bind(pos0, dev.h_addr(), dev.e_addr());
        const double b = now_s();
        wall.push_back(dev.run(ch.recorders()));
        gpu.push_back(ch.exec().gpu_us());
        bind.push_back((b - a) * 1e6);
      }
      const double w = median(wall), g = median(gpu);
      if (d == 1) t1 = g;
      std::printf("depth %u, %-11s head, %-4s            %9.1f %9.1f %9.1f %9.1f   (marginal step %.1f)\n", d, variant == 0 ? "pre+rescore" : "head_exact", cold ? "cold" : "warm", w, g, median(bind), g / d,
                  d == 1 ? g : g - tprev);
      tprev = g;
    }
  }
  (void)t1;
  std::printf("\n%-34s %9s %9s %9s\n", "catch-up pass", "wall us", "gpu us", "us/row");
  for (int cold = 1; cold >= 0; --cold)
  for (uint32_t m : {1u, 2u, 4u, 8u}) {
    warm_gpu(250);
    MtpCatchup cu(*dev.ctx, *dev.pipes, *dev.model, *dev.state, m, false, vk::ProfileMode::Frame);
    std::vector<double> wall, gpu;
    for (int it = 0; it < 60; ++it) {
      if (cold) do_flush();
      cu.bind(pos0, dev.h_addr(), kHStride, dev.e_addr(), kEStride);
      wall.push_back(dev.run(cu.recorders()));
      gpu.push_back(cu.exec().gpu_us());
    }
    std::printf("m = %u rows, %-4s                  %9.1f %9.1f %9.1f\n", m, cold ? "cold" : "warm", median(wall), median(gpu), median(gpu) / m);
  }
  // ---- stage-group profile of a depth-3 chain and of a 4-row catch-up (a timestamp before every stage: the pipeline drains between stages) ----
  {
    MtpChainConfig cc;
    cc.depth = 3;
    cc.two_stage_head = g_two_stage;
    MtpChain ch(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address(), false, vk::ProfileMode::Stages);
    std::vector<PlanExecutor::GroupRow> rows;
    std::map<std::string, double> per_stage;
    double best_total = 1e30;
    warm_gpu(500);
    for (int it = 0; it < 30; ++it) {
      ch.bind(pos0, dev.h_addr(), dev.e_addr());
      dev.run(ch.recorders());
      std::map<std::string, double> ps;
      auto g = ch.exec().profile_groups(&ps);
      double t = 0;
      for (auto& r : g) t += r.total_us;
      if (t < best_total) { best_total = t; rows = g; per_stage = ps; }
    }
    std::printf("\nstage-group profile, depth-3 chain, %zu stages, a timestamp before every stage (sum %.1f us; per step %.1f us):\n", ch.plan().plan.stages().size(), best_total, best_total / 3);
    std::printf("  %-14s %7s %10s %12s %10s\n", "group", "count", "total us", "us per step", "us/stage");
    for (auto& r : rows) std::printf("  %-14s %7u %10.1f %12.1f %10.2f\n", r.group.c_str(), r.count, r.total_us, r.total_us / 3, r.count ? r.total_us / r.count : 0.0);
    std::printf("  stages of step 1 (us, in order):");
    for (const PlanStage& st : ch.plan().plan.stages())
      if (st.name.rfind("S1.", 0) == 0) std::printf(" %s=%.1f", st.name.c_str() + 3, per_stage[st.name]);
    std::printf("\n");
  }
  {   // cold: a 512 MB fill before the run: step 0 reads every weight from VRAM, step 1 finds them in the infinity cache
    MtpChainConfig cc;
    cc.depth = 2;
    cc.two_stage_head = g_two_stage;
    MtpChain ch(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address(), false, vk::ProfileMode::Stages);
    std::map<std::string, double> per_stage, best;
    double best_total = 1e30;
    warm_gpu(500);
    for (int it = 0; it < 30; ++it) {
      do_flush();
      ch.bind(pos0, dev.h_addr(), dev.e_addr());
      dev.run(ch.recorders());
      std::map<std::string, double> ps;
      auto g = ch.exec().profile_groups(&ps);
      double t = 0;
      for (auto& r : g) t += r.total_us;
      if (t < best_total) { best_total = t; best = ps; }
    }
    std::printf("\ncold depth-2 chain, stage times (us), step 0 cold / step 1 warm (sum %.1f us):\n", best_total);
    for (const PlanStage& st : ch.plan().plan.stages())
      if (st.name.rfind("S0.", 0) == 0) std::printf("  %-18s %7.1f %7.1f\n", st.name.c_str() + 3, best[st.name], best["S1." + st.name.substr(3)]);
  }
  {
    MtpCatchup cu(*dev.ctx, *dev.pipes, *dev.model, *dev.state, 4, false, vk::ProfileMode::Stages);
    std::vector<PlanExecutor::GroupRow> rows;
    double best_total = 1e30;
    warm_gpu(500);
    for (int it = 0; it < 30; ++it) {
      cu.bind(pos0, dev.h_addr(), kHStride, dev.e_addr(), kEStride);
      dev.run(cu.recorders());
      auto g = cu.exec().profile_groups();
      double t = 0;
      for (auto& r : g) t += r.total_us;
      if (t < best_total) { best_total = t; rows = g; }
    }
    std::printf("\nstage-group profile, 4-row catch-up (%zu stages, sum %.1f us):\n", cu.plan().plan.stages().size(), best_total);
    for (auto& r : rows) std::printf("  %-14s %7u %10.1f\n", r.group.c_str(), r.count, r.total_us);
  }
  std::printf("\nmodel arrays: blk.40 %.1f MiB, shortlist %.1f MiB (%u static rows), state %.1f MiB (%u cells)\n", dev.model->weight_bytes() / 1048576.0,
              dev.model->shortlist_bytes() / 1048576.0, dev.model->static_rows(), dev.state->device_bytes() / 1048576.0, dev.state->cells());
  // ---- the indexer plan (real data only): positions >= 2,051 ----
  if (real && nh > 2110) {
    warm(2096);
    warm_gpu(500);
    const uint32_t p2 = 2100;
    for (uint32_t r = 0; r < 4; ++r) dev.set_row(r, h_of(p2 + r), seq.tok[p2 + r]);
    for (uint32_t d : {1u, 3u}) {
      MtpChainConfig cc;
      cc.depth = d;
      cc.first_sparse = 0;
      cc.two_stage_head = g_two_stage;
      MtpChain ch(*dev.ctx, *dev.pipes, *dev.model, *dev.state, cc, dev.res->address(), false, vk::ProfileMode::Frame);
      std::vector<double> wall, gpu;
      for (int it = 0; it < 40; ++it) {
        ch.bind(p2, dev.h_addr(), dev.e_addr());
        wall.push_back(dev.run(ch.recorders()));
        gpu.push_back(ch.exec().gpu_us());
      }
      std::printf("depth %u, indexer plan (pos %u, %u cells)   wall %.1f  gpu %.1f us\n", d, p2, p2 + 1, median(wall), median(gpu));
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    std::string mode = "feed", seq = "code", hfile, reffile, out, anchors;
    int ntok = 24, depth = 4;
    uint32_t kv = 4096;
    double tol = 0.05, min_agree = 90.0;
    bool inject_only = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--mode") mode = val();
      else if (a == "--seq") seq = val();
      else if (a == "--tokens") ntok = std::atoi(val().c_str());
      else if (a == "--anchors") anchors = val();
      else if (a == "--depth") depth = std::atoi(val().c_str());
      else if (a == "--h") hfile = val();
      else if (a == "--ref") reffile = val();
      else if (a == "--out") out = val();
      else if (a == "--kv") kv = uint32_t(std::atoi(val().c_str()));
      else if (a == "--tol") tol = std::atof(val().c_str());
      else if (a == "--min-agree") min_agree = std::atof(val().c_str());
      else if (a == "--inject-only") inject_only = true;
      else if (a == "--head") g_two_stage = val() != "exact";
      else if (a == "--ring") g_ring = true;
      else if (a == "--one-submit") g_one_submit = true;
      else if (a == "--ring-slots") g_ring_slots = uint32_t(std::atoi(val().c_str()));
      else fail("usage: rue-mtpparity --mode feed|feeddump|catchup|hdump|refchain|chain|bench [--seq code|think|FILE] [--tokens N] [--anchors A0:A1:STEP] [--depth D] [--h FILE] [--ref FILE] [--out FILE] [--kv CELLS] [--tol X]");
    }
    if (mode == "feed") return mode_feed(seq, ntok, inject_only, tol, hfile);
    if (mode == "catchup") return mode_catchup(seq, ntok, hfile);
    if (mode == "feeddump") {
      const Seq sq = load_seq(seq);
      std::vector<PosDump> d = feed_reference(sq, ntok);
      std::ofstream f(out, std::ios::binary);
      for (const PosDump& x : d) write_dump(f, x);
      std::printf("feeddump: %zu positions of '%s' -> %s\n", d.size(), seq.c_str(), out.c_str());
      return 0;
    }
    if (mode == "hdump") return mode_hdump(seq, ntok, out);
    if (mode == "refchain") return mode_refchain(seq, parse_anchors(anchors), depth, hfile, out);
    if (mode == "chain") return mode_chain(seq, parse_anchors(anchors), depth, hfile, reffile, kv, min_agree);
    if (mode == "bench") return mode_bench(seq, hfile, kv);
    fail("unknown --mode %s", mode.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-mtpparity: %s\n", e.what());
    return 1;
  }
}
