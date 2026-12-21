#include "nc/nc_core.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cmath>
#include <cstring>
#include <fstream>
#include <thread>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "kernels/kernel.hpp"
#include "nc/nc_hostmoe.hpp"
#include "ref/ggml_math.hpp"
#include "ref/nc_ops.hpp"
#include "ref/threads.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"
#include "vk/recorder.hpp"

namespace rue::nc {

namespace gm = ref::gm;
using ref::nc::Config;

long process_rss_mib() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line))
    if (line.rfind("VmRSS:", 0) == 0) return std::stol(line.substr(6)) / 1024;
  return -1;
}

NcCoreOptions NcCoreOptions::from_env(const std::string& model, int n_ctx) {
  NcCoreOptions o;
  o.model = model;
  o.n_ctx = n_ctx;
  o.cache_mib = env_long("RUE_M5N_CACHE_MIB", -1);
  o.host_mib = env_long("RUE_M5N_HOST_MIB", -1);
  o.experts.policy = env_str("RUE_M5N_POLICY", "static");
  o.experts.fill = env_str("RUE_M5N_FILL", "async");
  o.experts.rank_file = env_str("RUE_M5N_RANK");
  o.experts.fill_max = env_long("RUE_M5N_FILL_MAX", -1);
  o.hostmoe = env_long("RUE_M5N_HOSTMOE", 1) != 0;
  // defaults = the measured best on the RX 7900 XT (12-18: static + host workers + one submit + prefill 2048, 75 tok/s at 4K);
  // one submit stays off by default when policy lru fills outside the copy queue (fill before / after cannot run inside a token)
  o.onesub = env_long("RUE_M5N_ONESUB", (o.experts.policy == "lru" && o.experts.fill != "async") ? 0 : 1) != 0;
  o.prefill = static_cast<int>(env_long("RUE_M5N_PREFILL", 2048));
  // reseed after a batched prompt: off by default (12-18, decode tok/s at 512 / 4K, 3x interleaved: static 69.5 / 71.5
  // without, 63.1 / 62.1 with; lru 71.2 / 66.9 without, 64.4 / 58.6 with; the prompt's counts are a worse guess than the
  // rank, and the copies cost ~0.4 s per prompt)
  o.reseed = env_long("RUE_M5N_RESEED", 0) != 0;
  // state checkpoints (research/m5n/CACHE.md): 8 slots of 30.2 MiB in host memory = 242 MiB, no VRAM
  o.ckpt_slots = static_cast<int>(std::clamp(env_long("RUE_M5N_CKPT", 8), 0L, 64L));
  o.ckpt_vram = env_long("RUE_M5N_CKPT_VRAM", 0) != 0;
  o.verbose = env_flag("RUE_M5N_VERBOSE");
  return o;
}

namespace {

constexpr size_t al256(size_t x) { return (x + 255) / 256 * 256; }

struct Buf {
  vk::Arena* a = nullptr;
  size_t off = 0;
  uint64_t addr = 0;
  size_t bytes = 0;
  uint8_t* host() const { return a->host(off); }
};

// bump allocation over arenas of one kind (a new arena when the current one is full)
class Mem {
 public:
  Mem(vk::Context& c, vk::Arena::Kind k, bool mapped, std::string name, size_t chunk) : c_(c), k_(k), mapped_(mapped), name_(std::move(name)), chunk_(chunk) {}
  Buf alloc(size_t bytes, size_t align = 256) {
    bytes = std::max<size_t>(bytes, 4);
    if (arenas_.empty() || (arenas_.back()->used() + align - 1) / align * align + bytes > arenas_.back()->capacity()) {
      vk::Arena::Options o;
      o.bytes = std::min<size_t>(std::max(chunk_, al256(bytes) + 256), vk::kMaxArenaBytes);
      o.kind = k_;
      o.prefer_mapped = mapped_;
      o.name = strf("%s%zu", name_.c_str(), arenas_.size());
      arenas_.push_back(std::make_unique<vk::Arena>(c_, o));
      total_ += o.bytes;
    }
    vk::Allocation al = arenas_.back()->alloc(bytes, align);
    return Buf{arenas_.back().get(), al.offset, al.address, bytes};
  }
  Buf upload(const void* p, size_t bytes) {
    Buf b = alloc(bytes);
    b.a->upload(b.off, p, bytes);
    return b;
  }
  size_t total() const { return total_; }

 private:
  vk::Context& c_;
  vk::Arena::Kind k_;
  bool mapped_;
  std::string name_;
  size_t chunk_;
  size_t total_ = 0;
  std::vector<std::unique_ptr<vk::Arena>> arenas_;
};

struct Mat {
  Buf w;
  uint32_t rows = 0, K = 0, row_bytes = 0;
};

// act32 activations of n values: q bytes at base, d floats at base + al256(n), s ints at d + al256(n / 8) (nc_mv_k OUT_A32 layout)
struct A32 {
  uint64_t q = 0, d = 0, s = 0;
  static size_t bytes(size_t n) { return al256(n) + al256(n / 8) + al256(n / 4); }
  static A32 at(uint64_t base, size_t n) { return A32{base, base + al256(n), base + al256(n) + al256(n / 8)}; }
};

// act32 of several COLUMNS (prefill), as nc_mv_k reads them: column c at q + c * cq, d + c * cd, s + c * cs (bytes)
struct Cols {
  uint64_t q = 0, d = 0, s = 0;
  uint32_t cq = 0, cd = 0, cs = 0;
  A32 col(uint32_t c) const { return A32{q + uint64_t(c) * cq, d + uint64_t(c) * cd, s + uint64_t(c) * cs}; }
  // planar (nc_hc_read, nc_lnorm, nc_gdp_delta, nc_attn_merge write it): q [cols][n] bytes, d [cols][n / 32] floats, s [cols][n / 16] ints
  static size_t planar_bytes(size_t cols, size_t n) { return al256(cols * n) + al256(cols * n / 8) + al256(cols * n / 4); }
  static Cols planar(uint64_t base, size_t cols, uint32_t n) {
    const uint64_t d = base + al256(cols * n), s = d + al256(cols * n / 8);
    return Cols{base, d, s, n, n / 8, n / 4};
  }
  // one A32 block per column (nc_mv_k OUT_A32 with ystride = A32::bytes(n))
  static Cols blocks(uint64_t base, uint32_t n) {
    const A32 a = A32::at(base, n);
    const uint32_t st = static_cast<uint32_t>(A32::bytes(n));
    return Cols{a.q, a.d, a.s, st, st, st};
  }
};

// push constants (mirrors of the shaders' blocks; the kernel definitions in src/kernels/defs assert the same sizes)
struct PcN {
  uint64_t xq, xd, xs, w, y, rout, rin, mix, wgt, xadd;
  uint32_t rows, nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs, sn, rcs;
  float rl, rli;
  uint32_t pad;
};
static_assert(sizeof(PcN) == 136);
struct PcH {
  uint64_t R, rw, gamma, x, xq, xd, xs;
  float eps;
  uint32_t rcs, n, pad;
};
static_assert(sizeof(PcH) == 72);
struct PcR {
  uint64_t x, w, logits, bias, table, mail, ctr, dbg;
  uint32_t nunits, row_bytes, rows;
  float scale;
};
static_assert(sizeof(PcR) == 80);
struct PcU {
  uint64_t pool, host, mail, aq, ad, oq, od, os, hstat;
  uint32_t slot_bytes, host_stride, mode, pad;
  uint64_t hdir, pdir;
};
static_assert(sizeof(PcU) == 104);
struct PcD {
  uint64_t pool, host, mail, hq, hd, hp, hstat, yout;
  uint32_t slot_bytes, host_stride, down_off, pad;
  uint64_t hdir, pdir;
};
static_assert(sizeof(PcD) == 96);
struct PcG {
  uint64_t ring, z, ba, convw, ssm_a, dtb, nrm, state, sout, oq, od, os, ofl, oraw, store, replay, dbg, ctrl;
  uint32_t pos0, ring_len, ring_stride, z_stride, ba_stride, n_replay, flags;
  float decay_min, l2_eps, rms_eps;
};
static_assert(sizeof(PcG) == 184);
struct PcS {
  uint64_t iq, iw, ikraw, kraw, vraw, lnw, ikc, kc, vc, score;
  uint32_t pos0, score_stride, ik_row_bytes, kv_row_bytes, cols, cells_per_wg, do_score, pad0;
  float wscale, eps, one, zero;
};
static_assert(sizeof(PcS) == 128);
struct PcSel {
  uint64_t score, out, info;
  uint32_t pos0, score_stride, out_stride, mode;
};
struct PcP {
  uint64_t q, kc, vc, sel, part;
  uint32_t pos0, row_bytes, mode, chunk_len, nsel, sel_stride;
  float scale, one;
};
struct PcM {
  uint64_t part, out, oq, od, os;
  uint32_t nchunks;
  float one;
};
struct PcL {
  uint64_t x, gamma, beta, y, xq, xd, xs;
  float eps;
  uint32_t n;
};
struct PcA {
  uint64_t logits, out;
  uint32_t n, pad;
};

struct Layer {
  int block = 0;
  bool gdp = false, moe = false, dense = false, ffn = false;
  int moe_idx = -1;
  int gdp_idx = -1;   // index among the GDP layers (window replay stores)
  Buf attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
  Mat qkv, gba, wo;                            // GDP: wq|wk|wv, wg|ssm_beta|ssm_alpha
  Buf conv_w, ssm_a, dt_b, ssm_norm, ring, state;
  Mat wq, kvi, idx_q_b;                        // MQA: wk|wv|indexer k|indexer proj
  Buf idx_q_norm, idx_q_norm_b, idx_k_lnw, kc, vc, ikc;
  Buf ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
  Mat ffn_up, ffn_down;
  Buf hc_moe_read, pre_exp_norm, gate_inp, exp_probs_b, routed_norm, ctr;
  uint32_t gate_type = 1, gate_row_bytes = 0;
  Mat latent_down, latent_up, up_sh, down_sh;
};

constexpr uint32_t E = 3072, NS = 3, KVI_ROWS = 256 + 256 + 128 + 4;
// RING: slots of a GDP layer's raw-projection ring (slot = position mod RING). The conv needs the 3 positions before a column; 16 slots
// leave room for a verify window of up to kMaxWindow columns whose rejected columns must not overwrite the history of the next one.
constexpr uint32_t GDP_CH = 16896, GBA_ROWS = 1536 + 72 + 24, RING = 16, CONV_HIST = 3;
constexpr uint32_t STORE_COL = 13920;   // nc_gdp_delta replay store floats per column (9216 khat + 4608 v + 72 beta + 24 e)
constexpr uint32_t ATTN_L = 64, MAX_CHUNKS = 32;
// Context: the MQA caches (K, V 512 B + indexer key 256 B per cell and MQA layer) are allocated for n_ctx cells. The attention
// itself is bounded (2048 selected cells once pos + 1 > 2048); the indexer scores and nc_idx_select grow with the position.
// kMaxCtx is what the buffers and the kernels' 32-bit offsets are checked for (nc.cpp caps the served context lower).
constexpr uint32_t kMaxCtx = 262144;
// Prefill indexer scores: P_score holds a SLAB of columns (score rows of n_ctx floats); a batch scores and selects slab by slab.
constexpr size_t kScoreSlabBytes = 128ull << 20;
// MQA partials of a column group (prefill batch, verify window) in ONE nc_attn_part dispatch (mode 3, grid MAX_CHUNKS x columns).
// With one dispatch per column (no barrier between them) this card (RX 7900 XT, RADV) sporadically produced wrong partials:
// 4 lanes (16-19 of a wave) of one head's VKQ accumulator, ~1 prefill in 6-12. One dispatch per group makes it ~15x rarer,
// not gone (research/m5n/SPEC.md "Identity"). RUE_M5N_PART1=0 restores the per-column dispatches (debug only).
static bool part1_on() {
  static const bool on = env_long("RUE_M5N_PART1", 1) != 0;
  return on;
}

}  // namespace

struct NcCore::Impl {
  NcCoreOptions o;
  gguf::File file;
  Config cfg;
  std::unique_ptr<vk::Context> ctx;
  std::unique_ptr<vk::PipelineCache> pipes;
  std::unique_ptr<Mem> wmem, smem, hmem;   // weights + state (device), scratch (device), host-visible
  std::vector<Layer> L;
  std::vector<int> moe_blocks;
  int n_gdp = 0;
  Mat head;
  Buf output_norm, hc_head_read;
  const gguf::Tensor* tok_embd = nullptr;
  std::unique_ptr<ExpertStore> experts;
  int fd = -1;
  int n_pos = 0;
  int n_ctx = 0;
  // scratch
  Buf streams, emb_stage, xr_f, xa_f, xr_a, xa_a, xf_a, xh_a, lat_a, ln_a, q, raw, iq, lq_a, zba, go_a, at_a, at_f, part, score, sel, info;
  Buf hp, hstat, jstat, seqw;   // hostmoe: partials f32 [10][768], status word, the job's private mail, serial word (host memory)
  std::unique_ptr<Mem> mmem;    // onesub: mail memory (vk::Arena::Kind::Mail)
  std::vector<VkEvent> evs;     // onesub: one host-set event per MoE layer
  uint32_t tok_serial = 0;      // onesub: serial of the token in flight (mail word 63)
  std::unique_ptr<nc::hostmoe::HostExpertWorkers> workers;
  uint32_t seq_n = 0;
  Buf hid_a, shid_a, sh, logits, rlogits, moe_oq, moe_od, moe_os, yout3, ones, zeros, mails, result, logits_host;
  // pipelines
  const vk::Pipeline *p_mv = nullptr, *p_mv_relu2_a32 = nullptr, *p_mv_a32 = nullptr, *p_mv_hcw = nullptr, *p_hc = nullptr;
  const vk::Pipeline *p_router_f32 = nullptr, *p_router_bf16 = nullptr, *p_up = nullptr, *p_down = nullptr, *p_gdp = nullptr;
  const vk::Pipeline *p_score = nullptr, *p_select = nullptr, *p_part = nullptr, *p_merge = nullptr, *p_lnorm = nullptr, *p_argmax = nullptr;
  std::unique_ptr<vk::Recorder> rec[2];
  std::unique_ptr<vk::Submitter> sub;
  int rec_i = 0;
  std::vector<ExpertCopy> copies;
  // prefill (RUE_M5N_PREFILL = batch size pb): per-column scratch, allocated before the ExpertStore takes the rest of VRAM
  uint32_t pb = 0;
  Buf P_streams, P_emb, P_xf32, P_xa, P_xr, P_xff, P_lat, P_rlog, P_ctr, P_mails, P_gmails, P_ring, P_zba, P_go, P_q, P_raw, P_lq, P_iq,
      P_score, P_sel, P_info, P_part, P_at, P_hid, P_shid, P_sh, P_hq, P_yp, P_yout, P_ln, P_xrf;
  static constexpr uint32_t kPartCols = 32;   // columns whose attention partials are in flight at once
  uint32_t psc = 0;   // P_score slab: columns scored and selected at once (pb up to 16K context, fewer beyond: kScoreSlabBytes)
  uint32_t dbg_slab_c0 = 0, dbg_slab_c1 = 0;   // debug: the last prefill batch's last slab (debug_idx_check)
  const vk::Pipeline *p_mv8 = nullptr, *p_mv_relu2_a32_8 = nullptr, *p_mv_a32_8 = nullptr, *p_mv_hcw8 = nullptr, *p_gdp8 = nullptr;
  void alloc_prefill();
  // state checkpoints (ckpt_save / ckpt_restore): slot k = [GDP layer][state | ring slot of pos-1, pos-2, pos-3] at ck_off(k)
  std::unique_ptr<Mem> ckmem;
  std::vector<Buf> ck_buf;                          // VRAM mode: the slots
  Buf ck_stage;                                     // host mode: ONE staging buffer (Vulkan host heap, taken at the first use) between the card and the slots
  std::vector<std::unique_ptr<uint8_t[]>> ck_host;  // host mode: the slots, plain memory taken at the first save (not in the Vulkan heap budget)
  std::vector<int> ck_pos;
  static constexpr size_t kCkState = static_cast<size_t>(24) * 64 * 128 * 4;
  static constexpr size_t kCkLayer = kCkState + CONV_HIST * static_cast<size_t>(GDP_CH) * 4;
  void alloc_ckpt();
  void ckpt_copy(int slot, bool save);
  void mvc(const vk::Pipeline& p1, const vk::Pipeline& p8, const Mat& m, const Cols& x, uint64_t y, uint32_t ystride, uint32_t ncols,
           uint32_t ring_len = 0, uint32_t pos = 0);
  void mvhc(const Mat& m, const Cols& x, const Buf& mix, const Buf& wgt, uint64_t xadd, uint32_t xadd_stride, uint64_t R, uint32_t ncols);
  void hc_read_cols(uint64_t R, uint32_t rcs, const Buf& rw, const Buf& gamma, uint64_t xf, const Cols& xa, uint32_t n, uint32_t ncols);
  void prefill_batch(const int32_t* toks, uint32_t n);
  void prefill(const int32_t* toks, int n);
  // speculative verify windows (window(), accept(); research/m5n/SPEC.md): up to WM columns through the decode's kernels, column
  // by column (COLS = n passes of nc_mv_k / nc_gdp_delta, whose words per column do not depend on COLS), one submit with the
  // host events of the decode (onesub), host jobs per column. The GDP states are not committed (nc_gdp_delta flags bit 0); the
  // window writes the replay store W_store[wcur]; accept(a) keeps the first a columns: pend = a, and the next window, step or
  // prefill replays them before its own columns (lazy commit). MQA cells of rejected columns are overwritten later.
  static constexpr uint32_t WM = 8;
  Buf W_streams, W_emb, W_xf32, W_xrf, W_xa, W_xr, W_xff, W_lat, W_rlog, W_ctr, W_mails, W_zba, W_go, W_q, W_raw, W_lq, W_iq, W_score,
      W_sel, W_info, W_part, W_at, W_hid, W_shid, W_sh, W_oq, W_od, W_os, W_yout, W_ln, W_xh, W_hn, W_logits, W_result, W_logits_host,
      W_hp, W_hstat, W_jstat;
  Buf W_store[2];
  int wcur = 0;
  uint32_t pend = 0;       // accepted columns of the last window whose GDP updates are not in the state yet (replay store W_store[wcur ^ 1])
  uint32_t win_open = 0;   // columns of a window that waits for accept()
  const vk::Pipeline *pw_mv[WM + 1] = {}, *pw_relu[WM + 1] = {}, *pw_a32[WM + 1] = {}, *pw_hcw[WM + 1] = {}, *pw_gdp[WM + 1] = {};
  void alloc_window();
  void window_pipes();
  uint64_t store_addr(int which, const Layer& y) const {
    return W_store[which].addr + static_cast<uint64_t>(y.gdp_idx) * WM * STORE_COL * 4;
  }
  void mvw(const vk::Pipeline* const* pk, const Mat& m, const Cols& x, uint64_t y, uint32_t ystride, uint32_t n, uint32_t ring_len = 0,
           uint32_t pos = 0);
  void mvhcw(const Mat& m, const Cols& x, const Buf& mix, const Buf& wgt, uint64_t xadd, uint32_t xadd_stride, uint64_t R, uint32_t n);
  void host_jobs(int moe_idx, uint32_t n);
  void run_window(uint32_t n);
  void window(const int32_t* toks, uint32_t n, int32_t* am, float* logits_out);
  void accept(uint32_t a);
  void flush_pending();
  NcTiming tm;
  size_t weight_bytes = 0;

  explicit Impl(const NcCoreOptions& opt);
  ~Impl() {
    for (VkEvent e : evs) vkDestroyEvent(ctx->device(), e, nullptr);
    if (fd >= 0) ::close(fd);
  }
  void drop_pages(const gguf::Tensor* t) const;
  Buf f32_vec(const std::string& name, size_t n, bool required = true);
  Mat q8(const std::vector<const gguf::Tensor*>& parts, ref::ThreadPool& pool);
  void load_weights();
  void alloc_scratch();
  void make_pipelines();
  void zero_state();

  // recording helpers
  vk::Recorder& r() { return *rec[rec_i]; }
  bool taps_on = false;
  int n_blocks_tap = 0;   // tapbuf: [n_blocks_tap][NS][E] l_out, then [E] result_norm (host memory, allocated on first use)
  Buf tapbuf;
  void barrier() { r().barrier(); }
  Buf dbg_stage;   // debug hashes (dev_hash): host staging, allocated on first use
  uint32_t dbg_pf_pos0 = 0, dbg_pf_n = 0;   // debug: the last prefill batch (debug_attn_replay)
  static constexpr uint32_t kDbgCols = 512, kDbgCh = 8;
  int dbg_part_block = -1;
  Buf P_dbgpart;   // debug (RUE_M5N_PARTDBG=block): [col][8 chunks][16][260] partials of that block's prefill attention
  uint64_t dev_hash(const Buf& b, size_t off, size_t n, uint64_t x = 0xcbf29ce484222325ull);
  void dev_read(const Buf& b, size_t off, size_t n, std::vector<uint8_t>& out);
  void barrier_host();
  void mv(const vk::Pipeline& p, const Mat& m, const A32& x, uint64_t y, uint32_t ring_len = 0, uint32_t ystride = 0, uint32_t pos = 0);
  void mv_hcw(const Mat& m, const A32& x, const Buf& mix, const Buf& wgt, uint64_t xadd);
  void hc_read(uint64_t R, const Buf& rw, const Buf& gamma, uint64_t xf, const A32& xa, uint32_t n);
  void submit_segment();
  uint32_t host_job(int moe_idx, const uint32_t* mail);   // hostmoe job for one layer's misses; writes hstat; returns the bits
  void run_token();                                       // onesub: submit, answer every mail, wait
  void set_all_events();
  int32_t step(int32_t token, bool head, float* logits_out);
};

NcCore::Impl::Impl(const NcCoreOptions& opt) : o(opt) {
  if (o.model.empty()) fail("nemochonk card engine: no model file");
  file = gguf::File::open(o.model);
  cfg = ref::nc::read_config(file);
  if (o.n_ctx < 2 || o.n_ctx > static_cast<int>(kMaxCtx)) fail("nemochonk card engine: context %d outside 2 .. %u", o.n_ctx, kMaxCtx);
  n_ctx = o.n_ctx;
  if (cfg.n_embd != static_cast<int>(E) || cfg.n_head != 16 || cfg.head_dim != 256 || cfg.n_expert != 512 || cfg.n_used != 10 ||
      cfg.latent != 768 || cfg.idx_heads != 4 || cfg.idx_dim != 128 || cfg.gdp.h != 24 || cfg.gdp.d != 128 || cfg.gdp.v != 64 ||
      cfg.n_stream != 3 || cfg.idx_top_k != 2048 || cfg.router.bias_on_logits || !cfg.router.norm_w)
    fail("nemochonk card engine: the kernels are built for the Mistral 5 Nano dimensions (embd 3072, 512 x top-10 experts, latent 768, "
         "GDP 24 x 128 / 64, MQA 16 x 256, indexer 4 x 128 top-2048, score-space router bias)");
  for (int i = 0; i < cfg.n_layer; ++i)
    if (cfg.is_moe(i) && cfg.n_ff_exp[i] != 4096) fail("nemochonk card engine: block %d has expert ff %d (4096 expected)", i, cfg.n_ff_exp[i]);
  fd = ::open(o.model.c_str(), O_RDONLY | O_CLOEXEC);
  vk::Context::Options co;
  co.device = o.device;
  co.copy_queue = o.experts.fill == "async" && o.experts.policy == "lru";   // the expert fills run on a second queue
  co.device_coherent = o.onesub;                                              // mail memory past the card's L2
  if (o.onesub && o.experts.policy == "lru" && o.experts.fill != "async")
    fail("RUE_M5N_ONESUB=1 with policy lru needs RUE_M5N_FILL=async (fills cannot be recorded inside the token)");
  ctx = std::make_unique<vk::Context>(co);
  pipes = std::make_unique<vk::PipelineCache>(*ctx);
  pipes->add_shaders(kernels::kernel_shaders());
  wmem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::Device, true, "m5n-w", 1ull << 30);
  smem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::Device, true, "m5n-s", 256ull << 20);
  hmem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::DeviceToHost, false, "m5n-h", 64ull << 20);
  if (o.onesub) mmem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::Mail, false, "m5n-mail", 1ull << 20);
  const double t0 = now_s();
  load_weights();
  alloc_scratch();
  if (o.prefill > 0) alloc_prefill();
  if (o.onesub && o.hostmoe) alloc_window();
  make_pipelines();
  rec[0] = std::make_unique<vk::Recorder>(*ctx, vk::Recorder::Options{vk::ProfileMode::Off, 16384, "m5n-seg0"});
  rec[1] = std::make_unique<vk::Recorder>(*ctx, vk::Recorder::Options{vk::ProfileMode::Off, 16384, "m5n-seg1"});
  sub = std::make_unique<vk::Submitter>(*ctx);
  alloc_ckpt();   // before the ExpertStore takes the rest of VRAM (RUE_M5N_CKPT_VRAM=1 puts the checkpoints there)
  const double t1 = now_s();
  // the ExpertStore gets what is left
  ExpertStoreOptions eo = o.experts;
  eo.threads = o.threads > 0 ? o.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  eo.verbose = o.verbose;
  const uint64_t SB = ExpertStore::slot_bytes();
  const uint64_t total = static_cast<uint64_t>(moe_blocks.size()) * ExpertStore::kExperts * SB;
  eo.cache_bytes = o.cache_mib >= 0 ? static_cast<uint64_t>(o.cache_mib) << 20 : ctx->device_memory_available();
  eo.cache_bytes = std::min(eo.cache_bytes, total);
  if (o.host_mib >= 0) {
    eo.host_bytes = static_cast<uint64_t>(o.host_mib) << 20;
  } else {
    uint64_t best = 0;
    for (const auto& h : ctx->heap_budgets())
      if (!h.device_local) best = std::max(best, h.budget > h.usage ? h.budget - h.usage : 0);
    eo.host_bytes = best > (2ull << 30) ? best - (2ull << 30) : 0;
  }
  eo.host_bytes = std::min(eo.host_bytes, total - std::min(total, eo.cache_bytes / SB * SB));
  eo.host_bytes = std::max<uint64_t>(eo.host_bytes, std::min<uint64_t>(total, 24 * SB));
  experts = std::make_unique<ExpertStore>(*ctx, file, moe_blocks, eo);
  zero_state();
  if (o.verbose)
    std::fprintf(stderr, "m5n core: weights %.2f GB loaded in %.1f s, experts in %.1f s; %s%s\n", weight_bytes / 1e9, t1 - t0, now_s() - t1,
                 experts->describe().c_str(), ctx->copy_queue() ? strf("; copy queue family %u", ctx->copy_queue_family()).c_str() : "");
  if (o.verbose && o.onesub)
    std::fprintf(stderr, "m5n core: one submit per token, %zu host events; mails in memory type %u (%s)%s\n", evs.size(), mails.a->memory_type(),
                 ctx->info().type_host_mail == mails.a->memory_type() ? "device-coherent, uncached on the card" : "host cached: no device-coherent type",
                 ctx->copy_queue() ? strf(", copy queue family %u", ctx->copy_queue_family()).c_str() : "");
}

void NcCore::Impl::drop_pages(const gguf::Tensor* t) const {
  const uintptr_t base = reinterpret_cast<uintptr_t>(file.map().data());
  const uintptr_t a = reinterpret_cast<uintptr_t>(t->data), pg = static_cast<uintptr_t>(::sysconf(_SC_PAGESIZE));
  const uintptr_t s = (a + pg - 1) / pg * pg, e = (a + t->nbytes) / pg * pg;
  if (e > s) ::madvise(reinterpret_cast<void*>(s), e - s, MADV_DONTNEED);
  if (fd >= 0) ::posix_fadvise(fd, static_cast<off_t>(a - base), static_cast<off_t>(t->nbytes), POSIX_FADV_DONTNEED);
}

Buf NcCore::Impl::f32_vec(const std::string& name, size_t n, bool required) {
  const gguf::Tensor* t = file.find(name);
  if (!t) {
    if (required) fail("%s: tensor %s missing", o.model.c_str(), name.c_str());
    return Buf{};
  }
  if (t->type != gguf::Type::F32 || t->n_elements() != n)
    fail("%s: %s: expected %zu F32 values (type %s, %llu elements)", o.model.c_str(), name.c_str(), n, gguf::type_name(t->type),
         static_cast<unsigned long long>(t->n_elements()));
  Buf b = wmem->upload(t->data, n * 4);
  weight_bytes += n * 4;
  return b;
}

Mat NcCore::Impl::q8(const std::vector<const gguf::Tensor*>& parts, ref::ThreadPool& pool) {
  Mat m;
  m.K = static_cast<uint32_t>(parts[0]->dims[0]);   // shape(): the release file stores 4 dims, [K, rows, 1, 1]
  for (const gguf::Tensor* t : parts) {
    if (t->shape().size() != 2 || t->dims[0] != m.K) fail("%s: %s: not a matrix of %u columns", o.model.c_str(), t->name.c_str(), m.K);
    if (t->type != gguf::Type::BF16 && t->type != gguf::Type::F32 && t->type != gguf::Type::Q8_0)
      fail("%s: %s has type %s (BF16, F32 or Q8_0 expected)", o.model.c_str(), t->name.c_str(), gguf::type_name(t->type));
    m.rows += static_cast<uint32_t>(t->dims[1]);
  }
  if (m.K % 64) fail("Q8_0 mat-vec: K = %u is not a multiple of 64", m.K);
  m.row_bytes = m.K / 32 * 34;
  std::vector<uint8_t> q(static_cast<size_t>(m.rows) * m.row_bytes);
  uint32_t r0 = 0;
  for (const gguf::Tensor* t : parts) {
    const uint32_t rows = static_cast<uint32_t>(t->dims[1]);
    if (t->type == gguf::Type::Q8_0) {   // a Q8_0 file (the release): the rows are the card's format already, taken as they are
      if (t->row_bytes() != m.row_bytes) fail("%s: %s: Q8_0 rows of %zu bytes", o.model.c_str(), t->name.c_str(), static_cast<size_t>(t->row_bytes()));
      std::memcpy(q.data() + static_cast<size_t>(r0) * m.row_bytes, t->data, static_cast<size_t>(rows) * m.row_bytes);
      drop_pages(t);
      r0 += rows;
      continue;
    }
    pool.parallel_for(rows, 64, [&](size_t b, size_t e) {
      std::vector<float> row(m.K);
      for (size_t r = b; r < e; ++r) {
        if (t->type == gguf::Type::F32) {
          std::memcpy(row.data(), t->data + r * m.K * 4, m.K * 4);
        } else {
          const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data) + r * m.K;
          for (uint32_t k = 0; k < m.K; ++k) row[k] = gm::bf16_to_f32(s[k]);
        }
        gm::quantize_q8_0(row.data(), reinterpret_cast<gm::BlockQ8_0*>(q.data() + (r0 + r) * m.row_bytes), m.K);
      }
    });
    drop_pages(t);
    r0 += rows;
  }
  m.w = wmem->upload(q.data(), q.size());
  weight_bytes += q.size();
  return m;
}

void NcCore::Impl::load_weights() {
  ref::ThreadPool pool(o.threads > 0 ? o.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
  auto T = [&](const std::string& n) { return &file.get(n); };
  tok_embd = T("token_embd.weight");
  if (tok_embd->type != gguf::Type::BF16 && tok_embd->type != gguf::Type::F32 && tok_embd->type != gguf::Type::Q8_0)
    fail("token_embd: type %s", gguf::type_name(tok_embd->type));
  output_norm = f32_vec("output_norm.weight", E);
  hc_head_read = f32_vec("hc_head_read.weight", NS);
  head = q8({T("output.weight")}, pool);
  L.resize(cfg.n_layer);
  for (int i = 0; i < cfg.n_layer; ++i) {
    Layer& y = L[i];
    auto n = [&](const char* s) { return "blk." + std::to_string(i) + "." + s; };
    y.block = i;
    y.gdp = cfg.is_gdp(i);
    y.moe = cfg.is_moe(i);
    if (y.gdp) y.gdp_idx = n_gdp++;
    y.dense = !y.moe && cfg.n_ff[i] != 0;
    y.ffn = cfg.has_ffn(i);
    y.attn_norm = f32_vec(n("attn_norm.weight"), E);
    y.hc_attn_read = f32_vec(n("hc_attn_read.weight"), NS);
    y.hc_attn_write = f32_vec(n("hc_attn_write.weight"), NS);
    y.hc_attn_mix = f32_vec(n("hc_attn_mix.weight"), NS * NS);
    if (y.gdp) {
      y.qkv = q8({T(n("attn_q.weight")), T(n("attn_k.weight")), T(n("attn_v.weight"))}, pool);
      y.gba = q8({T(n("attn_gate.weight")), T(n("ssm_beta.weight")), T(n("ssm_alpha.weight"))}, pool);
      if (y.qkv.rows != GDP_CH || y.gba.rows != GBA_ROWS) fail("block %d: GDP projections of %u / %u rows", i, y.qkv.rows, y.gba.rows);
      y.wo = q8({T(n("attn_output.weight"))}, pool);
      y.conv_w = f32_vec(n("ssm_conv1d.weight"), static_cast<size_t>(GDP_CH) * 4);
      y.ssm_a = f32_vec(n("ssm_a.weight"), 24);
      y.dt_b = f32_vec(n("ssm_dt.bias"), 24);
      y.ssm_norm = f32_vec(n("ssm_norm.weight"), 1536);   // one weight per channel (nemochonk.cpp: {v} with v = 24 x 64)
      y.state = wmem->alloc(static_cast<size_t>(24) * 64 * 128 * 4);
      y.ring = wmem->alloc(static_cast<size_t>(RING) * GDP_CH * 4);
    } else {
      y.wq = q8({T(n("attn_q.weight"))}, pool);
      y.kvi = q8({T(n("attn_k.weight")), T(n("attn_v.weight")), T(n("indexer.attn_k.weight")), T(n("indexer.proj.weight"))}, pool);
      if (y.kvi.rows != KVI_ROWS) fail("block %d: MQA k|v|indexer rows %u", i, y.kvi.rows);
      y.idx_q_b = q8({T(n("indexer.attn_q_b.weight"))}, pool);
      y.wo = q8({T(n("attn_output.weight"))}, pool);
      y.idx_q_norm = f32_vec(n("indexer.q_norm.weight"), E);
      y.idx_q_norm_b = f32_vec(n("indexer.q_norm.bias"), E);
      {
        std::vector<float> lnw(256);
        const gguf::Tensor* g = T(n("indexer.k_norm.weight"));
        const gguf::Tensor* b = T(n("indexer.k_norm.bias"));
        if (g->type != gguf::Type::F32 || b->type != gguf::Type::F32 || g->n_elements() != 128 || b->n_elements() != 128)
          fail("block %d: indexer k norm is not 2 x 128 F32", i);
        std::memcpy(lnw.data(), g->data, 512);
        std::memcpy(lnw.data() + 128, b->data, 512);
        y.idx_k_lnw = wmem->upload(lnw.data(), 1024);
      }
      y.kc = wmem->alloc(static_cast<size_t>(n_ctx) * 512);
      y.vc = wmem->alloc(static_cast<size_t>(n_ctx) * 512);
      y.ikc = wmem->alloc(static_cast<size_t>(n_ctx) * 256);
    }
    if (!y.ffn) continue;
    y.ffn_norm = f32_vec(n("ffn_norm.weight"), E);
    y.hc_ffn_read = f32_vec(n("hc_ffn_read.weight"), NS);
    y.hc_ffn_write = f32_vec(n("hc_ffn_write.weight"), NS);
    y.hc_ffn_mix = f32_vec(n("hc_ffn_mix.weight"), NS * NS);
    if (y.dense) {
      y.ffn_up = q8({T(n("ffn_up.weight"))}, pool);
      y.ffn_down = q8({T(n("ffn_down.weight"))}, pool);
      continue;
    }
    y.moe_idx = static_cast<int>(moe_blocks.size());
    moe_blocks.push_back(i);
    y.hc_moe_read = f32_vec(n("hc_moe_read.weight"), NS);
    y.pre_exp_norm = f32_vec(n("ffn_pre_exp_norm.weight"), E);
    y.exp_probs_b = f32_vec(n("exp_probs_b.bias"), 512);
    y.routed_norm = f32_vec(n("ffn_routed_norm.weight"), 768);
    {
      const gguf::Tensor* g = T(n("ffn_gate_inp.weight"));
      if (g->shape() != std::vector<uint64_t>{E, 512} || (g->type != gguf::Type::F32 && g->type != gguf::Type::BF16))
        fail("block %d: ffn_gate_inp is not 512 x 3072 F32 / BF16", i);
      y.gate_type = g->type == gguf::Type::F32 ? 1 : 0;
      y.gate_row_bytes = static_cast<uint32_t>(g->row_bytes());
      y.gate_inp = wmem->upload(g->data, g->nbytes);
      weight_bytes += g->nbytes;
      drop_pages(g);
    }
    y.latent_down = q8({T(n("ffn_latent_down.weight"))}, pool);
    y.latent_up = q8({T(n("ffn_latent_up.weight"))}, pool);
    y.up_sh = q8({T(n("ffn_up_shexp.weight"))}, pool);
    y.down_sh = q8({T(n("ffn_down_shexp.weight"))}, pool);
    y.ctr = wmem->alloc(256);
    y.ctr.a->fill_zero(y.ctr.off, 256);
  }
}

void NcCore::Impl::alloc_scratch() {
  Mem& s = *smem;
  streams = s.alloc(static_cast<size_t>(NS) * E * 4);
  xr_f = s.alloc(E * 4);
  xa_f = s.alloc(E * 4);
  xr_a = s.alloc(A32::bytes(E));
  xa_a = s.alloc(A32::bytes(E));
  xf_a = s.alloc(A32::bytes(E));
  xh_a = s.alloc(A32::bytes(E));
  // the latent: host memory when the host workers read it (864 bytes the expert kernels read over PCIe)
  lat_a = o.hostmoe ? (o.onesub ? mmem : hmem)->alloc(A32::bytes(768)) : s.alloc(A32::bytes(768));
  if (o.hostmoe || o.onesub) {
    hstat = hmem->alloc(256);
    std::memset(hstat.host(), 0, 256);
  }
  if (o.hostmoe) {
    hp = hmem->alloc(10 * 768 * 4);
    jstat = hmem->alloc(256);
    seqw = hmem->alloc(256);
    std::memset(hstat.host(), 0, 256);
    std::memset(seqw.host(), 0, 256);
    workers = std::make_unique<nc::hostmoe::HostExpertWorkers>(nc::hostmoe::HostMoeConfig::from_env());
  }
  ln_a = s.alloc(A32::bytes(768));
  q = s.alloc(4096 * 4);
  raw = s.alloc(KVI_ROWS * 4);
  iq = s.alloc(512 * 4);
  lq_a = s.alloc(A32::bytes(E));
  zba = s.alloc(GBA_ROWS * 4);
  go_a = s.alloc(A32::bytes(1536));
  at_a = s.alloc(A32::bytes(4096));
  at_f = s.alloc(4096 * 4);
  part = s.alloc(static_cast<size_t>(MAX_CHUNKS) * 16 * 260 * 4);
  score = s.alloc(static_cast<size_t>(n_ctx) * 4);
  sel = s.alloc(2048 * 4);
  info = s.alloc(64);
  hid_a = s.alloc(A32::bytes(12288));
  shid_a = s.alloc(A32::bytes(4096));
  sh = s.alloc(E * 4);
  logits = s.alloc(static_cast<size_t>(cfg.n_vocab) * 4);
  rlogits = s.alloc(512 * 4);
  moe_oq = s.alloc(10 * 4096);
  moe_od = s.alloc(10 * 128 * 4);
  moe_os = s.alloc(10 * 256 * 4);
  yout3 = s.alloc(3 * 768 * 4);
  yout3.a->fill_zero(yout3.off, 3 * 768 * 4);
  const float one_zero[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  ones = s.upload(one_zero, 16);
  zeros = s.alloc(E * 4);
  zeros.a->fill_zero(zeros.off, E * 4);
  emb_stage = hmem->alloc(static_cast<size_t>(NS) * E * 4);
  mails = (o.onesub ? mmem : hmem)->alloc(std::max<size_t>(moe_blocks.size(), 1) * 256);
  if (o.onesub) {
    if (moe_blocks.size() > 40) fail("RUE_M5N_ONESUB=1: %zu MoE layers, at most 40 event waits per command buffer", moe_blocks.size());
    for (size_t i = 0; i < moe_blocks.size(); ++i) {
      VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
      VkEvent e = VK_NULL_HANDLE;
      RUE_VK(vkCreateEvent(ctx->device(), &ei, nullptr, &e));
      evs.push_back(e);
    }
  }
  std::memset(mails.host(), 0, mails.bytes);
  result = hmem->alloc(256);
  logits_host = hmem->alloc(static_cast<size_t>(cfg.n_vocab) * 4);
}

void NcCore::Impl::make_pipelines() {
  auto get = [&](const char* sh, std::initializer_list<std::pair<uint32_t, uint32_t>> spec) -> const vk::Pipeline* {
    vk::PipelineDesc d;
    d.shader = sh;
    for (auto& kv : spec) d.spec.set(kv.first, kv.second);
    d.subgroup = 32;
    return &pipes->get(d);
  };
  p_mv = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, 1}, {4, 1}, {5, 0}, {9, 0}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
  p_mv_relu2_a32 = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, 1}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 1}, {12, 0}, {13, 0}, {16, 0}});
  p_mv_a32 = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, 1}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
  p_mv_hcw = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, 1}, {4, 1}, {5, 0}, {9, 0}, {10, 1}, {11, 0}, {12, 1}, {13, 1}, {16, 0}});
  p_hc = get("nc_hc_read", {{0, 1024}, {1, 3}, {2, 1}, {3, 1}});
  p_router_f32 = get("nc_router", {{0, 256}, {2, 1}});
  p_router_bf16 = get("nc_router", {{0, 256}, {2, 0}});
  p_up = get("nc_moe_up_t0", {{0, 128}});
  p_down = get("nc_moe_down_t0", {{0, 128}, {1, 2}});
  p_gdp = get("nc_gdp_delta", {{0, 512}, {1, 1}, {2, 1}, {3, 4}, {6, 1}});
  p_score = get("nc_idx_score", {});
  p_select = get("nc_idx_select", {});
  p_part = get("nc_attn_part", {});
  p_merge = get("nc_attn_merge", {});
  p_lnorm = get("nc_lnorm", {{0, 1024}, {1, 3}});
  p_argmax = get("nc_argmax", {});
  if (pb) {   // COLS = 8 variants of the decode pipelines (per column the same words: nc_mv_k / nc_gdp_delta row-exactness)
    p_mv8 = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, 8}, {4, 1}, {5, 0}, {9, 0}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
    p_mv_relu2_a32_8 = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, 8}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 1}, {12, 0}, {13, 0}, {16, 0}});
    p_mv_a32_8 = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, 8}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
    p_mv_hcw8 = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, 8}, {4, 1}, {5, 0}, {9, 0}, {10, 1}, {11, 0}, {12, 1}, {13, 1}, {16, 0}});
    p_gdp8 = get("nc_gdp_delta", {{0, 512}, {1, 8}, {2, 1}, {3, 4}, {6, 1}});
  }
}

void NcCore::Impl::zero_state() {
  for (Layer& y : L)
    if (y.gdp) {
      y.state.a->fill_zero(y.state.off, y.state.bytes);
      y.ring.a->fill_zero(y.ring.off, y.ring.bytes);
    }
  n_pos = 0;
  pend = 0;
  win_open = 0;
}

void NcCore::Impl::barrier_host() {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(r().handle(), &di);
}

void NcCore::Impl::mv(const vk::Pipeline& p, const Mat& m, const A32& x, uint64_t y, uint32_t ring_len, uint32_t ystride, uint32_t pos) {
  PcN pc{};
  pc.xq = x.q; pc.xd = x.d; pc.xs = x.s; pc.w = m.w.addr; pc.y = y;
  pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.pos = pos; pc.ring_len = ring_len;
  pc.ystride = ystride ? ystride : static_cast<uint32_t>(al256(static_cast<size_t>(m.rows) * 4));
  pc.sn = E; pc.rcs = NS * E;
  pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
  const uint32_t lpr = p.desc().spec.items[1].second;
  const uint32_t rpg = 256 / lpr;
  r().dispatch(p, pc, (m.rows + rpg - 1) / rpg);
}

void NcCore::Impl::mv_hcw(const Mat& m, const A32& x, const Buf& mix, const Buf& wgt, uint64_t xadd) {
  PcN pc{};
  pc.xq = x.q; pc.xd = x.d; pc.xs = x.s; pc.w = m.w.addr; pc.y = 0;
  pc.rout = streams.addr; pc.rin = streams.addr; pc.mix = mix.addr; pc.wgt = wgt.addr; pc.xadd = xadd;
  pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.ystride = E * 4;
  pc.sn = E; pc.rcs = NS * E;
  pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
  r().dispatch(*p_mv_hcw, pc, (m.rows + 7) / 8);
}

void NcCore::Impl::hc_read(uint64_t R, const Buf& rw, const Buf& gamma, uint64_t xf, const A32& xa, uint32_t n) {
  PcH pc{R, rw.addr, gamma.addr, xf, xa.q, xa.d, xa.s, cfg.rms_eps, NS * n, n, 0};
  r().dispatch(*p_hc, pc, 1);
}

uint32_t NcCore::Impl::host_job(int moe_idx, const uint32_t* mail) {
  uint32_t host_bits = 0;
  const double tw = now_s();
  using namespace nc::hostmoe;
  // ONE job per layer. The host tier is
  // not one strided array, so the job gets a private mail whose ids are (expert pointer - lowest pointer) / 64 with
  // host = the lowest pointer and host_stride = 64 (slots and mappings are 64-byte aligned; checked).
  uint32_t* fm = reinterpret_cast<uint32_t*>(jstat.host());   // private mail: words 0..9 ids, 30 miss mask
  uint32_t* sq = reinterpret_cast<uint32_t*>(seqw.host());
  const uint8_t* ptrs[ExpertStore::kUsed] = {};
  const uint8_t* lo = nullptr;
  for (uint32_t j = 0; j < ExpertStore::kUsed; ++j) {
    if (mail[20 + j] != ExpertStore::kMiss) continue;
    ptrs[j] = experts->host_ptr(moe_idx, static_cast<int>(mail[j]));
    if (ptrs[j] && (!lo || ptrs[j] < lo)) lo = ptrs[j];
  }
  uint32_t want = 0;
  for (uint32_t j = 0; j < ExpertStore::kUsed; ++j) {
    fm[j] = 0;
    if (!ptrs[j]) continue;
    const uint64_t d = static_cast<uint64_t>(ptrs[j] - lo);
    if (d % 64 != 0 || d / 64 >= 0xFFFFFFFFull) continue;   // not addressable this way: the card reads it over PCIe
    fm[j] = static_cast<uint32_t>(d / 64);
    want |= 1u << j;
  }
  fm[30] = want;
  fm[63] = 0;   // the job's status word
  if (want) {
    HostMoeJob jb;
    jb.mail = fm;
    jb.seq = sq;
    jb.seq_value = seq_n + 1;
    jb.aq = reinterpret_cast<const int8_t*>(lat_a.host());
    jb.ad = reinterpret_cast<const float*>(lat_a.host() + al256(768));
    jb.host = lo;
    jb.host_stride = 64;
    jb.n_experts = 0xFFFFFFFFu;
    jb.down_off = static_cast<uint32_t>(ExpertStore::down_off());
    jb.type = 0;
    jb.allow = want;
    jb.hp = reinterpret_cast<float*>(hp.host());
    jb.hstat = &fm[63];
    // RUE_M5N_LATCHECK=1 (debug): did the latent change while the host workers read it (the card still writing it)?
    static const bool latcheck = env_flag("RUE_M5N_LATCHECK");
    uint8_t snap[2048];
    const size_t lat_bytes = std::min(sizeof snap, static_cast<size_t>(A32::bytes(768)));
    if (latcheck) std::memcpy(snap, lat_a.host(), lat_bytes);
    if (workers->post(jb)) {
      __atomic_store_n(sq, ++seq_n, __ATOMIC_RELEASE);
      if (!workers->wait_completed(workers->posted(), 10000)) fail("host expert workers: no answer within 10 s");
      if (latcheck) {
        ++tm.latchecks;
        if (std::memcmp(snap, lat_a.host(), lat_bytes) != 0) ++tm.latchanged;
      }
      host_bits = __atomic_load_n(&fm[63], __ATOMIC_ACQUIRE) & want;
      tm.host_experts += static_cast<uint64_t>(__builtin_popcount(host_bits));
    }
  }
  *reinterpret_cast<uint32_t*>(hstat.host()) = host_bits;
  static const bool detlog = env_flag("RUE_M5N_DETLOG");
  if (detlog) {
    auto h = [](const void* p, size_t n, uint64_t x = 0xcbf29ce484222325ull) {
      for (size_t i = 0; i < n; ++i) x = (x ^ static_cast<const uint8_t*>(p)[i]) * 0x100000001b3ull;
      return x;
    };
    tm.detlog.push_back(h(lat_a.host(), A32::bytes(768)));
    tm.detlog.push_back(h(mail + 20, 10 * 4, h(mail, 10 * 4)));
    tm.detlog.push_back(host_bits);
    uint64_t x = 0xcbf29ce484222325ull;
    for (uint32_t j = 0; j < ExpertStore::kUsed; ++j)
      if ((host_bits >> j) & 1u) x = h(hp.host() + static_cast<size_t>(j) * 768 * 4, 768 * 4, x);
    tm.detlog.push_back(x);
  }
  tm.hostmoe_ms += (now_s() - tw) * 1000.0;
  return host_bits;
}

namespace {
// onesub: the events of the token in flight, for the signal handler (SIGINT / SIGTERM must not leave the card waiting)
std::atomic<VkDevice> g_ev_dev{VK_NULL_HANDLE};
std::atomic<const std::vector<VkEvent>*> g_evs{nullptr};
void on_stop_signal(int sig) {
  const std::vector<VkEvent>* e = g_evs.load();
  const VkDevice d = g_ev_dev.load();
  if (e && d)
    for (VkEvent ev : *e) vkSetEvent(d, ev);
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}
}  // namespace

void NcCore::Impl::set_all_events() {
  for (VkEvent e : evs) vkSetEvent(ctx->device(), e);
}

// onesub: one submit; the host answers the mails in layer order while the card runs; every exit path sets all events first
void NcCore::Impl::run_token() {
  barrier_host();
  r().end();
  for (VkEvent e : evs) RUE_VK(vkResetEvent(ctx->device(), e));
  static bool handlers = false;
  if (!handlers) {
    std::signal(SIGINT, on_stop_signal);
    std::signal(SIGTERM, on_stop_signal);
    handlers = true;
  }
  g_ev_dev.store(ctx->device());
  g_evs.store(&evs);
  const double t0 = now_s();
  sub->submit_after(r(), experts->copy_semaphore(), experts->pending_copies());
  try {
    for (const Layer& y : L) {
      if (!y.moe) continue;
      const uint32_t* mw = reinterpret_cast<const uint32_t*>(mails.host() + static_cast<size_t>(y.moe_idx) * 256);
      const double tw = now_s();
      for (uint64_t spin = 0; __atomic_load_n(&mw[63], __ATOMIC_ACQUIRE) != tok_serial; ++spin) {
        if ((spin & 1023) == 1023 && now_s() - tw > 5.0) fail("onesub: the mail of MoE block %d did not arrive within 5 s", y.block);
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
      const double th = now_s();
      tm.mail_ms += (th - tw) * 1000.0;
      uint32_t* mail = const_cast<uint32_t*>(mw);
      copies.clear();
      experts->on_mail(y.moe_idx, mail, copies);
      if (!copies.empty() || experts->take_gpu_wait() != 0)
        fail("onesub: the expert store asked for card work inside the token (copies %zu)", copies.size());
      tm.host_ms += (now_s() - th) * 1000.0;
      if (workers) host_job(y.moe_idx, mail);
      __builtin_ia32_sfence();   // host writes to write-combined mappings (table, hdir: BAR memory) before the event
      RUE_VK(vkSetEvent(ctx->device(), evs[static_cast<size_t>(y.moe_idx)]));
    }
  } catch (...) {
    set_all_events();
    try {
      sub->wait(vk::Submitter::Wait::Block, 20.0);
    } catch (...) {
    }
    g_evs.store(nullptr);
    throw;
  }
  sub->wait(vk::Submitter::Wait::Poll, 120.0);
  g_evs.store(nullptr);
  tm.wait_ms += (now_s() - t0) * 1000.0;
  ++tm.segments;
  rec_i ^= 1;
}

void NcCore::Impl::submit_segment() {
  barrier_host();
  r().end();
  const double t0 = now_s();
  if (experts && experts->fill_async()) sub->submit_after(r(), experts->copy_semaphore(), experts->take_gpu_wait());
  else sub->submit(r());
  sub->wait(vk::Submitter::Wait::Poll, 120.0);
  tm.wait_ms += (now_s() - t0) * 1000.0;
  ++tm.segments;
  rec_i ^= 1;
}

int32_t NcCore::Impl::step(int32_t token, bool head, float* logits_out) {
  if (token < 0 || token >= cfg.n_vocab) fail("token %d outside the vocabulary of %d", token, cfg.n_vocab);
  if (n_pos >= n_ctx) fail("position %d: the context of %d tokens is full", n_pos, n_ctx);
  if (win_open) fail("step: a verify window waits for accept()");
  const double t_start = now_s();
  double rec_ms = 0, host_ms = 0;
  const uint32_t pos = static_cast<uint32_t>(n_pos);
  experts->begin_token();
  if (++tok_serial == 0) tok_serial = 1;
  {   // embedding row -> the three streams (staged in host memory)
    float* x = reinterpret_cast<float*>(emb_stage.host());
    const uint8_t* row = tok_embd->data + static_cast<size_t>(token) * tok_embd->row_bytes();
    if (tok_embd->type == gguf::Type::F32) {
      std::memcpy(x, row, E * 4);
    } else if (tok_embd->type == gguf::Type::Q8_0) {
      gm::dequantize_q8_0(reinterpret_cast<const gm::BlockQ8_0*>(row), x, E);   // = ggml get_rows of a Q8_0 table
    } else {
      const uint16_t* r16 = reinterpret_cast<const uint16_t*>(row);
      for (uint32_t e = 0; e < E; ++e) x[e] = gm::bf16_to_f32(r16[e]);
    }
    std::memcpy(x + E, x, E * 4);
    std::memcpy(x + 2 * E, x, E * 4);
  }
  double tr = now_s();
  r().begin();
  r().copy(*emb_stage.a, emb_stage.off, *streams.a, streams.off, static_cast<size_t>(NS) * E * 4);
  r().barrier_transfer();
  const A32 xa = A32::at(xa_a.addr, E), xr = A32::at(xr_a.addr, E), xf = A32::at(xf_a.addr, E), xh = A32::at(xh_a.addr, E);
  const A32 lat = A32::at(lat_a.addr, 768), ln = A32::at(ln_a.addr, 768), lq = A32::at(lq_a.addr, E);
  const A32 go = A32::at(go_a.addr, 1536), at = A32::at(at_a.addr, 4096), hid = A32::at(hid_a.addr, 12288), shid = A32::at(shid_a.addr, 4096);
  const bool sparse = pos + 1 > static_cast<uint32_t>(cfg.idx_top_k);
  auto tap_block = [&](const Layer& y) {
    if (!taps_on) return;
    r().barrier_transfer();
    r().copy(*streams.a, streams.off, *tapbuf.a, tapbuf.off + static_cast<size_t>(y.block) * NS * E * 4, static_cast<size_t>(NS) * E * 4);
    r().barrier_transfer();
  };
  for (const Layer& y : L) {
    // reads of the streams at the start of the block
    hc_read(streams.addr, y.hc_attn_read, y.attn_norm, xa_f.addr, xa, E);
    if (y.moe) hc_read(streams.addr, y.hc_moe_read, y.pre_exp_norm, xr_f.addr, xr, E);
    barrier();
    uint32_t* mail = nullptr;
    if (y.moe) {
      mail = reinterpret_cast<uint32_t*>(mails.host() + static_cast<size_t>(y.moe_idx) * 256);
      PcR pr{};
      pr.x = xr_f.addr; pr.w = y.gate_inp.addr; pr.logits = rlogits.addr; pr.bias = y.exp_probs_b.addr;
      pr.table = experts->table_addr(y.moe_idx); pr.mail = mails.addr + static_cast<size_t>(y.moe_idx) * 256; pr.ctr = y.ctr.addr; pr.dbg = 0;
      pr.nunits = E / 8; pr.row_bytes = y.gate_row_bytes; pr.rows = 512; pr.scale = cfg.router.scale;
      r().dispatch(y.gate_type == 1 ? *p_router_f32 : *p_router_bf16, pr, 512 / (256 / 32));
      mv(*p_mv_a32, y.latent_down, xr, lat.q);
      if (o.onesub) {   // the mail's serial word, after the router's mail and the latent, then a barrier (spike: seen ~12 us after the layer starts)
        r().barrier_transfer();
        r().fill_u32(*mails.a, mails.off + static_cast<size_t>(y.moe_idx) * 256 + 63 * 4, 4, tok_serial);
        r().barrier_transfer();
      }
    }
    if (y.gdp) {
      mv(*p_mv, y.qkv, xa, y.ring.addr, RING, GDP_CH * 4, pos);
      mv(*p_mv, y.gba, xa, zba.addr);
      barrier();
      PcG pg{};
      pg.ring = y.ring.addr; pg.z = zba.addr; pg.ba = zba.addr + 1536 * 4; pg.convw = y.conv_w.addr; pg.ssm_a = y.ssm_a.addr;
      pg.dtb = y.dt_b.addr; pg.nrm = y.ssm_norm.addr; pg.state = y.state.addr; pg.sout = y.state.addr;
      pg.oq = go.q; pg.od = go.d; pg.os = go.s;
      pg.pos0 = pos; pg.ring_len = RING; pg.ring_stride = GDP_CH; pg.z_stride = GBA_ROWS; pg.ba_stride = GBA_ROWS;
      pg.decay_min = cfg.decay_min; pg.l2_eps = 1e-6f; pg.rms_eps = cfg.rms_eps;
      if (pend) {   // the accepted columns of the last verify window first (lazy commit; the same delta steps as own columns)
        pg.replay = store_addr(wcur ^ 1, y);
        pg.n_replay = pend;
      }
      r().dispatch(*p_gdp, pg, 24);
      barrier();
      mv_hcw(y.wo, go, y.hc_attn_mix, y.hc_attn_write, zeros.addr);
      barrier();
    } else {
      mv(*p_mv, y.wq, xa, q.addr);
      mv(*p_mv, y.kvi, xa, raw.addr);
      if (sparse) {
        PcL pl{xa_f.addr, y.idx_q_norm.addr, y.idx_q_norm_b.addr, 0, lq.q, lq.d, lq.s, cfg.ln_eps, E};
        r().dispatch(*p_lnorm, pl, 1);
        barrier();
        mv(*p_mv, y.idx_q_b, lq, iq.addr);
      }
      barrier();
      PcS ps{};
      ps.iq = iq.addr; ps.iw = raw.addr + 640 * 4; ps.ikraw = raw.addr + 512 * 4; ps.kraw = raw.addr; ps.vraw = raw.addr + 256 * 4;
      ps.lnw = y.idx_k_lnw.addr; ps.ikc = y.ikc.addr; ps.kc = y.kc.addr; ps.vc = y.vc.addr; ps.score = score.addr;
      ps.pos0 = pos; ps.score_stride = static_cast<uint32_t>(n_ctx); ps.ik_row_bytes = 256; ps.kv_row_bytes = 512; ps.cols = 1;
      ps.cells_per_wg = 128; ps.do_score = sparse ? 1 : 0;
      ps.wscale = 1.0f / std::sqrt(static_cast<float>(128 * 4)); ps.eps = cfg.ln_eps; ps.one = 1.0f; ps.zero = 0.0f;
      r().dispatch(*p_score, ps, sparse ? (pos + 1 + 127) / 128 : 1, 1);
      barrier();
      if (sparse) {
        PcSel pq{score.addr, sel.addr, info.addr, pos, static_cast<uint32_t>(n_ctx), 2048, 0};
        r().dispatch(*p_select, pq, 1, 1);
        barrier();
      }
      const uint32_t ncells = sparse ? 2048u : pos + 1;
      const uint32_t nch = std::min<uint32_t>(MAX_CHUNKS, (ncells + ATTN_L - 1) / ATTN_L);
      const uint32_t clen = (ncells + nch - 1) / nch;
      PcP pp{q.addr, y.kc.addr, y.vc.addr, sel.addr, part.addr, pos, 512, sparse ? 2u : 0u, clen, 2048, 2048, 1.0f / 16.0f, 1.0f};
      r().dispatch(*p_part, pp, nch, 1);
      barrier();
      PcM pm{part.addr, at_f.addr, at.q, at.d, at.s, nch, 1.0f};
      r().dispatch(*p_merge, pm, 16, 1);
      barrier();
      mv_hcw(y.wo, at, y.hc_attn_mix, y.hc_attn_write, zeros.addr);
      barrier();
    }
    if (!y.ffn) { tap_block(y); continue; }
    hc_read(streams.addr, y.hc_ffn_read, y.ffn_norm, xa_f.addr, xf, E);
    barrier();
    if (y.dense) {
      mv(*p_mv_relu2_a32, y.ffn_up, xf, hid.q);
      barrier();
      mv_hcw(y.ffn_down, hid, y.hc_ffn_mix, y.hc_ffn_write, zeros.addr);
      barrier();
      tap_block(y);
      continue;
    }
    mv(*p_mv_relu2_a32, y.up_sh, xf, shid.q);
    barrier();
    mv(*p_mv, y.down_sh, shid, sh.addr);
    const size_t SB = ExpertStore::slot_bytes();
    PcU pu{};
    pu.mail = mails.addr + static_cast<size_t>(y.moe_idx) * 256; pu.aq = lat.q; pu.ad = lat.d;
    pu.oq = moe_oq.addr; pu.od = moe_od.addr; pu.os = moe_os.addr; pu.mode = 0;
    pu.hdir = experts->hdir_addr(y.moe_idx); pu.pdir = experts->pdir_addr();
    PcD pd{};
    pd.mail = pu.mail; pd.hq = moe_oq.addr; pd.hd = moe_od.addr; pd.yout = yout3.addr;
    pd.down_off = static_cast<uint32_t>(ExpertStore::down_off()); pd.hdir = pu.hdir; pd.pdir = pu.pdir;
    if (o.onesub) {
      // one submit: hits now, then the host's event (it answered the mail meanwhile), then the misses it left and the down rows
      barrier();
      pu.hstat = hstat.addr;
      pu.mode = 1;
      r().dispatch(*p_up, pu, 4096 / (32 * 4), 10);
      r().wait_host_event(evs[static_cast<size_t>(y.moe_idx)]);
      pu.mode = 2;
      r().dispatch(*p_up, pu, 4096 / (32 * 4), 10);
      barrier();
      pd.hp = workers ? hp.addr : 0;
      pd.hstat = hstat.addr;
      r().dispatch(*p_down, pd, 768 / (2 * 4));
      barrier();
    } else {
    // end of the segment: the router's mail goes to the ExpertStore
    rec_ms += (now_s() - tr) * 1000.0;
    submit_segment();
    const double th = now_s();
    copies.clear();
    experts->on_mail(y.moe_idx, mail, copies);
    host_ms += (now_s() - th) * 1000.0;
    tr = now_s();
    r().begin();
    // demotes (VRAM victim -> host tier) read the slots the fills then overwrite: demotes, a barrier, then fills
    auto record_copies = [&] {
      bool dem = false, fil = false;
      for (const ExpertCopy& c : copies)
        if (c.demote) { r().copy(*c.src, c.src_off, *c.dst, c.dst_off, SB); dem = true; }
      for (const ExpertCopy& c : copies) fil |= !c.demote;
      if (dem && fil) r().barrier_transfer();
      for (const ExpertCopy& c : copies)
        if (!c.demote) r().copy(*c.src, c.src_off, *c.dst, c.dst_off, SB);
    };
    if (experts->fill_before() && !copies.empty()) record_copies();
    r().barrier_transfer();
    // hostmoe: the misses left after the fills go to the host workers now (the card is idle until the next submit)
    const uint32_t host_bits = workers ? host_job(y.moe_idx, mail) : 0;
    if (host_bits) {   // hits, then the misses the host did not answer (they write other slots' rows: no barrier between)
      pu.hstat = hstat.addr;
      pu.mode = 1;
      r().dispatch(*p_up, pu, 4096 / (32 * 4), 10);
      pu.mode = 2;
      r().dispatch(*p_up, pu, 4096 / (32 * 4), 10);
    } else {
      r().dispatch(*p_up, pu, 4096 / (32 * 4), 10);
    }
    barrier();
    if (host_bits) {
      pd.hp = hp.addr;
      pd.hstat = hstat.addr;
    }
    r().dispatch(*p_down, pd, 768 / (2 * 4));
    barrier();
    // fill=after: the copies need no barrier behind them (nothing later in this token reads the target slots, and the fence at
    // the end of the segment orders them before the next token's routers and the next host-tier loads)
    if (experts->fill_after() && !copies.empty()) record_copies();
    }
    hc_read(yout3.addr, ones, y.routed_norm, xa_f.addr, ln, 768);
    barrier();
    mv_hcw(y.latent_up, ln, y.hc_ffn_mix, y.hc_ffn_write, sh.addr);
    barrier();
    tap_block(y);
  }
  int32_t tok = -1;
  if (head) {
    hc_read(streams.addr, hc_head_read, output_norm, xa_f.addr, xh, E);
    barrier();
    if (taps_on) {
      r().barrier_transfer();
      r().copy(*xa_f.a, xa_f.off, *tapbuf.a, tapbuf.off + static_cast<size_t>(n_blocks_tap) * NS * E * 4, static_cast<size_t>(E) * 4);
      r().barrier_transfer();
    }
    mv(*p_mv, this->head, xh, logits.addr);
    r().barrier_transfer();
    PcA pa{logits.addr, result.addr, static_cast<uint32_t>(cfg.n_vocab), 0};
    r().dispatch(*p_argmax, pa, 1);
    if (logits_out) r().copy(*logits.a, logits.off, *logits_host.a, logits_host.off, static_cast<size_t>(cfg.n_vocab) * 4);
  }
  rec_ms += (now_s() - tr) * 1000.0;
  if (o.onesub) run_token();
  else submit_segment();
  if (head) {
    tok = static_cast<int32_t>(reinterpret_cast<const uint32_t*>(result.host())[0]);
    if (logits_out) std::memcpy(logits_out, logits_host.host(), static_cast<size_t>(cfg.n_vocab) * 4);
  }
  ++n_pos;
  pend = 0;   // replayed by this token's GDP dispatches
  ++tm.tokens;
  tm.record_ms += rec_ms;
  tm.host_ms += host_ms;
  tm.total_ms += (now_s() - t_start) * 1000.0;
  return tok;
}

// ---- prefill: batches of up to pb tokens, layer by layer ----------------------------------------------------------------------
// Every column runs the decode's kernels with the decode's parameters (COLS = 8 passes of nc_mv_k / nc_gdp_delta compute every column's
// words as COLS = 1 does; the attention runs per column with the decode's chunking; the routed experts are computed per pick by the
// GROUP modes of nc_moe_up / nc_moe_down with the same arithmetic and summed in pick order): the state after prefill(t, n) is the
// state after n step(t_i, false) calls, bit for bit.

void NcCore::Impl::alloc_prefill() {
  pb = static_cast<uint32_t>(std::min(o.prefill, n_ctx));
  Mem& s = *smem;
  const size_t B = pb;
  P_streams = s.alloc(B * NS * E * 4);
  P_emb = hmem->alloc(B * NS * E * 4);
  P_xf32 = s.alloc(B * E * 4);
  P_xrf = s.alloc(B * E * 4);
  P_xa = s.alloc(Cols::planar_bytes(B, E));
  P_xr = s.alloc(Cols::planar_bytes(B, E));
  P_xff = s.alloc(Cols::planar_bytes(B, E));
  P_lat = s.alloc(B * A32::bytes(768));
  P_rlog = s.alloc(B * 512 * 4);
  P_ctr = s.alloc(B * 256);
  P_ctr.a->fill_zero(P_ctr.off, B * 256);
  P_mails = hmem->alloc(B * 256);
  P_gmails = hmem->alloc(B * 256);
  std::memset(P_mails.host(), 0, B * 256);
  std::memset(P_gmails.host(), 0, B * 256);
  P_ring = s.alloc((B + RING) * GDP_CH * 4);
  P_zba = s.alloc(B * al256(GBA_ROWS * 4));
  P_go = s.alloc(Cols::planar_bytes(B, 1536));
  P_q = s.alloc(B * 4096 * 4);
  P_raw = s.alloc(B * al256(KVI_ROWS * 4));
  P_lq = s.alloc(Cols::planar_bytes(B, E));
  P_iq = s.alloc(B * 512 * 4);
  psc = static_cast<uint32_t>(std::clamp<size_t>(kScoreSlabBytes / (static_cast<size_t>(n_ctx) * 4), 1, B));
  P_score = s.alloc(static_cast<size_t>(psc) * n_ctx * 4);
  P_sel = s.alloc(B * 2048 * 4);
  P_info = s.alloc(B * 16);
  P_part = s.alloc(static_cast<size_t>(kPartCols) * MAX_CHUNKS * 16 * 260 * 4);
  dbg_part_block = static_cast<int>(env_long("RUE_M5N_PARTDBG", -1));   // debug: that block's partials kept for every column
  if (dbg_part_block >= 0) P_dbgpart = s.alloc(static_cast<size_t>(kDbgCols) * kDbgCh * 16 * 260 * 4);
  P_at = s.alloc(Cols::planar_bytes(B, 4096));
  P_hid = s.alloc(B * A32::bytes(12288));
  P_shid = s.alloc(B * A32::bytes(4096));
  P_sh = s.alloc(B * E * 4);
  P_hq = s.alloc(Cols::planar_bytes(B * ExpertStore::kUsed, 4096));
  P_yp = s.alloc(B * ExpertStore::kUsed * 768 * 4);
  P_yout = s.alloc(B * 3 * 768 * 4);
  P_yout.a->fill_zero(P_yout.off, B * 3 * 768 * 4);   // streams 1 and 2 of every column stay zero (the hc_read weights are 1, 0, 0)
  P_ln = s.alloc(Cols::planar_bytes(B, 768));
}

void NcCore::Impl::mvc(const vk::Pipeline& p1, const vk::Pipeline& p8, const Mat& m, const Cols& x, uint64_t y, uint32_t ystride, uint32_t ncols,
                       uint32_t ring_len, uint32_t pos) {
  for (uint32_t c = 0; c < ncols;) {
    const uint32_t k = ncols - c >= 8 ? 8 : 1;
    const vk::Pipeline& p = k == 8 ? p8 : p1;
    const A32 xc = x.col(c);
    PcN pc{};
    pc.xq = xc.q; pc.xd = xc.d; pc.xs = xc.s; pc.w = m.w.addr;
    pc.y = ring_len ? y : y + static_cast<uint64_t>(c) * ystride;
    pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.pos = pos + c; pc.ring_len = ring_len;
    pc.ystride = ystride; pc.xq_cs = x.cq; pc.xd_cs = x.cd; pc.xs_cs = x.cs;
    pc.sn = E; pc.rcs = NS * E;
    pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
    const uint32_t rpg = 256 / p.desc().spec.items[1].second;
    r().dispatch(p, pc, (m.rows + rpg - 1) / rpg);
    c += k;
  }
}

void NcCore::Impl::mvhc(const Mat& m, const Cols& x, const Buf& mix, const Buf& wgt, uint64_t xadd, uint32_t xadd_stride, uint64_t R, uint32_t ncols) {
  for (uint32_t c = 0; c < ncols;) {
    const uint32_t k = ncols - c >= 8 ? 8 : 1;
    const A32 xc = x.col(c);
    PcN pc{};
    pc.xq = xc.q; pc.xd = xc.d; pc.xs = xc.s; pc.w = m.w.addr; pc.y = 0;
    pc.rout = pc.rin = R + static_cast<uint64_t>(c) * NS * E * 4;
    pc.mix = mix.addr; pc.wgt = wgt.addr; pc.xadd = xadd + static_cast<uint64_t>(c) * xadd_stride;
    pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.ystride = xadd_stride;
    pc.xq_cs = x.cq; pc.xd_cs = x.cd; pc.xs_cs = x.cs;
    pc.sn = E; pc.rcs = NS * E;
    pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
    r().dispatch(k == 8 ? *p_mv_hcw8 : *p_mv_hcw, pc, (m.rows + 7) / 8);
    c += k;
  }
}

void NcCore::Impl::hc_read_cols(uint64_t R, uint32_t rcs, const Buf& rw, const Buf& gamma, uint64_t xf, const Cols& xa, uint32_t n, uint32_t ncols) {
  PcH pc{R, rw.addr, gamma.addr, xf, xa.q, xa.d, xa.s, cfg.rms_eps, rcs, n, 0};
  r().dispatch(*p_hc, pc, ncols);
}

void NcCore::Impl::prefill_batch(const int32_t* toks, uint32_t n) {
  if (taps_on) fail("prefill: taps are not supported (use step)");
  if (n == 0 || n > pb) fail("prefill: batch of %u tokens (capacity %u)", n, pb);
  if (n_pos + static_cast<int>(n) > n_ctx) fail("prefill: positions %d .. %d do not fit the context of %d", n_pos, n_pos + static_cast<int>(n) - 1, n_ctx);
  const double t_start = now_s();
  double rec_ms = 0, host_ms = 0;
  const uint32_t pos0 = static_cast<uint32_t>(n_pos);
  for (uint32_t t = 0; t < n; ++t) {
    if (toks[t] < 0 || toks[t] >= cfg.n_vocab) fail("token %d outside the vocabulary of %d", toks[t], cfg.n_vocab);
    experts->begin_token();
  }
  for (uint32_t t = 0; t < n; ++t) {   // embedding rows -> the three streams of every column
    float* x = reinterpret_cast<float*>(P_emb.host()) + static_cast<size_t>(t) * NS * E;
    const uint8_t* row = tok_embd->data + static_cast<size_t>(toks[t]) * tok_embd->row_bytes();
    if (tok_embd->type == gguf::Type::F32) {
      std::memcpy(x, row, E * 4);
    } else if (tok_embd->type == gguf::Type::Q8_0) {
      gm::dequantize_q8_0(reinterpret_cast<const gm::BlockQ8_0*>(row), x, E);   // = ggml get_rows of a Q8_0 table
    } else {
      const uint16_t* r16 = reinterpret_cast<const uint16_t*>(row);
      for (uint32_t e = 0; e < E; ++e) x[e] = gm::bf16_to_f32(r16[e]);
    }
    std::memcpy(x + E, x, E * 4);
    std::memcpy(x + 2 * E, x, E * 4);
  }
  double tr = now_s();
  r().begin();
  r().copy(*P_emb.a, P_emb.off, *P_streams.a, P_streams.off, static_cast<size_t>(n) * NS * E * 4);
  r().barrier_transfer();
  const uint64_t PS = P_streams.addr;
  const uint32_t RCS = NS * E, ZS = static_cast<uint32_t>(al256(GBA_ROWS * 4)), RAWS = static_cast<uint32_t>(al256(KVI_ROWS * 4));
  const uint32_t RP = pb + RING;   // scratch ring: slot = position mod RP holds the 3 positions before the batch and the batch
  const size_t PARTS = static_cast<size_t>(MAX_CHUNKS) * 16 * 260 * 4;
  const Cols XA = Cols::planar(P_xa.addr, pb, E), XR = Cols::planar(P_xr.addr, pb, E), XF = Cols::planar(P_xff.addr, pb, E);
  const Cols LAT = Cols::blocks(P_lat.addr, 768), GO = Cols::planar(P_go.addr, pb, 1536), LQ = Cols::planar(P_lq.addr, pb, E);
  const Cols AT = Cols::planar(P_at.addr, pb, 4096), HID = Cols::blocks(P_hid.addr, 12288), SHID = Cols::blocks(P_shid.addr, 4096);
  const Cols LN = Cols::planar(P_ln.addr, pb, 768), HQ = Cols::planar(P_hq.addr, static_cast<size_t>(pb) * ExpertStore::kUsed, 4096);
  // columns from s0 on use the sparse attention (position + 1 > idx_top_k), as step() decides per token
  const uint32_t topk = static_cast<uint32_t>(cfg.idx_top_k);
  const uint32_t s0 = pos0 + 1 > topk ? 0u : std::min<uint32_t>(n, topk - pos0);
  static const uint32_t dbg_attn = static_cast<uint32_t>(env_long("RUE_M5N_DBG_ATTN", 0));   // debug: 1 barrier after every part, 2 after every merge
  for (const Layer& y : L) {
    hc_read_cols(PS, RCS, y.hc_attn_read, y.attn_norm, P_xf32.addr, XA, E, n);
    if (y.moe) hc_read_cols(PS, RCS, y.hc_moe_read, y.pre_exp_norm, P_xrf.addr, XR, E, n);
    barrier();
    if (y.moe) {
      for (uint32_t t = 0; t < n; ++t) {
        PcR pr{};
        pr.x = P_xrf.addr + static_cast<uint64_t>(t) * E * 4; pr.w = y.gate_inp.addr; pr.logits = P_rlog.addr + static_cast<uint64_t>(t) * 2048;
        pr.bias = y.exp_probs_b.addr; pr.table = experts->table_addr(y.moe_idx); pr.mail = P_mails.addr + static_cast<uint64_t>(t) * 256;
        pr.ctr = P_ctr.addr + static_cast<uint64_t>(t) * 256; pr.dbg = 0;
        pr.nunits = E / 8; pr.row_bytes = y.gate_row_bytes; pr.rows = 512; pr.scale = cfg.router.scale;
        r().dispatch(y.gate_type == 1 ? *p_router_f32 : *p_router_bf16, pr, 512 / (256 / 32));
      }
      mvc(*p_mv_a32, *p_mv_a32_8, y.latent_down, XR, P_lat.addr, static_cast<uint32_t>(A32::bytes(768)), n);
    }
    if (y.gdp) {
      // the layer's ring holds position p at slot p mod RING: the 3 positions before the batch go to the scratch ring first
      bool cp = false;
      for (uint32_t p = pos0 >= CONV_HIST ? pos0 - CONV_HIST : 0; p < pos0; ++p) {
        r().copy(*y.ring.a, y.ring.off + static_cast<size_t>(p % RING) * GDP_CH * 4, *P_ring.a, P_ring.off + static_cast<size_t>(p % RP) * GDP_CH * 4, GDP_CH * 4);
        cp = true;
      }
      if (cp) r().barrier_transfer();
      mvc(*p_mv, *p_mv8, y.qkv, XA, P_ring.addr, GDP_CH * 4, n, RP, pos0);
      mvc(*p_mv, *p_mv8, y.gba, XA, P_zba.addr, ZS, n);
      barrier();
      for (uint32_t c = 0; c < n;) {
        const uint32_t k = n - c >= 8 ? 8 : 1;
        const A32 go = GO.col(c);
        PcG pg{};
        pg.ring = P_ring.addr; pg.z = P_zba.addr + static_cast<uint64_t>(c) * ZS; pg.ba = pg.z + 1536 * 4; pg.convw = y.conv_w.addr;
        pg.ssm_a = y.ssm_a.addr; pg.dtb = y.dt_b.addr; pg.nrm = y.ssm_norm.addr; pg.state = y.state.addr; pg.sout = y.state.addr;
        pg.oq = go.q; pg.od = go.d; pg.os = go.s;
        pg.pos0 = pos0 + c; pg.ring_len = RP; pg.ring_stride = GDP_CH; pg.z_stride = ZS / 4; pg.ba_stride = ZS / 4;
        pg.decay_min = cfg.decay_min; pg.l2_eps = 1e-6f; pg.rms_eps = cfg.rms_eps;
        r().dispatch(k == 8 ? *p_gdp8 : *p_gdp, pg, 24);
        barrier();
        c += k;
      }
      // the last RING positions back into the layer's ring for the decode
      r().barrier_transfer();
      for (uint32_t p = pos0 + n >= RING ? pos0 + n - RING : 0; p < pos0 + n; ++p)
        r().copy(*P_ring.a, P_ring.off + static_cast<size_t>(p % RP) * GDP_CH * 4, *y.ring.a, y.ring.off + static_cast<size_t>(p % RING) * GDP_CH * 4, GDP_CH * 4);
      r().barrier_transfer();
      mvhc(y.wo, GO, y.hc_attn_mix, y.hc_attn_write, zeros.addr, 0, PS, n);
      barrier();
    } else {
      mvc(*p_mv, *p_mv8, y.wq, XA, P_q.addr, 4096 * 4, n);
      mvc(*p_mv, *p_mv8, y.kvi, XA, P_raw.addr, RAWS, n);
      if (s0 < n) {
        const A32 lq = LQ.col(s0);
        PcL pl{P_xf32.addr + static_cast<uint64_t>(s0) * E * 4, y.idx_q_norm.addr, y.idx_q_norm_b.addr, 0, lq.q, lq.d, lq.s, cfg.ln_eps, E};
        r().dispatch(*p_lnorm, pl, n - s0);
        barrier();
        const Cols lqs{lq.q, lq.d, lq.s, LQ.cq, LQ.cd, LQ.cs};
        mvc(*p_mv, *p_mv8, y.idx_q_b, lqs, P_iq.addr + static_cast<uint64_t>(s0) * 2048, 2048, n - s0);
      }
      barrier();
      // cache write + indexer scores per column, in position order (a column reads the cells of the columns before it), then the
      // selection of the slab's sparse columns; P_score holds psc columns, so the batch goes slab by slab (the same results: the
      // selection reads only scores, the scores only cache cells)
      for (uint32_t c0 = 0; c0 < n; c0 += psc) {
        const uint32_t c1 = std::min(n, c0 + psc);
        for (uint32_t t = c0; t < c1; ++t) {
          const uint32_t pos = pos0 + t;
          const bool sparse = t >= s0;
          const uint64_t raw = P_raw.addr + static_cast<uint64_t>(t) * RAWS;
          PcS ps{};
          ps.iq = P_iq.addr + static_cast<uint64_t>(t) * 2048; ps.iw = raw + 640 * 4; ps.ikraw = raw + 512 * 4; ps.kraw = raw; ps.vraw = raw + 256 * 4;
          ps.lnw = y.idx_k_lnw.addr; ps.ikc = y.ikc.addr; ps.kc = y.kc.addr; ps.vc = y.vc.addr;
          ps.score = P_score.addr + static_cast<uint64_t>(t - c0) * static_cast<uint64_t>(n_ctx) * 4;
          ps.pos0 = pos; ps.score_stride = static_cast<uint32_t>(n_ctx); ps.ik_row_bytes = 256; ps.kv_row_bytes = 512; ps.cols = 1;
          ps.cells_per_wg = 128; ps.do_score = sparse ? 1 : 0;
          ps.wscale = 1.0f / std::sqrt(static_cast<float>(128 * 4)); ps.eps = cfg.ln_eps; ps.one = 1.0f; ps.zero = 0.0f;
          r().dispatch(*p_score, ps, sparse ? (pos + 1 + 127) / 128 : 1, 1);
          barrier();
        }
        const uint32_t a = std::max(s0, c0);
        if (a < c1) {
          PcSel pq{P_score.addr + static_cast<uint64_t>(a - c0) * static_cast<uint64_t>(n_ctx) * 4, P_sel.addr + static_cast<uint64_t>(a) * 2048 * 4,
                   P_info.addr + static_cast<uint64_t>(a) * 16, pos0 + a, static_cast<uint32_t>(n_ctx), 2048, 0};
          r().dispatch(*p_select, pq, 1, c1 - a);
          barrier();
        }
        dbg_slab_c0 = c0, dbg_slab_c1 = c1;
      }
      const bool dpart = y.block == dbg_part_block && n <= kDbgCols && pos0 + n <= kDbgCh * ATTN_L;
      for (uint32_t g0 = 0; g0 < n; g0 += kPartCols) {
        const uint32_t g1 = std::min(n, g0 + kPartCols);
        uint32_t nchs[kPartCols];
        auto part_at = [&](uint32_t t) {
          return dpart ? P_dbgpart.addr + static_cast<uint64_t>(t) * kDbgCh * 16 * 260 * 4 : P_part.addr + (t - g0) * PARTS;
        };
        for (uint32_t t = g0; t < g1; ++t) {
          const uint32_t pos = pos0 + t;
          const bool sparse = t >= s0;
          const uint32_t ncells = sparse ? 2048u : pos + 1;
          const uint32_t nch = std::min<uint32_t>(MAX_CHUNKS, (ncells + ATTN_L - 1) / ATTN_L);
          const uint32_t clen = (ncells + nch - 1) / nch;
          nchs[t - g0] = nch;
          if (part1_on()) continue;
          PcP pp{P_q.addr + static_cast<uint64_t>(t) * 16384, y.kc.addr, y.vc.addr, P_sel.addr + static_cast<uint64_t>(t) * 2048 * 4,
                 part_at(t), pos, 512, sparse ? 2u : 0u, clen, 2048, 2048, 1.0f / 16.0f, 1.0f};
          r().dispatch(*p_part, pp, nch, 1);
          if (dbg_attn & 1u) barrier();
        }
        if (part1_on()) {   // the whole group in one dispatch (mode 3: the shader picks dense / sparse and the chunks per column)
          PcP pp{P_q.addr + static_cast<uint64_t>(g0) * 16384, y.kc.addr, y.vc.addr, P_sel.addr + static_cast<uint64_t>(g0) * 2048 * 4,
                 part_at(g0), pos0 + g0, 512, 3u, ATTN_L, 2048, 2048, 1.0f / 16.0f, 1.0f};
          r().dispatch(*p_part, pp, dpart ? kDbgCh : MAX_CHUNKS, g1 - g0);
        }
        barrier();
        for (uint32_t t = g0; t < g1; ++t) {
          const A32 at = AT.col(t);
          PcM pm{part_at(t), 0, at.q, at.d, at.s, nchs[t - g0], 1.0f};
          r().dispatch(*p_merge, pm, 16, 1);
          if (dbg_attn & 2u) barrier();
        }
        barrier();
      }
      mvhc(y.wo, AT, y.hc_attn_mix, y.hc_attn_write, zeros.addr, 0, PS, n);
      barrier();
    }
    if (!y.ffn) continue;
    hc_read_cols(PS, RCS, y.hc_ffn_read, y.ffn_norm, P_xf32.addr, XF, E, n);
    barrier();
    if (y.dense) {
      mvc(*p_mv_relu2_a32, *p_mv_relu2_a32_8, y.ffn_up, XF, P_hid.addr, static_cast<uint32_t>(A32::bytes(12288)), n);
      barrier();
      mvhc(y.ffn_down, HID, y.hc_ffn_mix, y.hc_ffn_write, zeros.addr, 0, PS, n);
      barrier();
      continue;
    }
    mvc(*p_mv_relu2_a32, *p_mv_relu2_a32_8, y.up_sh, XF, P_shid.addr, static_cast<uint32_t>(A32::bytes(4096)), n);
    barrier();
    mvc(*p_mv, *p_mv8, y.down_sh, SHID, P_sh.addr, E * 4, n);
    // end of the segment: the routers' mails of the whole batch; the store makes every pick readable, the host groups the picks
    rec_ms += (now_s() - tr) * 1000.0;
    submit_segment();
    static const bool pfdbg = env_flag("RUE_M5N_PFDBG");
    if (pfdbg) {   // debug (rue-ncgpu det): what this segment and the MoE tail of the previous MoE layer left, 6 hashes per MoE layer
      const size_t N = n;
      tm.pflog.push_back(dev_hash(P_streams, 0, N * NS * E * 4));
      tm.pflog.push_back(dev_hash(P_mails, 0, N * 256));
      tm.pflog.push_back(dev_hash(P_lat, 0, N * A32::bytes(768)));
      tm.pflog.push_back(dev_hash(P_hq, 0, N * ExpertStore::kUsed * 4096));   // q plane of the previous layer's hidden
      tm.pflog.push_back(dev_hash(P_yp, 0, N * ExpertStore::kUsed * 768 * 4));
      tm.pflog.push_back(dev_hash(P_yout, 0, N * 3 * 768 * 4));
      tm.pflog.push_back(dev_hash(P_go, 0, N * 1536));   // q plane of this segment's GDP output (if its block is GDP)
      tm.pflog.push_back(dev_hash(P_at, 0, N * 4096));   // q plane of the last MQA attention output
      tm.pflog.push_back(dev_hash(P_q, 0, N * 16384));   // the last MQA layer's queries
      tm.pflog.push_back(dev_hash(P_raw, 0, N * RAWS));   // its k, v, indexer raw projections
      tm.pflog.push_back(dev_hash(P_xa, 0, N * E));     // q plane of the last attention input
      static const bool pfat = env_flag("RUE_M5N_PFAT");
      if (pfat) {
        tm.pfat.emplace_back();
        dev_read(P_at, 0, N * 4096, tm.pfat.back());
      }
    }
    const double th = now_s();
    const uint32_t* ms = reinterpret_cast<const uint32_t*>(P_mails.host());
    experts->prepare_batch(y.moe_idx, ms, n);
    {   // grouped mails: the 10 n picks sorted by expert (then token, pick), ten per mail
      const uint32_t U = ExpertStore::kUsed;
      uint32_t cnt[ExpertStore::kExperts + 1] = {};
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t j = 0; j < U; ++j) ++cnt[ms[t * 64 + j] + 1];
      for (uint32_t e = 0; e < ExpertStore::kExperts; ++e) cnt[e + 1] += cnt[e];
      std::vector<uint32_t> order(static_cast<size_t>(n) * U);
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t j = 0; j < U; ++j) order[cnt[ms[t * 64 + j]]++] = t * U + j;
      uint32_t* g = reinterpret_cast<uint32_t*>(P_gmails.host());
      for (uint32_t p = 0; p < n * U; ++p) {
        const uint32_t pair = order[p], t = pair / U, jj = pair % U, j = p % U;
        uint32_t* w = g + static_cast<size_t>(p / U) * 64;
        w[j] = ms[t * 64 + jj];
        w[10 + j] = ms[t * 64 + 10 + jj];
        w[20 + j] = ms[t * 64 + 20 + jj];
        w[33 + j] = t;
        w[43 + j] = pair;
      }
    }
    host_ms += (now_s() - th) * 1000.0;
    tr = now_s();
    r().begin();
    PcU pu{};
    pu.mail = P_gmails.addr; pu.aq = LAT.q; pu.ad = LAT.d; pu.oq = HQ.q; pu.od = HQ.d; pu.os = HQ.s; pu.mode = 0; pu.pad = 1;
    pu.host_stride = static_cast<uint32_t>(A32::bytes(768)); pu.hdir = experts->hdir_addr(y.moe_idx); pu.pdir = experts->pdir_addr();
    r().dispatch(*p_up, pu, 4096 / (32 * 4), ExpertStore::kUsed * n);
    barrier();
    PcD pd{};
    pd.mail = P_gmails.addr; pd.hq = HQ.q; pd.hd = HQ.d; pd.yout = P_yp.addr; pd.down_off = static_cast<uint32_t>(ExpertStore::down_off());
    pd.pad = 1; pd.hdir = pu.hdir; pd.pdir = pu.pdir;
    r().dispatch(*p_down, pd, 768 / (2 * 4), n);
    barrier();
    PcD pk{};
    pk.mail = P_mails.addr; pk.hp = P_yp.addr; pk.yout = P_yout.addr; pk.host_stride = 3 * 768 * 4; pk.pad = 2; pk.hdir = pu.hdir; pk.pdir = pu.pdir;
    r().dispatch(*p_down, pk, 768 / (2 * 4), n);
    barrier();
    hc_read_cols(P_yout.addr, 3 * 768, ones, y.routed_norm, P_xf32.addr, LN, 768, n);
    barrier();
    mvhc(y.latent_up, LN, y.hc_ffn_mix, y.hc_ffn_write, P_sh.addr, E * 4, PS, n);
    barrier();
  }
  rec_ms += (now_s() - tr) * 1000.0;
  submit_segment();
  static const bool pfdbg_end = env_flag("RUE_M5N_PFDBG");
  if (pfdbg_end) {
    const size_t N = n;
    tm.pflog.push_back(dev_hash(P_streams, 0, N * NS * E * 4));
    tm.pflog.push_back(0);
    tm.pflog.push_back(0);
    tm.pflog.push_back(dev_hash(P_hq, 0, N * ExpertStore::kUsed * 4096));
    tm.pflog.push_back(dev_hash(P_yp, 0, N * ExpertStore::kUsed * 768 * 4));
    tm.pflog.push_back(dev_hash(P_yout, 0, N * 3 * 768 * 4));
    tm.pflog.push_back(dev_hash(P_go, 0, N * 1536));
    tm.pflog.push_back(dev_hash(P_at, 0, N * 4096));
    tm.pflog.push_back(dev_hash(P_q, 0, N * 16384));
    tm.pflog.push_back(dev_hash(P_raw, 0, N * RAWS));
    tm.pflog.push_back(dev_hash(P_xa, 0, N * E));
  }
  dbg_pf_pos0 = pos0, dbg_pf_n = n;
  n_pos += static_cast<int>(n);
  tm.tokens += n;
  tm.record_ms += rec_ms;
  tm.host_ms += host_ms;
  tm.total_ms += (now_s() - t_start) * 1000.0;
}

void NcCore::Impl::prefill(const int32_t* toks, int n) {
  if (n <= 0) return;
  if (win_open) fail("prefill: a verify window waits for accept()");
  if (pend && pb) flush_pending();
  if (!pb) {
    for (int i = 0; i < n; ++i) step(toks[i], false, nullptr);
    return;
  }
  for (int i = 0; i < n;) {
    const uint32_t k = static_cast<uint32_t>(std::min<int>(n - i, static_cast<int>(pb)));
    prefill_batch(toks + i, k);
    i += static_cast<int>(k);
  }
  if (o.reseed) experts->reseed();   // the batches filled nothing: the prompt's most picked experts go into VRAM now (the card is idle)
}

// ---- speculative verify windows ------------------------------------------------------------------------------------------------
// window(t, n): the n tokens at positions pos() .. pos() + n - 1 in ONE submit, layer by layer as prefill_batch does for the
// dense parts and the attention (the same kernels with the same parameters per column), the routed experts per column with the
// decode's kernels, host jobs and events (step(), onesub), the head on every column. So column c's logits are bit for bit those
// of step(t_c) after step(t_0) .. step(t_{c-1}). The GDP state is not written (flags bit 0); every column's replay inputs go to
// W_store[wcur]; accept(a) keeps columns 0 .. a-1.

void NcCore::Impl::alloc_window() {
  Mem& s = *smem;
  const size_t B = WM, V = static_cast<size_t>(cfg.n_vocab);
  const uint32_t ZS = static_cast<uint32_t>(al256(GBA_ROWS * 4)), RAWS = static_cast<uint32_t>(al256(KVI_ROWS * 4));
  const size_t PARTS = static_cast<size_t>(MAX_CHUNKS) * 16 * 260 * 4;
  W_streams = s.alloc(B * NS * E * 4);
  W_emb = hmem->alloc(B * NS * E * 4);
  W_xf32 = s.alloc(B * E * 4);
  W_xrf = s.alloc(B * E * 4);
  W_xa = s.alloc(Cols::planar_bytes(B, E));
  W_xr = s.alloc(Cols::planar_bytes(B, E));
  W_xff = s.alloc(Cols::planar_bytes(B, E));
  W_lat = mmem->alloc(B * A32::bytes(768));   // the host workers read the latents (as lat_a in the decode)
  W_rlog = s.alloc(B * 512 * 4);
  W_ctr = s.alloc(B * 256);
  W_ctr.a->fill_zero(W_ctr.off, B * 256);
  W_mails = mmem->alloc(B * std::max<size_t>(moe_blocks.size(), 1) * 256);
  std::memset(W_mails.host(), 0, W_mails.bytes);
  W_zba = s.alloc(B * ZS);
  W_go = s.alloc(Cols::planar_bytes(B, 1536));
  W_q = s.alloc(B * 4096 * 4);
  W_raw = s.alloc(B * RAWS);
  W_lq = s.alloc(Cols::planar_bytes(B, E));
  W_iq = s.alloc(B * 512 * 4);
  W_score = s.alloc(B * static_cast<size_t>(n_ctx) * 4);
  W_sel = s.alloc(B * 2048 * 4);
  W_info = s.alloc(B * 16);
  W_part = s.alloc(B * PARTS);
  W_at = s.alloc(Cols::planar_bytes(B, 4096));
  W_hid = s.alloc(B * A32::bytes(12288));
  W_shid = s.alloc(B * A32::bytes(4096));
  W_sh = s.alloc(B * E * 4);
  W_oq = s.alloc(B * 10 * 4096);
  W_od = s.alloc(B * 10 * 128 * 4);
  W_os = s.alloc(B * 10 * 256 * 4);
  W_yout = s.alloc(B * 3 * 768 * 4);
  W_yout.a->fill_zero(W_yout.off, B * 3 * 768 * 4);   // streams 1 and 2 of every column stay zero (as yout3)
  W_ln = s.alloc(Cols::planar_bytes(B, 768));
  W_xh = s.alloc(Cols::planar_bytes(B, E));
  W_hn = s.alloc(B * E * 4);
  W_logits = s.alloc(B * V * 4);
  W_result = hmem->alloc(B * 16);
  W_logits_host = hmem->alloc(B * V * 4);
  W_hp = hmem->alloc(B * 10 * 768 * 4);
  W_hstat = hmem->alloc(B * 256);
  W_jstat = hmem->alloc(B * 256);
  std::memset(W_hstat.host(), 0, B * 256);
  std::memset(W_jstat.host(), 0, B * 256);
  for (Buf& b : W_store) b = s.alloc(std::max(n_gdp, 1) * B * STORE_COL * 4);
}

void NcCore::Impl::window_pipes() {
  if (pw_mv[WM]) return;
  auto get = [&](const char* sh, std::initializer_list<std::pair<uint32_t, uint32_t>> spec) -> const vk::Pipeline* {
    vk::PipelineDesc d;
    d.shader = sh;
    for (auto& kv : spec) d.spec.set(kv.first, kv.second);
    d.subgroup = 32;
    return &pipes->get(d);
  };
  for (uint32_t c = 1; c <= WM; ++c) {
    pw_mv[c] = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, c}, {4, 1}, {5, 0}, {9, 0}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
    pw_relu[c] = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, c}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 1}, {12, 0}, {13, 0}, {16, 0}});
    pw_a32[c] = get("nc_mv_k", {{0, 256}, {1, 8}, {2, 0}, {3, c}, {4, 1}, {5, 0}, {9, 1}, {10, 0}, {11, 0}, {12, 0}, {13, 0}, {16, 0}});
    pw_hcw[c] = get("nc_mv_k", {{0, 256}, {1, 32}, {2, 0}, {3, c}, {4, 1}, {5, 0}, {9, 0}, {10, 1}, {11, 0}, {12, 1}, {13, 1}, {16, 0}});
    pw_gdp[c] = get("nc_gdp_delta", {{0, 512}, {1, c}, {2, 1}, {3, 4}, {6, 1}});
  }
}

void NcCore::Impl::mvw(const vk::Pipeline* const* pk, const Mat& m, const Cols& x, uint64_t y, uint32_t ystride, uint32_t n,
                       uint32_t ring_len, uint32_t pos) {
  const vk::Pipeline& p = *pk[n];
  const A32 xc = x.col(0);
  PcN pc{};
  pc.xq = xc.q; pc.xd = xc.d; pc.xs = xc.s; pc.w = m.w.addr; pc.y = y;
  pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.pos = pos; pc.ring_len = ring_len;
  pc.ystride = ystride; pc.xq_cs = x.cq; pc.xd_cs = x.cd; pc.xs_cs = x.cs;
  pc.sn = E; pc.rcs = NS * E;
  pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
  const uint32_t rpg = 256 / p.desc().spec.items[1].second;
  r().dispatch(p, pc, (m.rows + rpg - 1) / rpg);
}

void NcCore::Impl::mvhcw(const Mat& m, const Cols& x, const Buf& mix, const Buf& wgt, uint64_t xadd, uint32_t xadd_stride, uint64_t R, uint32_t n) {
  const A32 xc = x.col(0);
  PcN pc{};
  pc.xq = xc.q; pc.xd = xc.d; pc.xs = xc.s; pc.w = m.w.addr; pc.y = 0;
  pc.rout = pc.rin = R;
  pc.mix = mix.addr; pc.wgt = wgt.addr; pc.xadd = xadd;
  pc.rows = m.rows; pc.nunits = m.K / 64; pc.row_bytes = m.row_bytes; pc.ystride = xadd_stride;
  pc.xq_cs = x.cq; pc.xd_cs = x.cd; pc.xs_cs = x.cs;
  pc.sn = E; pc.rcs = NS * E;
  pc.rl = 16.0f; pc.rli = 1.0f / 16.0f;
  r().dispatch(*pw_hcw[n], pc, (m.rows + 7) / 8);
}

// host jobs for the misses of n columns of one MoE layer (host_job per column: private mail, partials and status of column c),
// posted together, the serial word written once (nc_hostmoe double-buffers its hidden vectors by job parity: back-to-back jobs
// no longer race, nc_hostmoe_test "back-to-back").
void NcCore::Impl::host_jobs(int moe_idx, uint32_t n) {
  const double tw = now_s();
  using namespace nc::hostmoe;
  uint32_t* sq = reinterpret_cast<uint32_t*>(seqw.host());
  uint32_t seen[WM * ExpertStore::kUsed];
  uint32_t n_seen = 0;
  uint32_t wants[WM] = {};
  bool any = false;
  // every column's job is posted first, then the serial word: the workers run them back to back (nc_hostmoe keeps two
  // hidden-vector sets by job parity, so a job may start while the one before it finishes its down rows)
  for (uint32_t c = 0; c < n; ++c) {
    const uint32_t* mail = reinterpret_cast<const uint32_t*>(W_mails.host() + (static_cast<size_t>(c) * moe_blocks.size() + moe_idx) * 256);
    uint32_t* fm = reinterpret_cast<uint32_t*>(W_jstat.host() + static_cast<size_t>(c) * 256);
    uint32_t* hst = reinterpret_cast<uint32_t*>(W_hstat.host() + static_cast<size_t>(c) * 256);
    const uint8_t* ptrs[ExpertStore::kUsed] = {};
    const uint8_t* lo = nullptr;
    for (uint32_t j = 0; j < ExpertStore::kUsed; ++j) {
      if (mail[20 + j] != ExpertStore::kMiss) continue;
      ptrs[j] = experts->host_ptr(moe_idx, static_cast<int>(mail[j]));
      if (ptrs[j] && (!lo || ptrs[j] < lo)) lo = ptrs[j];
    }
    uint32_t want = 0;
    for (uint32_t j = 0; j < ExpertStore::kUsed; ++j) {
      fm[j] = 0;
      if (!ptrs[j]) continue;
      const uint64_t d = static_cast<uint64_t>(ptrs[j] - lo);
      if (d % 64 != 0 || d / 64 >= 0xFFFFFFFFull) continue;
      fm[j] = static_cast<uint32_t>(d / 64);
      want |= 1u << j;
      ++tm.window_misses;
      if (std::find(seen, seen + n_seen, mail[j]) == seen + n_seen) {   // the overlap a shared job could save
        seen[n_seen++] = mail[j];
        ++tm.window_miss_union;
      }
    }
    fm[30] = want;
    fm[63] = 0;
    *hst = 0;
    if (!want) continue;
    const uint8_t* lat = W_lat.host() + static_cast<size_t>(c) * A32::bytes(768);
    HostMoeJob jb;
    jb.mail = fm;
    jb.seq = sq;
    jb.seq_value = seq_n + 1;
    jb.aq = reinterpret_cast<const int8_t*>(lat);
    jb.ad = reinterpret_cast<const float*>(lat + al256(768));
    jb.host = lo;
    jb.host_stride = 64;
    jb.n_experts = 0xFFFFFFFFu;
    jb.down_off = static_cast<uint32_t>(ExpertStore::down_off());
    jb.type = 0;
    jb.allow = want;
    jb.hp = reinterpret_cast<float*>(W_hp.host() + static_cast<size_t>(c) * 10 * 768 * 4);
    jb.hstat = &fm[63];
    if (!workers->post(jb)) fail("host expert workers: the job ring is full");
    wants[c] = want;
    any = true;
  }
  if (any) {
    __atomic_store_n(sq, ++seq_n, __ATOMIC_RELEASE);
    if (!workers->wait_completed(workers->posted(), 10000)) fail("host expert workers: no answer within 10 s");
    for (uint32_t c = 0; c < n; ++c) {
      if (!wants[c]) continue;
      const uint32_t* fm = reinterpret_cast<const uint32_t*>(W_jstat.host() + static_cast<size_t>(c) * 256);
      const uint32_t bits = __atomic_load_n(&fm[63], __ATOMIC_ACQUIRE) & wants[c];
      *reinterpret_cast<uint32_t*>(W_hstat.host() + static_cast<size_t>(c) * 256) = bits;
      tm.host_experts += static_cast<uint64_t>(__builtin_popcount(bits));
    }
  }
  tm.hostmoe_ms += (now_s() - tw) * 1000.0;
}

void NcCore::Impl::run_window(uint32_t n) {
  barrier_host();
  r().end();
  for (VkEvent e : evs) RUE_VK(vkResetEvent(ctx->device(), e));
  g_ev_dev.store(ctx->device());
  g_evs.store(&evs);
  const double t0 = now_s();
  sub->submit_after(r(), experts->copy_semaphore(), experts->pending_copies());
  try {
    for (const Layer& y : L) {
      if (!y.moe) continue;
      const uint32_t* mw = reinterpret_cast<const uint32_t*>(W_mails.host() + static_cast<size_t>(y.moe_idx) * 256);   // column 0
      const double tw = now_s();
      for (uint64_t spin = 0; __atomic_load_n(&mw[63], __ATOMIC_ACQUIRE) != tok_serial; ++spin) {
        if ((spin & 1023) == 1023 && now_s() - tw > 5.0) fail("window: the mail of MoE block %d did not arrive within 5 s", y.block);
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
      const double th = now_s();
      tm.mail_ms += (th - tw) * 1000.0;
      for (uint32_t c = 0; c < n; ++c) {
        uint32_t* mail = reinterpret_cast<uint32_t*>(W_mails.host() + (static_cast<size_t>(c) * moe_blocks.size() + y.moe_idx) * 256);
        copies.clear();
        experts->on_mail(y.moe_idx, mail, copies);
        if (!copies.empty() || experts->take_gpu_wait() != 0)
          fail("window: the expert store asked for card work inside the window (copies %zu)", copies.size());
      }
      tm.host_ms += (now_s() - th) * 1000.0;
      host_jobs(y.moe_idx, n);
      __builtin_ia32_sfence();
      RUE_VK(vkSetEvent(ctx->device(), evs[static_cast<size_t>(y.moe_idx)]));
    }
  } catch (...) {
    set_all_events();
    try {
      sub->wait(vk::Submitter::Wait::Block, 20.0);
    } catch (...) {
    }
    g_evs.store(nullptr);
    throw;
  }
  sub->wait(vk::Submitter::Wait::Poll, 120.0);
  g_evs.store(nullptr);
  tm.wait_ms += (now_s() - t0) * 1000.0;
  ++tm.segments;
  rec_i ^= 1;
}

void NcCore::Impl::window(const int32_t* toks, uint32_t n, int32_t* am, float* logits_out) {
  if (!o.onesub || !workers) fail("window: needs one submit and host workers (RUE_M5N_ONESUB=1, RUE_M5N_HOSTMOE=1, the defaults)");
  if (win_open) fail("window: the previous window waits for accept()");
  if (n == 0 || n > WM) fail("window: %u columns (1 .. %u)", n, WM);
  if (n_pos + static_cast<int>(n) > n_ctx) fail("window: positions %d .. %d do not fit the context of %d", n_pos, n_pos + static_cast<int>(n) - 1, n_ctx);
  window_pipes();
  const double t_start = now_s();
  const uint32_t pos0 = static_cast<uint32_t>(n_pos);
  const size_t NM = moe_blocks.size();
  for (uint32_t t = 0; t < n; ++t) {
    if (toks[t] < 0 || toks[t] >= cfg.n_vocab) fail("token %d outside the vocabulary of %d", toks[t], cfg.n_vocab);
    experts->begin_token();
  }
  if (++tok_serial == 0) tok_serial = 1;
  for (uint32_t t = 0; t < n; ++t) {   // embedding rows -> the three streams of every column
    float* x = reinterpret_cast<float*>(W_emb.host()) + static_cast<size_t>(t) * NS * E;
    const uint8_t* row = tok_embd->data + static_cast<size_t>(toks[t]) * tok_embd->row_bytes();
    if (tok_embd->type == gguf::Type::F32) {
      std::memcpy(x, row, E * 4);
    } else if (tok_embd->type == gguf::Type::Q8_0) {
      gm::dequantize_q8_0(reinterpret_cast<const gm::BlockQ8_0*>(row), x, E);
    } else {
      const uint16_t* r16 = reinterpret_cast<const uint16_t*>(row);
      for (uint32_t e = 0; e < E; ++e) x[e] = gm::bf16_to_f32(r16[e]);
    }
    std::memcpy(x + E, x, E * 4);
    std::memcpy(x + 2 * E, x, E * 4);
  }
  const double tr = now_s();
  r().begin();
  r().copy(*W_emb.a, W_emb.off, *W_streams.a, W_streams.off, static_cast<size_t>(n) * NS * E * 4);
  r().barrier_transfer();
  const uint64_t PS = W_streams.addr;
  const uint32_t RCS = NS * E, ZS = static_cast<uint32_t>(al256(GBA_ROWS * 4)), RAWS = static_cast<uint32_t>(al256(KVI_ROWS * 4));
  const size_t PARTS = static_cast<size_t>(MAX_CHUNKS) * 16 * 260 * 4;
  const Cols XA = Cols::planar(W_xa.addr, WM, E), XR = Cols::planar(W_xr.addr, WM, E), XF = Cols::planar(W_xff.addr, WM, E);
  const Cols LAT = Cols::blocks(W_lat.addr, 768), GO = Cols::planar(W_go.addr, WM, 1536), LQ = Cols::planar(W_lq.addr, WM, E);
  const Cols AT = Cols::planar(W_at.addr, WM, 4096), HID = Cols::blocks(W_hid.addr, 12288), SHID = Cols::blocks(W_shid.addr, 4096);
  const Cols LN = Cols::planar(W_ln.addr, WM, 768), XH = Cols::planar(W_xh.addr, WM, E);
  const uint32_t topk = static_cast<uint32_t>(cfg.idx_top_k);
  const uint32_t s0 = pos0 + 1 > topk ? 0u : std::min<uint32_t>(n, topk - pos0);   // first column with sparse attention
  auto mail_addr = [&](uint32_t c, int moe_idx) { return W_mails.addr + (static_cast<uint64_t>(c) * NM + moe_idx) * 256; };
  const uint32_t tcol = std::min<uint32_t>(static_cast<uint32_t>(env_long("RUE_M5N_WTAP_COL", 0)), n - 1);   // taps: this column
  auto tap_block = [&](const Layer& y) {
    if (!taps_on) return;
    r().barrier_transfer();
    r().copy(*W_streams.a, W_streams.off + static_cast<size_t>(tcol) * NS * E * 4, *tapbuf.a,
             tapbuf.off + static_cast<size_t>(y.block) * NS * E * 4, static_cast<size_t>(NS) * E * 4);
    r().barrier_transfer();
  };
  for (const Layer& y : L) {
    hc_read_cols(PS, RCS, y.hc_attn_read, y.attn_norm, W_xf32.addr, XA, E, n);
    if (y.moe) hc_read_cols(PS, RCS, y.hc_moe_read, y.pre_exp_norm, W_xrf.addr, XR, E, n);
    barrier();
    if (y.moe) {
      for (uint32_t t = 0; t < n; ++t) {
        PcR pr{};
        pr.x = W_xrf.addr + static_cast<uint64_t>(t) * E * 4; pr.w = y.gate_inp.addr; pr.logits = W_rlog.addr + static_cast<uint64_t>(t) * 2048;
        pr.bias = y.exp_probs_b.addr; pr.table = experts->table_addr(y.moe_idx); pr.mail = mail_addr(t, y.moe_idx);
        pr.ctr = W_ctr.addr + static_cast<uint64_t>(t) * 256; pr.dbg = 0;
        pr.nunits = E / 8; pr.row_bytes = y.gate_row_bytes; pr.rows = 512; pr.scale = cfg.router.scale;
        r().dispatch(y.gate_type == 1 ? *p_router_f32 : *p_router_bf16, pr, 512 / (256 / 32));
      }
      mvw(pw_a32, y.latent_down, XR, W_lat.addr, static_cast<uint32_t>(A32::bytes(768)), n);
      // the serial word in column 0's mail after every column's router and latent (the host reads all columns when it sees it)
      r().barrier_transfer();
      r().fill_u32(*W_mails.a, W_mails.off + static_cast<size_t>(y.moe_idx) * 256 + 63 * 4, 4, tok_serial);
      r().barrier_transfer();
    }
    if (y.gdp) {
      mvw(pw_mv, y.qkv, XA, y.ring.addr, GDP_CH * 4, n, RING, pos0);
      mvw(pw_mv, y.gba, XA, W_zba.addr, ZS, n);
      barrier();
      const A32 go = GO.col(0);
      PcG pg{};
      pg.ring = y.ring.addr; pg.z = W_zba.addr; pg.ba = W_zba.addr + 1536 * 4; pg.convw = y.conv_w.addr; pg.ssm_a = y.ssm_a.addr;
      pg.dtb = y.dt_b.addr; pg.nrm = y.ssm_norm.addr; pg.state = y.state.addr; pg.sout = y.state.addr;
      pg.oq = go.q; pg.od = go.d; pg.os = go.s;
      pg.pos0 = pos0; pg.ring_len = RING; pg.ring_stride = GDP_CH; pg.z_stride = ZS / 4; pg.ba_stride = ZS / 4;
      pg.decay_min = cfg.decay_min; pg.l2_eps = 1e-6f; pg.rms_eps = cfg.rms_eps;
      pg.store = store_addr(wcur, y);
      pg.flags = 1;   // the window's own columns do not touch the state
      if (pend) {     // the accepted columns of the previous window: replayed and written back first (flags bit 1)
        pg.replay = store_addr(wcur ^ 1, y);
        pg.n_replay = pend;
        pg.flags |= 2;
      }
      r().dispatch(*pw_gdp[n], pg, 24);
      barrier();
      mvhcw(y.wo, GO, y.hc_attn_mix, y.hc_attn_write, zeros.addr, 0, PS, n);
      barrier();
    } else {
      mvw(pw_mv, y.wq, XA, W_q.addr, 4096 * 4, n);
      mvw(pw_mv, y.kvi, XA, W_raw.addr, RAWS, n);
      if (s0 < n) {
        const A32 lq = LQ.col(s0);
        PcL pl{W_xf32.addr + static_cast<uint64_t>(s0) * E * 4, y.idx_q_norm.addr, y.idx_q_norm_b.addr, 0, lq.q, lq.d, lq.s, cfg.ln_eps, E};
        r().dispatch(*p_lnorm, pl, n - s0);
        barrier();
        const Cols lqs{lq.q, lq.d, lq.s, LQ.cq, LQ.cd, LQ.cs};
        mvw(pw_mv, y.idx_q_b, lqs, W_iq.addr + static_cast<uint64_t>(s0) * 2048, 2048, n - s0);
      }
      barrier();
      for (uint32_t t = 0; t < n; ++t) {   // cache write + indexer scores per column, in position order
        const uint32_t pos = pos0 + t;
        const bool sparse = t >= s0;
        const uint64_t raw = W_raw.addr + static_cast<uint64_t>(t) * RAWS;
        PcS ps{};
        ps.iq = W_iq.addr + static_cast<uint64_t>(t) * 2048; ps.iw = raw + 640 * 4; ps.ikraw = raw + 512 * 4; ps.kraw = raw; ps.vraw = raw + 256 * 4;
        ps.lnw = y.idx_k_lnw.addr; ps.ikc = y.ikc.addr; ps.kc = y.kc.addr; ps.vc = y.vc.addr;
        ps.score = W_score.addr + static_cast<uint64_t>(t) * static_cast<uint64_t>(n_ctx) * 4;
        ps.pos0 = pos; ps.score_stride = static_cast<uint32_t>(n_ctx); ps.ik_row_bytes = 256; ps.kv_row_bytes = 512; ps.cols = 1;
        ps.cells_per_wg = 128; ps.do_score = sparse ? 1 : 0;
        ps.wscale = 1.0f / std::sqrt(static_cast<float>(128 * 4)); ps.eps = cfg.ln_eps; ps.one = 1.0f; ps.zero = 0.0f;
        r().dispatch(*p_score, ps, sparse ? (pos + 1 + 127) / 128 : 1, 1);
        barrier();
      }
      if (s0 < n) {
        PcSel pq{W_score.addr + static_cast<uint64_t>(s0) * static_cast<uint64_t>(n_ctx) * 4, W_sel.addr + static_cast<uint64_t>(s0) * 2048 * 4,
                 W_info.addr + static_cast<uint64_t>(s0) * 16, pos0 + s0, static_cast<uint32_t>(n_ctx), 2048, 0};
        r().dispatch(*p_select, pq, 1, n - s0);
        barrier();
      }
      uint32_t nchs[WM];
      for (uint32_t t = 0; t < n; ++t) {
        const uint32_t pos = pos0 + t;
        const bool sparse = t >= s0;
        const uint32_t ncells = sparse ? 2048u : pos + 1;
        const uint32_t nch = std::min<uint32_t>(MAX_CHUNKS, (ncells + ATTN_L - 1) / ATTN_L);
        const uint32_t clen = (ncells + nch - 1) / nch;
        nchs[t] = nch;
        if (part1_on()) continue;
        PcP pp{W_q.addr + static_cast<uint64_t>(t) * 16384, y.kc.addr, y.vc.addr, W_sel.addr + static_cast<uint64_t>(t) * 2048 * 4,
               W_part.addr + t * PARTS, pos, 512, sparse ? 2u : 0u, clen, 2048, 2048, 1.0f / 16.0f, 1.0f};
        r().dispatch(*p_part, pp, nch, 1);
      }
      if (part1_on()) {   // all columns in one dispatch (mode 3), as in prefill_batch
        PcP pp{W_q.addr, y.kc.addr, y.vc.addr, W_sel.addr, W_part.addr, pos0, 512, 3u, ATTN_L, 2048, 2048, 1.0f / 16.0f, 1.0f};
        r().dispatch(*p_part, pp, MAX_CHUNKS, n);
      }
      barrier();
      for (uint32_t t = 0; t < n; ++t) {
        const A32 at = AT.col(t);
        PcM pm{W_part.addr + t * PARTS, 0, at.q, at.d, at.s, nchs[t], 1.0f};
        r().dispatch(*p_merge, pm, 16, 1);
      }
      barrier();
      mvhcw(y.wo, AT, y.hc_attn_mix, y.hc_attn_write, zeros.addr, 0, PS, n);
      barrier();
    }
    if (!y.ffn) { tap_block(y); continue; }
    hc_read_cols(PS, RCS, y.hc_ffn_read, y.ffn_norm, W_xf32.addr, XF, E, n);
    barrier();
    if (y.dense) {
      mvw(pw_relu, y.ffn_up, XF, W_hid.addr, static_cast<uint32_t>(A32::bytes(12288)), n);
      barrier();
      mvhcw(y.ffn_down, HID, y.hc_ffn_mix, y.hc_ffn_write, zeros.addr, 0, PS, n);
      barrier();
      tap_block(y);
      continue;
    }
    mvw(pw_relu, y.up_sh, XF, W_shid.addr, static_cast<uint32_t>(A32::bytes(4096)), n);
    barrier();
    mvw(pw_mv, y.down_sh, SHID, W_sh.addr, E * 4, n);
    barrier();
    // routed experts per column with the decode's kernels: hits, the host's event, the misses it left, the down rows
    PcU pu[WM];
    PcD pd[WM];
    for (uint32_t t = 0; t < n; ++t) {
      const A32 lat = LAT.col(t);
      pu[t] = PcU{};
      pu[t].mail = mail_addr(t, y.moe_idx); pu[t].aq = lat.q; pu[t].ad = lat.d;
      pu[t].oq = W_oq.addr + static_cast<uint64_t>(t) * 10 * 4096; pu[t].od = W_od.addr + static_cast<uint64_t>(t) * 10 * 128 * 4;
      pu[t].os = W_os.addr + static_cast<uint64_t>(t) * 10 * 256 * 4;
      pu[t].hstat = W_hstat.addr + static_cast<uint64_t>(t) * 256;
      pu[t].hdir = experts->hdir_addr(y.moe_idx); pu[t].pdir = experts->pdir_addr();
      pu[t].mode = 1;
      r().dispatch(*p_up, pu[t], 4096 / (32 * 4), 10);
    }
    r().wait_host_event(evs[static_cast<size_t>(y.moe_idx)]);
    for (uint32_t t = 0; t < n; ++t) {
      pu[t].mode = 2;
      r().dispatch(*p_up, pu[t], 4096 / (32 * 4), 10);
    }
    barrier();
    for (uint32_t t = 0; t < n; ++t) {
      pd[t] = PcD{};
      pd[t].mail = pu[t].mail; pd[t].hq = pu[t].oq; pd[t].hd = pu[t].od;
      pd[t].yout = W_yout.addr + static_cast<uint64_t>(t) * 3 * 768 * 4;
      pd[t].down_off = static_cast<uint32_t>(ExpertStore::down_off()); pd[t].hdir = pu[t].hdir; pd[t].pdir = pu[t].pdir;
      pd[t].hp = W_hp.addr + static_cast<uint64_t>(t) * 10 * 768 * 4;
      pd[t].hstat = pu[t].hstat;
      r().dispatch(*p_down, pd[t], 768 / (2 * 4));
    }
    barrier();
    hc_read_cols(W_yout.addr, 3 * 768, ones, y.routed_norm, W_xf32.addr, LN, 768, n);
    barrier();
    mvhcw(y.latent_up, LN, y.hc_ffn_mix, y.hc_ffn_write, W_sh.addr, E * 4, PS, n);
    barrier();
    tap_block(y);
  }
  // the head on every column
  hc_read_cols(PS, RCS, hc_head_read, output_norm, W_hn.addr, XH, E, n);
  barrier();
  if (taps_on) {
    r().barrier_transfer();
    r().copy(*W_hn.a, W_hn.off + static_cast<size_t>(tcol) * E * 4, *tapbuf.a, tapbuf.off + static_cast<size_t>(n_blocks_tap) * NS * E * 4,
             static_cast<size_t>(E) * 4);
    r().barrier_transfer();
  }
  mvw(pw_mv, head, XH, W_logits.addr, static_cast<uint32_t>(cfg.n_vocab) * 4, n);
  r().barrier_transfer();
  for (uint32_t t = 0; t < n; ++t) {
    PcA pa{W_logits.addr + static_cast<uint64_t>(t) * cfg.n_vocab * 4, W_result.addr + static_cast<uint64_t>(t) * 16, static_cast<uint32_t>(cfg.n_vocab), 0};
    r().dispatch(*p_argmax, pa, 1);
  }
  if (logits_out) r().copy(*W_logits.a, W_logits.off, *W_logits_host.a, W_logits_host.off, static_cast<size_t>(n) * cfg.n_vocab * 4);
  tm.record_ms += (now_s() - tr) * 1000.0;
  run_window(n);
  pend = 0;   // replayed and written back by this window's GDP dispatches
  for (uint32_t t = 0; t < n; ++t) am[t] = static_cast<int32_t>(reinterpret_cast<const uint32_t*>(W_result.host() + t * 16)[0]);
  if (logits_out) std::memcpy(logits_out, W_logits_host.host(), static_cast<size_t>(n) * cfg.n_vocab * 4);
  win_open = n;
  ++tm.windows;
  tm.window_cols += n;
  tm.window_ms += (now_s() - t_start) * 1000.0;
}

void NcCore::Impl::accept(uint32_t a) {
  if (!win_open) fail("accept: no verify window is open");
  if (a < 1 || a > win_open) fail("accept: %u of %u columns (1 .. %u)", a, win_open, win_open);
  n_pos += static_cast<int>(a);
  tm.tokens += a;
  pend = a;
  wcur ^= 1;   // the store just written is now the one to replay
  win_open = 0;
}

// the pending replay into the state now (before a prefill batch, whose GDP dispatches do not replay)
void NcCore::Impl::flush_pending() {
  if (!pend) return;
  r().begin();
  for (const Layer& y : L) {
    if (!y.gdp) continue;
    PcG pg{};
    pg.ring = y.ring.addr; pg.z = zba.addr; pg.ba = zba.addr + 1536 * 4; pg.convw = y.conv_w.addr; pg.ssm_a = y.ssm_a.addr;
    pg.dtb = y.dt_b.addr; pg.nrm = y.ssm_norm.addr; pg.state = y.state.addr; pg.sout = y.state.addr;
    pg.ring_len = RING; pg.ring_stride = GDP_CH; pg.z_stride = GBA_ROWS; pg.ba_stride = GBA_ROWS;
    pg.decay_min = cfg.decay_min; pg.l2_eps = 1e-6f; pg.rms_eps = cfg.rms_eps;
    pg.replay = store_addr(wcur ^ 1, y);
    pg.n_replay = pend;
    pg.flags = 4;
    r().dispatch(*p_gdp, pg, 24);
  }
  submit_segment();
  pend = 0;
}

// ---- state checkpoints (research/m5n/CACHE.md) ---------------------------------------------------------------------------------
void NcCore::Impl::alloc_ckpt() {
  if (o.ckpt_slots <= 0 || n_gdp <= 0) {
    o.ckpt_slots = 0;
    return;
  }
  const size_t per = static_cast<size_t>(n_gdp) * kCkLayer;
  if (o.ckpt_vram) {
    ckmem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::Device, false, "m5n-ckpt", std::min<size_t>(per * static_cast<size_t>(o.ckpt_slots), 1ull << 30));
    for (int k = 0; k < o.ckpt_slots; ++k) ck_buf.push_back(ckmem->alloc(per));
  } else {
    // host mode: the slots are plain memory (malloc, committed by the first save of each slot); the card copies through one staging
    // buffer. Slots in the Vulkan host heap would shrink the host expert tier (RUE_M5N_HOST_MIB's default = the heap budget).
    // The staging buffer is taken at the first save or restore, after the ExpertStore has sized the host tier: allocating it before
    // would shrink the tier by its 30 MiB (the heap budget leaves 2 GiB of slack for exactly this kind of late allocation).
    ckmem = std::make_unique<Mem>(*ctx, vk::Arena::Kind::DeviceToHost, false, "m5n-ckpt", per + 4096);
    ck_host.resize(static_cast<size_t>(o.ckpt_slots));
  }
  ck_pos.assign(static_cast<size_t>(o.ckpt_slots), -1);
}

// save: the layers' state and ring slots -> the slot; restore: the other way. One blocking command buffer.
void NcCore::Impl::ckpt_copy(int slot, bool save) {
  const size_t per = static_cast<size_t>(n_gdp) * kCkLayer;
  if (!o.ckpt_vram && !ck_stage.a) ck_stage = ckmem->alloc(per);
  const Buf& cb = o.ckpt_vram ? ck_buf[static_cast<size_t>(slot)] : ck_stage;
  const int pos = save ? n_pos : ck_pos[static_cast<size_t>(slot)];
  if (!save && !o.ckpt_vram) std::memcpy(ck_stage.host(), ck_host[static_cast<size_t>(slot)].get(), per);   // the slot into the staging buffer
  ctx->one_shot([&](VkCommandBuffer cmd) {
    auto mem_barrier = [&]() {
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(cmd, &di);
    };
    mem_barrier();
    size_t at = cb.off;
    for (const Layer& y : L) {
      if (!y.gdp) continue;
      auto one = [&](const Buf& live, size_t live_off, size_t n) {
        VkBufferCopy r{};
        r.size = n;
        if (save) {
          r.srcOffset = live.off + live_off;
          r.dstOffset = at;
          vkCmdCopyBuffer(cmd, live.a->buffer(), cb.a->buffer(), 1, &r);
        } else {
          r.srcOffset = at;
          r.dstOffset = live.off + live_off;
          vkCmdCopyBuffer(cmd, cb.a->buffer(), live.a->buffer(), 1, &r);
        }
        at += n;
      };
      one(y.state, 0, kCkState);
      for (size_t k = 1; k <= CONV_HIST; ++k)   // the ring slots the next position's conv reads (slot = position mod RING)
        one(y.ring, static_cast<size_t>((static_cast<size_t>(pos) + RING - k) % RING) * GDP_CH * 4, static_cast<size_t>(GDP_CH) * 4);
    }
    mem_barrier();
  });
  if (save && !o.ckpt_vram) {
    std::unique_ptr<uint8_t[]>& h = ck_host[static_cast<size_t>(slot)];
    if (!h) h.reset(new uint8_t[per]);
    std::memcpy(h.get(), ck_stage.host(), per);
  }
}

int NcCore::ckpt_slots() const { return p_->o.ckpt_slots; }
size_t NcCore::ckpt_slot_bytes() const { return static_cast<size_t>(p_->n_gdp) * Impl::kCkLayer; }
int NcCore::ckpt_pos(int slot) const {
  return slot >= 0 && static_cast<size_t>(slot) < p_->ck_pos.size() ? p_->ck_pos[static_cast<size_t>(slot)] : -1;
}
void NcCore::ckpt_save(int slot) {
  Impl& I = *p_;
  if (slot < 0 || slot >= I.o.ckpt_slots) fail("ckpt_save: slot %d of %d", slot, I.o.ckpt_slots);
  if (I.win_open) fail("ckpt_save: a verify window waits for accept()");
  I.flush_pending();   // the accepted columns of the last window into the state first
  I.ckpt_copy(slot, true);
  I.ck_pos[static_cast<size_t>(slot)] = I.n_pos;
}
void NcCore::ckpt_restore(int slot) {
  Impl& I = *p_;
  if (slot < 0 || slot >= I.o.ckpt_slots || I.ck_pos[static_cast<size_t>(slot)] < 0) fail("ckpt_restore: slot %d is empty", slot);
  I.ckpt_copy(slot, false);
  I.n_pos = I.ck_pos[static_cast<size_t>(slot)];
  I.pend = 0;       // the replay store belongs to the positions after the checkpoint
  I.win_open = 0;
}

NcCore::NcCore(const NcCoreOptions& o) : p_(new Impl(o)) {}
NcCore::~NcCore() = default;
const Config& NcCore::config() const { return p_->cfg; }
int NcCore::n_ctx() const { return p_->n_ctx; }
int NcCore::pos() const { return p_->n_pos; }
void NcCore::reset() {
  p_->zero_state();
  std::fill(p_->ck_pos.begin(), p_->ck_pos.end(), -1);   // the cells the checkpoints rely on are about to be overwritten
}
int32_t NcCore::step(int32_t token, bool head, float* logits) { return p_->step(token, head, logits); }
void NcCore::prefill(const int32_t* tokens, int n) { p_->prefill(tokens, n); }
void NcCore::window(const int32_t* tokens, int n, int32_t* argmax, float* logits) {
  p_->window(tokens, static_cast<uint32_t>(std::max(n, 0)), argmax, logits);
}
void NcCore::accept(int a) { p_->accept(static_cast<uint32_t>(std::max(a, 0))); }
void NcCore::set_taps(bool on) {
  Impl& I = *p_;
  if (on && !I.tapbuf.a) {
    int nb = 0;
    for (const Layer& y : I.L) nb = std::max(nb, y.block + 1);
    I.n_blocks_tap = nb;
    I.tapbuf = I.hmem->alloc(static_cast<size_t>(nb) * NS * E * 4 + static_cast<size_t>(E) * 4);
  }
  I.taps_on = on;
}
const float* NcCore::tap_l_out(int block) const {
  const Impl& I = *p_;
  if (!I.tapbuf.a || block < 0 || block >= I.n_blocks_tap) return nullptr;
  return reinterpret_cast<const float*>(I.tapbuf.host()) + static_cast<size_t>(block) * NS * E;
}
const float* NcCore::tap_result_norm() const {
  const Impl& I = *p_;
  if (!I.tapbuf.a) return nullptr;
  return reinterpret_cast<const float*>(I.tapbuf.host()) + static_cast<size_t>(I.n_blocks_tap) * NS * E;
}
// debug: fnv1a over n bytes of a (device) buffer from off, through a host staging buffer (blocking copies; the card must be idle)
uint64_t NcCore::Impl::dev_hash(const Buf& b, size_t off, size_t n, uint64_t x) {
  if (!dbg_stage.a) dbg_stage = hmem->alloc(16u << 20);
  for (size_t done = 0; done < n;) {
    const size_t m = std::min(dbg_stage.bytes, n - done);
    ctx->one_shot([&](VkCommandBuffer cb) {
      VkBufferCopy r{b.off + off + done, dbg_stage.off, m};
      vkCmdCopyBuffer(cb, b.a->buffer(), dbg_stage.a->buffer(), 1, &r);
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(cb, &di);
    });
    const uint8_t* p = dbg_stage.host();
    for (size_t i = 0; i < m; ++i) x = (x ^ p[i]) * 0x100000001b3ull;
    done += m;
  }
  return x;
}

// debug: the raw bytes of a device buffer range (blocking copies through the staging buffer)
void NcCore::Impl::dev_read(const Buf& b, size_t off, size_t n, std::vector<uint8_t>& out) {
  if (!dbg_stage.a) dbg_stage = hmem->alloc(16u << 20);
  for (size_t done = 0; done < n;) {
    const size_t m = std::min(dbg_stage.bytes, n - done);
    ctx->one_shot([&](VkCommandBuffer cb) {
      VkBufferCopy r{b.off + off + done, dbg_stage.off, m};
      vkCmdCopyBuffer(cb, b.a->buffer(), dbg_stage.a->buffer(), 1, &r);
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(cb, &di);
    });
    out.insert(out.end(), dbg_stage.host(), dbg_stage.host() + m);
    done += m;
  }
}

// debug: the lightning indexer of the last MQA layer recomputed on the host from the card's own inputs (indexer key cache, queries,
// head weights) with nc::indexer_scores and nc::top_k (the CPU reference's functions): the card's scores must be bit-equal and its
// selection (ascending set) equal to the reference's picks. prefill = false: the last step() (its position must be sparse);
// prefill = true: up to max_cols sparse columns of the last prefill batch's last score slab (spread, the last one included).
std::string NcCore::debug_idx_check(bool prefill, int max_cols) {
  Impl& I = *p_;
  const Layer* yl = nullptr;
  for (const Layer& y : I.L)
    if (y.kc.a) yl = &y;
  if (!yl) return "idx check: no MQA layer\n";
  const uint32_t topk = 2048, RAWS = static_cast<uint32_t>(al256(KVI_ROWS * 4));
  struct Col { uint32_t pos; Buf iq, raw, score, sel, info; size_t iq_off, iw_off, score_off, sel_off, info_off; };
  std::vector<Col> cols;
  if (!prefill) {
    if (I.n_pos < 1 || static_cast<uint32_t>(I.n_pos) <= topk) return "idx check: the last step was not sparse\n";
    cols.push_back({static_cast<uint32_t>(I.n_pos - 1), I.iq, I.raw, I.score, I.sel, I.info, 0, 640 * 4, 0, 0, 0});
  } else {
    if (I.dbg_pf_n == 0) return "idx check: no prefill\n";
    const uint32_t pos0 = I.dbg_pf_pos0, c0 = I.dbg_slab_c0, c1 = I.dbg_slab_c1;
    const uint32_t s0 = pos0 + 1 > topk ? 0u : std::min<uint32_t>(I.dbg_pf_n, topk - pos0);
    const uint32_t a = std::max(s0, c0);
    if (a >= c1) return "idx check: the last slab has no sparse column\n";
    const uint32_t m = std::min<uint32_t>(c1 - a, static_cast<uint32_t>(std::max(max_cols, 1)));
    for (uint32_t k = 0; k < m; ++k) {
      const uint32_t t = m == 1 ? c1 - 1 : a + static_cast<uint32_t>((static_cast<uint64_t>(c1 - 1 - a) * k) / (m - 1));
      cols.push_back({pos0 + t, I.P_iq, I.P_raw, I.P_score, I.P_sel, I.P_info, static_cast<size_t>(t) * 2048,
                      static_cast<size_t>(t) * RAWS + 640 * 4, static_cast<size_t>(t - c0) * I.n_ctx * 4, static_cast<size_t>(t) * topk * 4,
                      static_cast<size_t>(t) * 16});
    }
  }
  const uint32_t nmax = cols.back().pos + 1;
  std::vector<uint8_t> kb;
  I.dev_read(yl->ikc, 0, static_cast<size_t>(nmax) * 256, kb);
  std::vector<float> keys(static_cast<size_t>(nmax) * 128);   // natural element order (cache: element 64*c2 + 16*j + l at half l*8 + c2*4 + j)
  const uint16_t* kh = reinterpret_cast<const uint16_t*>(kb.data());
  for (size_t c = 0; c < nmax; ++c)
    for (uint32_t e = 0; e < 128; ++e) keys[c * 128 + e] = gm::f16_to_f32(kh[c * 128 + (e & 15u) * 8 + (e >> 6) * 4 + ((e >> 4) & 3u)]);
  std::string out;
  char line[512];
  bool all_ok = true;
  for (const Col& c : cols) {
    const uint32_t n = c.pos + 1;
    std::vector<uint8_t> b_iq, b_iw, b_sc, b_sel, b_info;
    I.dev_read(c.iq, c.iq_off, 512 * 4, b_iq);
    I.dev_read(c.raw, c.iw_off, 4 * 4, b_iw);
    I.dev_read(c.score, c.score_off, static_cast<size_t>(n) * 4, b_sc);
    I.dev_read(c.sel, c.sel_off, topk * 4, b_sel);
    I.dev_read(c.info, c.info_off, 16, b_info);
    const float* iq = reinterpret_cast<const float*>(b_iq.data());
    const float* iw = reinterpret_cast<const float*>(b_iw.data());
    const float* gsc = reinterpret_cast<const float*>(b_sc.data());
    const uint32_t* gsel = reinterpret_cast<const uint32_t*>(b_sel.data());
    const uint32_t* info = reinterpret_cast<const uint32_t*>(b_info.data());
    const float ws = 1.0f / std::sqrt(static_cast<float>(128 * 4));
    float w[4];
    for (int h = 0; h < 4; ++h) w[h] = iw[h] * ws;
    std::vector<float> sc(n);
    ref::nc::indexer_scores(iq, 4, 128, keys.data(), static_cast<int>(n), w, nullptr, sc.data());
    size_t bad = 0;
    double maxd = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const float r = sc[i] + 0.0f;
      if (std::memcmp(&r, &gsc[i], 4) != 0) {
        ++bad;
        maxd = std::max(maxd, std::fabs(static_cast<double>(r) - gsc[i]));
      }
    }
    std::vector<int32_t> picks(topk), gpicks(topk);
    ref::nc::top_k(sc.data(), static_cast<int>(n), static_cast<int>(topk), picks.data());
    ref::nc::top_k(gsc, static_cast<int>(n), static_cast<int>(topk), gpicks.data());   // the reference's pick of the card's scores
    std::sort(picks.begin(), picks.end());
    std::sort(gpicks.begin(), gpicks.end());
    size_t sel_bad = 0, sel_bad_g = 0;
    for (uint32_t k = 0; k < topk; ++k) {
      sel_bad += static_cast<uint32_t>(picks[k]) != gsel[k];
      sel_bad_g += static_cast<uint32_t>(gpicks[k]) != gsel[k];
    }
    const bool ok = bad == 0 && sel_bad == 0;
    all_ok = all_ok && ok;
    std::snprintf(line, sizeof line, "idx check pos %u (n %u): scores %zu of %u differ (max |d| %.3g); selection %zu of %u differ from the reference "
                  "(%zu from top_k of the card's scores); path %s, G %u E %u%s\n", c.pos, n, bad, n, maxd, sel_bad, topk, sel_bad_g,
                  info[3] == 2 ? "heap" : info[3] == 1 ? "scan" : "dense", info[1], info[2], ok ? "" : "  MISMATCH");
    out += line;
  }
  std::snprintf(line, sizeof line, "idx check: %zu columns, %s\n", cols.size(), all_ok ? "all equal" : "MISMATCH");
  return out + line;
}

// debug: time of the decode's indexer dispatches at the current position (after a sparse step(): its last MQA layer's inputs):
// reps x (nc_idx_score + barrier), reps x (nc_idx_select + barrier) and reps x barrier alone, each in one submit.
std::string NcCore::debug_idx_bench(int reps) {
  Impl& I = *p_;
  const Layer* yl = nullptr;
  for (const Layer& y : I.L)
    if (y.kc.a) yl = &y;
  if (!yl || I.n_pos <= 2048) return "idx bench: the last step was not sparse\n";
  const Layer& y = *yl;
  const uint32_t pos = static_cast<uint32_t>(I.n_pos - 1);
  double ms[3];
  for (int what = 0; what < 3; ++what) {
    I.r().begin();
    for (int k = 0; k < reps; ++k) {
      if (what == 0) {
        PcS ps{};
        ps.iq = I.iq.addr; ps.iw = I.raw.addr + 640 * 4; ps.ikraw = I.raw.addr + 512 * 4; ps.kraw = I.raw.addr; ps.vraw = I.raw.addr + 256 * 4;
        ps.lnw = y.idx_k_lnw.addr; ps.ikc = y.ikc.addr; ps.kc = y.kc.addr; ps.vc = y.vc.addr; ps.score = I.score.addr;
        ps.pos0 = pos; ps.score_stride = static_cast<uint32_t>(I.n_ctx); ps.ik_row_bytes = 256; ps.kv_row_bytes = 512; ps.cols = 1;
        ps.cells_per_wg = 128; ps.do_score = 1;
        ps.wscale = 1.0f / std::sqrt(static_cast<float>(128 * 4)); ps.eps = I.cfg.ln_eps; ps.one = 1.0f; ps.zero = 0.0f;
        I.r().dispatch(*I.p_score, ps, (pos + 1 + 127) / 128, 1);
      } else if (what == 1) {
        PcSel pq{I.score.addr, I.sel.addr, I.info.addr, pos, static_cast<uint32_t>(I.n_ctx), 2048, 0};
        I.r().dispatch(*I.p_select, pq, 1, 1);
      }
      I.barrier();
    }
    I.r().end();
    const double t0 = now_s();
    I.sub->submit(I.r());
    I.sub->wait(vk::Submitter::Wait::Poll, 120.0);
    ms[what] = (now_s() - t0) * 1000.0;
    I.rec_i ^= 1;
  }
  return strf("idx bench at position %u (%d reps): score %.1f us, select %.1f us, barrier alone %.1f us per dispatch\n", pos, reps,
              ms[0] * 1000.0 / reps, ms[1] * 1000.0 / reps, ms[2] * 1000.0 / reps);
}

// debug: rerun the attention partials (nc_attn_part) of the last prefill's last MQA layer for its last group of kPartCols columns,
// `reps` times on the same inputs, `serial` = a barrier after every column; returns one line per rep whose partials differ from
// rep 0 (column, chunk, head, word, values) and a summary line.
std::string NcCore::debug_attn_replay(int reps, bool serial, bool full) {
  Impl& I = *p_;
  const Layer* yl = nullptr;
  for (const Layer& y : I.L)
    if (y.kc.a) yl = &y;
  if (!yl || I.dbg_pf_n == 0) return "attn replay: no prefill\n";
  const Layer& y = *yl;
  const uint32_t n = I.dbg_pf_n, pos0 = I.dbg_pf_pos0;
  const uint32_t g0 = full ? 0u : (n - 1) / Impl::kPartCols * Impl::kPartCols, g1 = n;
  const size_t PARTS = static_cast<size_t>(MAX_CHUNKS) * 16 * 260 * 4;
  const uint32_t topk = static_cast<uint32_t>(I.cfg.idx_top_k);
  const uint32_t s0 = pos0 + 1 > topk ? 0u : std::min<uint32_t>(n, topk - pos0);
  std::vector<uint8_t> ref, cur;
  std::string out;
  int differ = 0;
  for (int rp = 0; rp < reps; ++rp) {
    I.r().begin();
    I.r().fill_u32(*I.P_part.a, I.P_part.off, Impl::kPartCols * PARTS, 0x7fc00001u);   // poison: unwritten words show
    I.r().barrier_transfer();
    const Cols AT = Cols::planar(I.P_at.addr, I.pb, 4096);
    for (uint32_t a0 = g0; a0 < g1; a0 += Impl::kPartCols) {
      const uint32_t a1 = std::min(g1, a0 + Impl::kPartCols);
      uint32_t nchs[Impl::kPartCols];
      for (uint32_t t = a0; t < a1; ++t) {
        const uint32_t pos = pos0 + t;
        const bool sparse = t >= s0;
        const uint32_t ncells = sparse ? 2048u : pos + 1;
        const uint32_t nch = std::min<uint32_t>(MAX_CHUNKS, (ncells + ATTN_L - 1) / ATTN_L);
        const uint32_t clen = (ncells + nch - 1) / nch;
        nchs[t - a0] = nch;
        PcP pp{I.P_q.addr + static_cast<uint64_t>(t) * 16384, y.kc.addr, y.vc.addr, I.P_sel.addr + static_cast<uint64_t>(t) * 2048 * 4,
               I.P_part.addr + (t - a0) * PARTS, pos, 512, sparse ? 2u : 0u, clen, 2048, 2048, 1.0f / 16.0f, 1.0f};
        I.r().dispatch(*I.p_part, pp, nch, 1);
        if (serial) I.barrier();
      }
      I.barrier();
      if (!full) break;
      for (uint32_t t = a0; t < a1; ++t) {
        const A32 at = AT.col(t);
        PcM pm{I.P_part.addr + (t - a0) * PARTS, 0, at.q, at.d, at.s, nchs[t - a0], 1.0f};
        I.r().dispatch(*I.p_merge, pm, 16, 1);
      }
      I.barrier();
    }
    I.r().end();
    I.sub->submit(I.r());
    I.sub->wait(vk::Submitter::Wait::Poll, 120.0);
    I.rec_i ^= 1;
    cur.clear();
    if (full) I.dev_read(I.P_at, 0, static_cast<size_t>(n) * 4096, cur);   // q plane: [col][4096] bytes
    else I.dev_read(I.P_part, 0, (g1 - g0) * PARTS, cur);
    if (rp == 0) { ref = cur; continue; }
    if (cur == ref) continue;
    ++differ;
    if (full) {
      size_t bytes = 0, first = SIZE_MAX, last = 0;
      for (size_t i = 0; i < cur.size(); ++i)
        if (cur[i] != ref[i]) { if (first == SIZE_MAX) first = i; last = i; ++bytes; }
      out += strf("attn replay rep %d: %zu q bytes differ, columns %zu..%zu, first head %zu\n", rp, bytes, first / 4096, last / 4096,
                  first % 4096 / 256);
      continue;
    }
    size_t words = 0, first = SIZE_MAX;
    for (size_t i = 0; i + 4 <= cur.size(); i += 4)
      if (std::memcmp(&cur[i], &ref[i], 4) != 0) { if (first == SIZE_MAX) first = i; ++words; }
    const size_t w = first / 4, col = w / (PARTS / 4), ch = w % (PARTS / 4) / (16 * 260), h = w % (16 * 260) / 260, k = w % 260;
    float a, a0;
    std::memcpy(&a, &cur[first], 4), std::memcpy(&a0, &ref[first], 4);
    uint32_t ua, ua0;
    std::memcpy(&ua, &cur[first], 4), std::memcpy(&ua0, &ref[first], 4);
    out += strf("attn replay rep %d: %zu words differ, first col %zu (pos %u) chunk %zu head %zu word %zu: %.9g (%08x) vs %.9g (%08x)\n", rp,
                words, col, pos0 + g0 + static_cast<uint32_t>(col), ch, h, k, a, ua, a0, ua0);
  }
  out += strf("attn replay: %d of %d reps differ from rep 0 (serial %d, full %d, columns %u..%u)\n", differ, reps - 1, serial ? 1 : 0,
              full ? 1 : 0, g0, g1 - 1);
  return out;
}

std::vector<uint8_t> NcCore::debug_part_bytes() {
  Impl& I = *p_;
  std::vector<uint8_t> v;
  if (I.P_dbgpart.a) I.dev_read(I.P_dbgpart, 0, I.P_dbgpart.bytes, v);
  return v;
}

std::vector<std::vector<uint8_t>> NcCore::debug_state_bytes() {
  Impl& I = *p_;
  if (I.win_open) fail("debug_state_bytes: a verify window waits for accept()");
  std::vector<std::vector<uint8_t>> out;
  const size_t np = static_cast<size_t>(I.n_pos);
  for (const Layer& y : I.L) {
    std::vector<uint8_t> v;
    if (y.gdp) {
      I.dev_read(y.state, 0, y.state.bytes, v);
      for (size_t k = 1; k <= CONV_HIST && k <= np; ++k)   // the ring slots the next position's conv reads
        I.dev_read(y.ring, ((np - k) % RING) * GDP_CH * 4, static_cast<size_t>(GDP_CH) * 4, v);
    }
    if (y.kc.a) {
      I.dev_read(y.kc, 0, np * 512, v);
      I.dev_read(y.vc, 0, np * 512, v);
      I.dev_read(y.ikc, 0, np * 256, v);
    }
    out.push_back(std::move(v));
  }
  return out;
}

const uint32_t* NcCore::mail_ids(int block) const {
  const Impl& I = *p_;
  for (const Layer& y : I.L)
    if (y.block == block && y.moe) return reinterpret_cast<const uint32_t*>(I.mails.host() + static_cast<size_t>(y.moe_idx) * 256);
  return nullptr;
}
const ExpertStats& NcCore::expert_stats() const { return p_->experts->stats(); }
void NcCore::reset_stats() {
  p_->experts->reset_stats();
  p_->tm = NcTiming{};
}
const NcTiming& NcCore::timing() const { return p_->tm; }

std::string NcCore::describe() const {
  const Impl& I = *p_;
  uint64_t dev_use = 0, host_use = 0;
  for (const auto& h : I.ctx->heap_budgets()) (h.device_local ? dev_use : host_use) += h.usage;
  return strf("m5n card engine on %s: context %d; dense weights %.2f GB (Q8_0 + F32), state+scratch %.2f GB; "
              "state checkpoints %d x %.1f MiB in %s; %s; driver heap usage: device-local %.2f GB, host %.2f GB; RSS %ld MiB",
              I.ctx->info().name.c_str(), I.n_ctx, I.weight_bytes / 1e9, (I.wmem->total() - I.weight_bytes + I.smem->total()) / 1e9,
              I.o.ckpt_slots, static_cast<double>(I.n_gdp) * Impl::kCkLayer / 1048576.0, I.o.ckpt_vram ? "VRAM" : "host memory (plain RAM, taken when first used)",
              I.experts->describe().c_str(), dev_use / 1e9, host_use / 1e9, process_rss_mib());
}

}  // namespace rue::nc
