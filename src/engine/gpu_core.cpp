#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"

#include <algorithm>
#include <cstring>

#include "common/common.hpp"
#include "engine/poison_env.hpp"
#include "vk/cache_policy.hpp"
#include "kernels/kernel.hpp"

namespace rue::engine {

namespace {
constexpr uint32_t kNoToken = 0xFFFFFFFFu;   // result word before the card writes the token (look-ahead polls it)
int exec_key(bool sparse, HeadMode h) { return (sparse ? 8 : 0) + static_cast<int>(h); }
}  // namespace

GpuCore::GpuCore(const GpuCoreOptions& opts) : opts_(opts) {
  const double t0 = now_s();
  check_poison_environment();   // test-only switches: a malformed value fails here, on the calling thread
  auto say = [&](const char* fmt, auto... a) {
    if (opts_.verbose) std::fprintf(stderr, fmt, a...);
  };
  if (opts_.model.empty()) opts_.model = env_str("RUE_MODEL");
  if (opts_.ngram.empty()) opts_.ngram = env_str("RUE_NGRAM");
  if (opts_.model.empty() || opts_.ngram.empty()) fail("GpuCore: no model files (RUE_MODEL / RUE_NGRAM)");
  if (env_str("RUE_HEAD") == "full") opts_.two_stage_head = false;
  if (env_str("RUE_ROUTER") == "f32") opts_.router_bf16 = false;
  if (!env_str("RUE_SPLIT_US").empty()) opts_.split_us = std::atof(env_str("RUE_SPLIT_US").c_str());   // experiments: the chained-submit limit
  if (opts_.kv_cells < 64) opts_.kv_cells = 64;
  opts_.kv_cells = (opts_.kv_cells + 3) / 4 * 4;
  // The attention cache format and the context limit: at most 131,072 cells in every format (idx_select EPT 32 = 32,768 blocks; the plans use EPT 16 up to 16,384 blocks,
  // exactly as before). Refused before the card is touched.
  kv_fmt_ = parse_kv_format(opts_.kv);
  kv_check_cells(opts_.kv_cells);
  force_sparse_ = env_flag("RUE_FORCE_SPARSE");   // test hook: use the indexer plan at every position (equal to the dense plan up to 2,051 cells)

  ctx_ = std::make_unique<vk::Context>();
  report_.device = ctx_->describe();
  weights_ = std::make_unique<gguf::File>(gguf::File::open(opts_.model));
  ngram_ = std::make_unique<gguf::File>(gguf::File::open(opts_.ngram));
  verify_dims(*weights_);

  // weights
  {
    LoadOptions lo;
    lo.threads = opts_.threads;
    lo.verify = Verify::None;
    lo.host_head = true;
    lo.host_weights_mib = opts_.host_weights_mib;
    lo.rest_bytes = opts_.rest_bytes;
    lo.optional_bytes = opts_.optional_bytes;
    LoadReport lr;
    dm_ = DeviceModel::load(*ctx_, *weights_, lo, &lr);
    report_.load_s = lr.total_s;
    report_.weights_bytes = lr.arena_bytes;
    report_.host_weights_bytes = lr.host_weight_bytes;
    host_weights_ = lr.host_weight_bytes != 0;
    say("gpu: weights %.2f GiB in %zu arenas, %.2f s (%.1f GB/s upload)%s\n", lr.arena_bytes / 1073741824.0, lr.arenas, lr.total_s, lr.upload_gbps,
        host_weights_ ? strf("; %.2f GiB of routed experts of %d layers stay in system memory (read over PCIe)", lr.host_weight_bytes / 1073741824.0, lr.host_layers).c_str() : "");
  }
  // the split head
  {
    const double t = now_s();
    head_store_ = build_head_store(*ctx_, *weights_, opts_.threads);
    report_.head_s = now_s() - t;
    report_.head_bytes = head_store_.arena->capacity();
    report_.head_two_stage = head_store_.two_stage;
    say("gpu: output head (split pre/low arrays) %.0f MiB built in %.2f s; fingerprint %016llx (%.3f CPU s), bound table %s\n", report_.head_bytes / 1048576.0, report_.head_s,
        static_cast<unsigned long long>(head_store_.fingerprint), head_store_.fingerprint_cpu_s,
        head_store_.two_stage ? "matches: two-stage head" : "does NOT match: exact full head");
  }
  if (opts_.router_bf16) {
    const double t = now_s();
    router16_ = build_router16(*ctx_, *weights_);
    say("gpu: routers: %d of 40 blocks stored as exact BF16 (%.2f s)\n", router16_.exact_blocks, now_s() - t);
    if (router16_.exact_blocks == 0) router16_.addr.clear();
  }
  // sequence state, step buffer, host side
  {
    const double t = now_s();
    SeqConfig sc;
    sc.kv_cells = opts_.kv_cells;
    sc.kv = kv_fmt_;
    sc.taps = true;    // the row features of verification windows (tap ring, r_final ring): 2.4 MB
    seq_ = std::make_unique<SeqState>(*ctx_, sc);
    sb_ = std::make_unique<StepBuffer>(*ctx_);
    host_ = std::make_unique<HostStep>(*weights_, *ngram_);
    result_ = std::make_unique<vk::HostBuffer>(*ctx_, 4096, vk::HostBuffer::Use::FromDevice, "result");
    counts_ = std::make_unique<vk::HostBuffer>(*ctx_, size_t(dims::vocab) * 4 + 4096, vk::HostBuffer::Use::ToDevice, "counts");
    std::memset(counts_->data(), 0, counts_->size());
    counts_host_.assign(dims::vocab, 0);
    params_ = std::make_unique<vk::HostBuffer>(*ctx_, 4096, vk::HostBuffer::Use::ToDevice, "params");
    {
      vk::Arena::Options co;
      co.bytes = 8192;
      co.kind = vk::Arena::Kind::Device;
      co.prefer_mapped = false;
      co.name = "head-ctrl";
      ctrl_ = std::make_unique<vk::Arena>(*ctx_, co);
      ctrl_->alloc(8192);
      ctrl_->fill_zero(0, 8192);
    }
    std::memset(result_->data(), 0, 4096);
    std::memset(params_->data(), 0, 4096);
    // greedy sampler parameters (head_final): flags 0, top_k 0, inv_temp 0, top_p 1, rep 1, inv_rep 1, freq 0, pres 0
    float* pf = params_->as<float>();
    pf[3] = 1.0f; pf[4] = 1.0f; pf[5] = 1.0f;
    report_.state_bytes = seq_->device_bytes();
    report_.state_s = now_s() - t;
    say("gpu: sequence state %.1f MiB (%u cells, %s attention cache)\n", report_.state_bytes / 1048576.0, opts_.kv_cells, kv_format_name(kv_fmt_).c_str());
  }
  if (const std::string ic = vk::icache::summary(); !ic.empty()) say("gpu: %s\n", ic.c_str());
  if (opts_.prefault_ngram) {
    ResidencyReport rr = host_->prefault_ngram(true, opts_.threads);
    report_.prefault_s = rr.check_s + rr.populate_s;
    say("gpu: n-gram table %.1f%% resident after the pre-fault (%.2f s)\n", 100.0 * rr.fraction_after, report_.prefault_s);
  }
  pipes_ = std::make_unique<vk::PipelineCache>(*ctx_);
  pipes_->add_shaders(kernels::kernel_shaders());
  pipes_->add_shaders(decode_shaders());
  sub_ = std::make_unique<StepSubmitter>(*ctx_, 2);
  // RUE_GATE=sem: the legal form (the submit waits on a timeline semaphore the host signals), measured 367 us from signal to done instead of 5.5 (the card sleeps
  // until the host's submit really reaches the kernel); only for comparison
  sub_->enable_gates(2, env_str("RUE_GATE") == "sem" ? StepSubmitter::GateKind::Semaphore : StepSubmitter::GateKind::Event);
  // the token is ONE submit with a timestamp command buffer (an end-of-pipe event) between the groups of the calibration: no submit boundary, no step
  // of the long submit. RUE_MARKS=0 goes back to chained submits, 2 adds a full memory barrier to every mark.
  if (env_str("RUE_MARKS") != "0" && opts_.marks) {
    const std::string mk = env_str("RUE_MARKS_KIND");
    sub_->enable_marks(16, env_str("RUE_MARKS") == "2", mk == "ts" ? StepSubmitter::MarkKind::Timestamp : mk == "tsnr" ? StepSubmitter::MarkKind::TimestampNoReset : StepSubmitter::MarkKind::Event);
    sub_->set_marks(true);
  }
  if (opts_.stamp_sets) sub_->enable_stamps(opts_.stamp_sets, 16);
  if (!opts_.parity) {
    // every dense variant is built and calibrated NOW: the calibration runs steps and resets the state, which would destroy a live sequence
    const double t = now_s();
    in_ctor_ = true;
    exec(false, HeadMode::Greedy);
    exec(false, HeadMode::None);
    exec(false, HeadMode::Logits);
    if (!env_flag("RUE_LAZY_KTOP")) exec(false, HeadMode::KTop);   // RUE_LAZY_KTOP=1: the K-list plan is built at its first use (no calibration run)
    in_ctor_ = false;
    report_.plans_s = now_s() - t;
  }
  report_.total_s = now_s() - t0;
}

GpuCore::~GpuCore() {
  try {
    if (la_active()) la_abort();
  } catch (...) {
  }
  try {
    if (sub_) sub_->wait_block(0, 5.0);
  } catch (...) {
  }
}

void GpuCore::reset_state() { seq_->reset(); }

uint64_t GpuCore::optional_reserve() { return std::min<uint64_t>(vk::Context::default_reserve(), 256ull << 20); }

void GpuCore::require_device_memory(uint64_t bytes, const char* what) const {
  if (opts_.kv_cells <= 65536 && !host_weights_ && !ctx_->info().vram_limit) return;   // up to 65,536 cells the engine allocates what v1.2.0 allocated, as it did (605 MiB of the card stay free with both drafters)
  const uint64_t avail = ctx_->device_memory_available(optional_reserve());
  if (bytes > avail)
    fail("%s needs %.0f MiB of device memory, %.0f MiB are available (the card keeps %.0f MiB free for others, set by RUE_VRAM_RESERVE_MIB, at most 256 MiB counted for a drafter; a context of %u cells takes %.0f MiB of the card)", what, bytes / 1048576.0, avail / 1048576.0,
         optional_reserve() / 1048576.0, opts_.kv_cells, report_.state_bytes / 1048576.0);
}

bool GpuCore::prefill_enabled() const { return env_str("RUE_PREFILL") != "off"; }

GpuPrefill& GpuCore::prefill() {
  if (!prefill_) {
    PrefillOptions po;
    po.verbose = opts_.verbose;
    if (!env_str("RUE_PREFILL_CHUNK").empty()) po.chunk = static_cast<uint32_t>(std::stoul(env_str("RUE_PREFILL_CHUNK")));
    if (!env_str("RUE_PREFILL_MIN").empty()) po.min_tokens = static_cast<uint32_t>(std::stoul(env_str("RUE_PREFILL_MIN")));
    po.taps = opts_.prefill_taps || env_flag("RUE_PREFILL_TAPS");
    po.mtp = opts_.prefill_mtp && env_str("RUE_PREFILL_MTP") != "off";
    po.auto_chunk = opts_.kv_cells > 65536 && env_str("RUE_PREFILL_CHUNK").empty() && po.chunk > 512;
    po.reserve_after = opts_.prefill_reserve_after;
    po.reserve_dflash2 = opts_.prefill_reserve_dflash2;
    po.profile = env_flag("RUE_PREFILL_PROFILE");
    if (const auto pp = env_pattern32("RUE_PREFILL_POISON")) {
      po.poison = true;
      po.poison_pattern = *pp;
    }
    prefill_ = std::make_unique<GpuPrefill>(*this, po);
  }
  return *prefill_;
}

void GpuCore::build_exec(DecodeExec& e, bool sparse, HeadMode head, bool parity, bool taps) {
  DecodeConfig cfg;
  cfg.kv_cells = opts_.kv_cells;
  cfg.sparse = sparse;
  cfg.head = head != HeadMode::None;
  cfg.head_kout = head == HeadMode::Greedy || head == HeadMode::KTop ? 1 : (head == HeadMode::Top20 || head == HeadMode::Logits ? 20 : 0);
  cfg.head_ktop = head == HeadMode::KTop;
  cfg.head_logits = head == HeadMode::Logits;
  cfg.head_lse = head == HeadMode::Logits;
  cfg.taps = taps;
  cfg.rfinal_dst = opts_.features ? seq_->rfinal_ring.address : 0;   // the features are the rings of the sequence state (the window verifier writes the same ones)
  cfg.taps_dst = opts_.features ? seq_->tap_ring.address : 0;
  cfg.two_stage_head = opts_.two_stage_head;
  PlanExternals ext;
  ext.step = sb_->slot_address(0);
  ext.result = result_->address();
  ext.params = params_->address();
  ext.ctrl = ctrl_->address(0);
  ext.router16 = router16_.addr;
  ext.counts = counts_->address();
  e.head = head;
  e.sparse = sparse;
  e.dp = build_decode_plan(*dm_, *seq_, head_store_.arrays, ext, cfg);
  e.ws = std::make_unique<Workspace>(*ctx_, e.dp->plan, parity);
  ExecOptions eo;
  eo.parity = parity;
  e.ex = std::make_unique<PlanExecutor>(*ctx_, *pipes_, e.dp->plan, *e.ws, eo);
  if (!parity) {
    std::map<std::string, uint64_t> ext;
    ext["step"] = sb_->slot_address(1);
    e.ex1 = std::make_unique<PlanExecutor>(*ctx_, *pipes_, e.dp->plan, *e.ws, eo, ext);
  }
}

DecodeExec& GpuCore::exec(bool sparse, HeadMode head) {
  const int key = exec_key(sparse, head);
  auto it = execs_.find(key);
  if (it != execs_.end()) return *it->second;
  auto e = std::make_unique<DecodeExec>();
  build_exec(*e, sparse, head, false, false);
  DecodeExec& ref = *e;
  execs_[key] = std::move(e);
  if (opts_.calibrate && in_ctor_) {
    const double t = now_s();
    calibrate(ref);
    report_.calibrate_s += now_s() - t;
  } else if (opts_.calibrate) {
    // built while a sequence may be live (the sparse plans, at the first token beyond 2,051 cells): no measuring run (it would overwrite
    // cache cells and the state); take the chained submits of the dense variant of the same head mode, the command buffers correspond one to one
    auto d = execs_.find(exec_key(false, head));
    if (d != execs_.end() && d->second->cbs() == ref.cbs()) ref.groups = d->second->groups;
  }
  return ref;
}

DecodeExec& GpuCore::parity_exec(bool sparse, HeadMode head, bool taps) {
  const int key = exec_key(sparse, head) + (taps ? 64 : 0);
  auto it = parity_execs_.find(key);
  if (it != parity_execs_.end()) return *it->second;
  auto e = std::make_unique<DecodeExec>();
  build_exec(*e, sparse, head, true, taps);
  DecodeExec& ref = *e;
  parity_execs_[key] = std::move(e);
  return ref;
}

void GpuCore::write_step_row(uint32_t token, uint32_t slot) {
  const uint32_t p = seq_->pos;
  if (p >= opts_.kv_cells) fail("context full: position %u of %u", p, opts_.kv_cells);
  seq_->tokens.push_back(token);
  sb_->poison_slot(slot);   // test mode (RUE_STEP_POISON)
  host_->write_row(*sb_, slot, 0, seq_->tokens.data(), seq_->tokens.size() - 1, seq_->derive(p), p + 1);
  write_samp_record(sb_->row(slot, 0), samp_, p + 1);
  *reinterpret_cast<uint32_t*>(sb_->row(slot, 0) + step::kFeatSlot) = feat_slot_;   // where the tail stage copies the final residual
  sb_->set_rows(slot, 1);
}

void GpuCore::write_samp_record(uint8_t* row_base, const HeadSampling& hs, uint32_t sampled_pos, std::span<const uint32_t> drafts_before) const {
  uint32_t* w = reinterpret_cast<uint32_t*>(row_base + step::kSamp);
  const float inv_t = hs.temperature > 0.0f ? 1.0f / hs.temperature : 1.0f;
  const float a = hs.noise ? inv_t : 1.0f;
  std::memcpy(&w[1], &a, 4);
  w[0] = (hs.noise ? 1u : 0u) | (hs.trunc ? 2u : 0u) | (hs.topp_whole ? 4u : 0u);
  w[2] = sampled_pos;
  w[3] = static_cast<uint32_t>(hs.seed);
  w[4] = static_cast<uint32_t>(hs.seed >> 32);
  w[5] = hs.top_k;
  std::memcpy(&w[6], &hs.top_p, 4);
  std::memcpy(&w[7], &inv_t, 4);
  if (hs.klist) {   // the K-list record (include/head_krec.glsl)
    uint32_t* k = reinterpret_cast<uint32_t*>(row_base + step::kSamp2);
    std::memset(k, 0, step::kSamp2Words * 4);
    const bool pen = hs.rep != 1.0f || hs.freq != 0.0f || hs.pres != 0.0f;
    uint32_t ids[8] = {}, mult[8] = {}, nd = 0;
    if (pen)
      for (uint32_t t : drafts_before) {
        uint32_t j = 0;
        while (j < nd && ids[j] != t) ++j;
        if (j == nd) { if (nd >= 7) break; ids[nd++] = t; }
        ++mult[j];
      }
    const float lip = pen && hs.rep != 1.0f ? std::max(hs.rep, 1.0f / hs.rep) * 1.0001f : 1.0f;
    const float inv_rep = hs.rep != 0.0f ? 1.0f / hs.rep : 1.0f;
    k[0] = 1u | (pen ? 2u : 0u) | (hs.topp_whole ? 4u : 0u);
    k[1] = hs.top_k;
    k[2] = hs.top_k + nd;
    std::memcpy(&k[3], &hs.top_p, 4);
    std::memcpy(&k[4], &inv_t, 4);
    std::memcpy(&k[5], &hs.rep, 4);
    std::memcpy(&k[6], &inv_rep, 4);
    std::memcpy(&k[7], &hs.freq, 4);
    std::memcpy(&k[8], &hs.pres, 4);
    std::memcpy(&k[9], &lip, 4);
    k[10] = nd;
    for (uint32_t i = 0; i < nd; ++i) { k[11 + i] = ids[i]; k[18 + i] = mult[i]; }
  }
}

std::string KStats::report() const {
  const double n = cols ? double(cols) : 1.0;
  return strf("khead: %llu columns, %.1f %% with unsafe workgroups (mean %.2f per column), %.1f list entries and %.1f gathered rows per column, %llu undecided (%.3f %%, exact slow path)",
              (unsigned long long)cols, 100.0 * double(with_pairs) / n, double(pairs) / n, double(entries) / n, double(rows) / n, (unsigned long long)undecided, 100.0 * double(undecided) / n);
}

void GpuCore::pen_reset() {
  for (uint32_t t : counts_touched_) {
    counts_host_[t] = 0;
    counts_->as<uint32_t>()[t] = 0;
  }
  counts_touched_.clear();
}

void GpuCore::pen_add(uint32_t token) {
  if (token >= counts_host_.size()) return;
  if (counts_host_[token]++ == 0) counts_touched_.push_back(token);
  counts_->as<uint32_t>()[token] = counts_host_[token];
}

std::vector<float> GpuCore::exact_logits(Workspace& ws, uint32_t col) {
  if (!slow_dp_) {
    DecodeConfig cfg;
    cfg.slow_head = true;
    cfg.cols = 1;
    PlanExternals ext;
    ext.step = sb_->slot_address(0);
    slow_dp_ = build_decode_plan(*dm_, *seq_, head_store_.arrays, ext, cfg);
    slow_ws_ = std::make_unique<Workspace>(*ctx_, slow_dp_->plan, false);
    slow_ex_ = std::make_unique<PlanExecutor>(*ctx_, *pipes_, slow_dp_->plan, *slow_ws_, ExecOptions{});
  }
  const uint64_t xq = ws.address("hd.xa.q") + uint64_t(col) * 2048, xd = ws.address("hd.xa.d") + uint64_t(col) * 256, xs = ws.address("hd.xa.s") + uint64_t(col) * 512;
  const uint64_t vals[3] = {xq, xd, xs};
  for (size_t i = 0; i < 3; ++i) slow_ex_->set_u64(slow_dp_->addr_refs[i].stage, slow_dp_->addr_refs[i].disp, slow_dp_->addr_refs[i].off, vals[i]);
  slow_ex_->rerecord();
  sub_->submit(slow_ex_->recorders(), 0);
  sub_->wait_poll(0);
  std::vector<uint8_t> raw = slow_ws_->read("logits");
  std::vector<float> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), raw.size());
  return v;
}

uint32_t GpuCore::slow_token(Workspace& ws, uint32_t col, const HeadSampling& hs, uint32_t pos, std::span<const uint32_t> drafts_before) {
  std::vector<float> lg = exact_logits(ws, col);
  ksample::Params kp;
  kp.inv_t = 1.0f / hs.temperature;
  kp.top_k = hs.top_k;
  kp.top_p = hs.top_p;
  kp.rep = hs.rep; kp.freq = hs.freq; kp.pres = hs.pres;
  std::vector<uint32_t> c = counts_host_;
  for (uint32_t t : drafts_before) if (t < c.size()) ++c[t];
  ++slow_count_;
  return ksample::keyed_token(lg.data(), static_cast<uint32_t>(lg.size()), kp.penalties() ? c.data() : nullptr, kp, hs.seed, pos).token;
}

void GpuCore::set_position(DecodeExec& e, uint32_t pos, uint32_t slot) {
  PlanExecutor& x = e.slot(slot);
  for (const PosRef& r : e.dp->pos_refs) x.set_u32(r.stage, r.disp, r.off, pos);
  x.rerecord();
  e.rec_pos[slot ? 1 : 0] = pos;
}

double GpuCore::run(DecodeExec& e) {
  const auto recs = e.ex->recorders();
  if (e.groups.empty()) sub_->submit(recs, 0);
  else sub_->submit_chained(recs, e.groups, 0);
  const double t = now_s();
  sub_->wait_poll(0);
  return (now_s() - t) * 1e6;
}

void GpuCore::submit(uint32_t token, HeadMode head) {
  if (pend_.active) fail("GpuCore::submit: a step is still in flight (call wait())");
  if (la_active()) fail("GpuCore::submit: a look-ahead run is open (finish it with la_collect / la_end)");
  if (flush_hook_) flush_hook_();
  if (head == HeadMode::KTop && (!samp_.klist || samp_.top_k < 1 || samp_.top_k > 32)) fail("GpuCore::step: HeadMode::KTop needs set_sampling() with klist and top_k 1..32");
  const uint32_t p = seq_->pos;
  const double a = now_s();
  const uint32_t k = slot_;
  write_step_row(token, k);
  DecodeExec& e = exec(use_sparse(p), head);
  const double b = now_s();
  const uint32_t ks = e.ex1 ? k : 0;
  if (e.rec_pos[ks] != p) set_position(e, p, ks);
  e.rec_pos[ks] = 0xFFFFFFFFu;   // used: the buffers are about to be executed, they are re-recorded for the next position
  const double c = now_s();
  const auto recs = e.slot(ks).recorders();
  if (e.groups.empty()) sub_->submit(recs, 0);
  else sub_->submit_chained(recs, e.groups, 0);
  const double d = now_s();
  pend_.e = &e;
  pend_.head = head;
  pend_.slot = ks;
  pend_.pos = p;
  pend_.res = StepResult{};
  pend_.res.host_write_us = (b - a) * 1e6;
  pend_.res.host_record_us = (c - b) * 1e6;
  pend_.res.host_submit_us = (d - c) * 1e6;
  pend_.t_submit = d;
  pend_.active = true;
}

void GpuCore::prefetch(HeadMode next_head) {
  if (!pend_.active) return;
  const uint32_t np = pend_.pos + 1;
  if (np >= opts_.kv_cells) return;
  DecodeExec& e = exec(use_sparse(np), next_head);
  if (!e.ex1) return;
  const uint32_t other = pend_.slot ^ 1u;
  if (&e == pend_.e && other == pend_.slot) return;   // cannot happen: same executor object is in flight
  set_position(e, np, other);
}

StepResult GpuCore::wait() {
  if (!pend_.active) fail("GpuCore::wait: no step in flight");
  const double a = now_s();
  sub_->wait_poll(0);
  const double f = now_s();
  StepResult r = pend_.res;
  r.wait_us = (f - pend_.t_submit) * 1e6;
  (void)a;
  seq_->pos = pend_.pos + 1;
  if (pend_.head != HeadMode::None) {
    volatile const uint32_t* w = result_->as<volatile uint32_t>();
    r.token = w[0];
    uint32_t lb = w[1];
    std::memcpy(&r.logit, &lb, 4);
    r.flags = w[2];
    r.k_pairs = w[3]; r.k_entries = w[6]; r.k_rows = w[7];
  }
  last_exec_ = pend_.e;
  if (pend_.head == HeadMode::Logits) last_logits_exec_ = pend_.e;
  slot_ ^= 1u;
  pend_.active = false;
  return r;
}

StepResult GpuCore::step(uint32_t token, HeadMode head) {
  submit(token, head);
  prefetch(head);
  return wait();
}

std::vector<float> GpuCore::read_logits() {
  if (!last_logits_exec_) fail("read_logits: no Logits step has run");
  std::vector<uint8_t> raw = last_logits_exec_->ws->read("logits");
  std::vector<float> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), raw.size());
  return v;
}

void GpuCore::calibrate(DecodeExec& e) {
  // One run with two timestamps per command buffer: choose the chained submits (<= split_us each, experiment S0).
  ExecOptions eo;
  eo.profile = vk::ProfileMode::Frame;
  PlanExecutor prof(*ctx_, *pipes_, e.dp->plan, *e.ws, eo);
  seq_->reset();
  std::vector<double> us(prof.command_buffers(), 1e9);
  for (uint32_t i = 0; i < 12; ++i) {
    write_step_row(i + 1, 0);
    for (const PosRef& r : e.dp->pos_refs) prof.set_u32(r.stage, r.disp, r.off, seq_->pos);
    prof.rerecord();
    sub_->submit(prof.recorders(), 0);
    sub_->wait_poll(0);
    ++seq_->pos;
    if (i >= 4) {
      auto v = prof.recorder_us();
      for (size_t k = 0; k < v.size(); ++k) us[k] = std::min(us[k], v[k]);
    }
  }
  double total = 0;
  for (double x : us) total += x;
  e.groups = StepSubmitter::split_groups(us, opts_.split_us);
  if (opts_.verbose) {
    std::string gt;
    size_t at = 0;
    for (uint32_t n : e.groups) {
      double g = 0;
      for (uint32_t i = 0; i < n; ++i) g += us[at++];
      gt += strf(" %.0f", g);
    }
    std::fprintf(stderr, "gpu: plan %s%s: %zu stages, %zu dispatches, %zu command buffers, GPU window %.0f us (profiled), %zu chained submits (profiled us:%s)\n", e.sparse ? "sparse " : "dense ",
                 e.head == HeadMode::None ? "no-head" : "head", e.dp->plan.stages().size(), e.dp->plan.dispatch_count(), us.size(), total, e.groups.size(), gt.c_str());
  }
  seq_->reset();
}

// ---- look-ahead -------------------------------------------------------------------------------------------------------------------------

void GpuCore::la_queue(uint32_t slot) {
  const uint32_t p = la_next_pos_;
  if (p >= opts_.kv_cells) fail("context full: position %u of %u", p, opts_.kv_cells);
  const double a = now_s();
  DecodeExec& e = exec(use_sparse(p), HeadMode::Greedy);
  if (!e.ex1) fail("look-ahead needs the production executors");
  if (e.rec_pos[slot] != p) set_position(e, p, slot);
  e.rec_pos[slot] = 0xFFFFFFFFu;   // about to be executed
  const double b = now_s();
  const auto recs = e.slot(slot).recorders();
  sub_->submit_chained(recs, e.groups, slot, static_cast<int>(slot));
  const double c = now_s();
  LaStep& s = la_[slot];
  s.e = &e;
  s.pos = p;
  s.queued = true;
  s.released = false;
  s.res = StepResult{};
  s.res.host_record_us = (b - a) * 1e6;
  s.res.host_submit_us = (c - b) * 1e6;
  s.res.stamp_set = sub_->last_stamp_set();
  s.res.n_submits = sub_->marks_on() ? 1u : static_cast<uint32_t>(e.groups.size());
  ++la_next_pos_;
}

void GpuCore::la_open(uint32_t slot, uint32_t token) {
  LaStep& s = la_[slot];
  if (!s.queued || s.released) fail("GpuCore::la_open: slot %u holds no queued step", slot);
  if (seq_->pos != s.pos) fail("GpuCore::la_open: the sequence is at position %u, the queued step is for %u", seq_->pos, s.pos);
  const double a = now_s();
  *result_->as<volatile uint32_t>() = kNoToken;   // the word la_token() spins on: head_final overwrites it with the token
  write_step_row(token, slot);
  // one dword at the end of the n-gram rows read back from the BAR before the gate opens (posted writes before a read have arrived)
  sub_->set_flush_probe(reinterpret_cast<volatile const uint32_t*>(sb_->row(slot, 0) + step::kPleRows + step::kPleRowCount * step::kPleRowBytes - 4));
  sub_->open_gate(slot);
  s.released = true;
  s.res.host_write_us = (now_s() - a) * 1e6;
}

void GpuCore::la_begin(uint32_t token, bool more) {
  if (pend_.active || la_active()) fail("GpuCore::la_begin: a step is in flight");
  la_next_pos_ = seq_->pos;
  la_run_ = slot_;
  la_queue(la_run_);
  la_open(la_run_, token);
  la_active_ = true;
  if (more) la_queue(la_run_ ^ 1u);
}

StepResult GpuCore::la_token() {
  if (!la_active_ || la_collect_slot_ >= 0) fail("GpuCore::la_token: no step to take (or the last one is not collected)");
  const uint32_t s = la_run_;
  LaStep& st = la_[s];
  if (!st.queued || !st.released) fail("GpuCore::la_token: the oldest step is not released");
  const double a = now_s();
  volatile const uint32_t* w = result_->as<volatile uint32_t>();
  unsigned spins = 0;
  while (w[0] == kNoToken) {
    if ((++spins & 4095u) == 0) {
      if (sub_->done(s)) {   // the fence has signalled: the word is final (a missing token would be a bug of the plan)
        if (w[0] == kNoToken) fail("GpuCore::la_token: the step finished without a token");
        break;
      }
      if (now_s() - a > 30.0) fail("GPU did not finish the step within 30 s");
    }
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  StepResult r = st.res;
  r.wait_us = (now_s() - a) * 1e6;
  r.token = w[0];
  seq_->pos = st.pos + 1;
  st.res = r;
  la_collect_slot_ = static_cast<int>(s);
  const uint32_t other = s ^ 1u;
  if (la_[other].queued) la_run_ = other;
  else la_active_ = false;   // nothing else queued: the run ends with this step (la_collect() finishes it)
  slot_ = s ^ 1u;
  return r;
}

StepResult GpuCore::la_collect() {
  if (la_collect_slot_ < 0) fail("GpuCore::la_collect: nothing to collect");
  const uint32_t s = static_cast<uint32_t>(la_collect_slot_);
  LaStep& st = la_[s];
  sub_->wait_poll(s);
  sub_->reset_gate(s);
  volatile const uint32_t* w = result_->as<volatile uint32_t>();
  uint32_t lb = w[1];
  std::memcpy(&st.res.logit, &lb, 4);
  StepResult r = st.res;
  st.queued = false;
  st.released = false;
  la_collect_slot_ = -1;
  return r;
}

void GpuCore::la_release(uint32_t token) {
  if (!la_active_ || !la_[la_run_].queued) fail("GpuCore::la_release: no queued step");
  la_open(la_run_, token);
  if (la_collect_slot_ >= 0) la_collect();   // the previous step: its fence is about to signal, its slot is free again
}

void GpuCore::la_queue_next() {
  if (la_collect_slot_ >= 0) la_collect();
  if (!la_active_ || !la_[la_run_].released) fail("GpuCore::la_queue_next: no running step to queue behind");
  const uint32_t s = la_run_ ^ 1u;
  if (la_[s].queued) fail("GpuCore::la_queue_next: a step is already queued");
  la_queue(s);
}

StepResult GpuCore::la_end(uint32_t token) {
  if (!la_active_ || !la_[la_run_].queued || la_[la_run_].released) fail("GpuCore::la_end: no queued step");
  la_release(token, false);
  return la_wait();
}

void GpuCore::la_abort() {
  sub_->open_all_gates();
  la_collect_slot_ = -1;
  for (unsigned s = 0; s < 2; ++s) {
    if (la_[s].queued) {
      try {
        sub_->wait_block(s, 10.0);
      } catch (...) {
      }
      sub_->reset_gate(s);
    }
    la_[s].queued = la_[s].released = false;
  }
  la_active_ = false;
  seq_->pos = std::min<uint32_t>(seq_->pos, opts_.kv_cells);
}

}  // namespace rue::engine
