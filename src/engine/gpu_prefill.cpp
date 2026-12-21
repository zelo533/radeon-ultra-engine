#include "engine/gpu_prefill.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/plan.hpp"

namespace rue::engine {

struct GpuPrefill::Prepared {
  std::unique_ptr<PrefillPlan> plan;
  std::unique_ptr<PlanExecutor> ex;
  uint32_t pos0 = 0, T = 0, slot = 0;
  PrefillMtp mtp;    // the draft block's addresses of this chunk (ChunkSpec::mtp points here)
};

GpuPrefill::GpuPrefill(GpuCore& core, const PrefillOptions& opts) : core_(core), opts_(opts) {
  cap_ = std::max(16u, (opts_.chunk + 15u) / 16u * 16u);
  pcfg_.cap_tokens = cap_;
  pcfg_.kv_cells = core.capacity();
  pcfg_.taps = opts_.taps;
  pcfg_.mtp = opts_.mtp;
  // the indexer scores of a chunk are made in groups of idx_group rows (score buffer = group x blocks floats): 1,024 rows up to 65,536 cells as always; above it 512, so that the buffer stays what it was (64 MiB:
  // 32,768 blocks x 512 rows instead of 128 MiB). Rows are independent and a group is a multiple of 16 rows: the results do not depend on the group. RUE_PF_IDXGROUP sets it.
  if (core.capacity() > 65536) pcfg_.idx_group = 512;
  if (const std::string e = env_str("RUE_PF_IDXGROUP"); !e.empty()) pcfg_.idx_group = static_cast<uint32_t>(std::stoul(e));
  const double t0 = now_s();
  if (opts_.auto_chunk) {
    // Contexts above 65,536 cells. The candidates, in the order of preference: the chunk as asked (4,096) and 2,048, with the DFlash2 drafter, then without it (its tap arrays are not kept either). A chunk of 2,048 reads
    // 7 % slower and gives the same output as one of 4,096 (research/q4ctx/RESULT.md); a smaller one gives other floats (the kernels pick other variants below 2,048 rows) and is never chosen.
    const uint64_t avail = core.ctx().device_memory_available(GpuCore::optional_reserve());
    const uint32_t top = cap_;
    bool chosen = false;
    for (int pass = 0; pass < (opts_.taps ? 2 : 1) && !chosen; ++pass) {
      const bool with_d2 = pass == 0;
      for (uint32_t c : {top, 2048u}) {
        if (c > top) continue;
        pcfg_.cap_tokens = c;
        pcfg_.taps = opts_.taps && with_d2;
        ChunkSpec s;
        s.T = c;
        s.pos0 = 2040;
        s.superset = true;
        const uint64_t total = layout_workspace(build_prefill_plan(core.model(), core.seq(), pcfg_, s)->plan, opts_.parity).total;
        const uint64_t after = opts_.reserve_after - (with_d2 ? 0 : std::min(opts_.reserve_after, opts_.reserve_dflash2));
        if (opts_.verbose) std::fprintf(stderr, "gpu: prefill: chunk %u%s: workspace %.0f MiB + %.0f MiB for the drafters and the checkpoint, %.0f MiB available\n", c, with_d2 ? "" : " without DFlash2", total / 1048576.0, after / 1048576.0, avail / 1048576.0);
        if (total + after <= avail) {
          cap_ = c;
          d2_dropped_ = !with_d2 && opts_.taps;
          chosen = true;
          break;
        }
      }
    }
    if (!chosen) {   // nothing fits: the smallest of the chunks without DFlash2 (the drafters' own checks then say what does not fit)
      cap_ = std::min<uint32_t>(top, 2048u);
      d2_dropped_ = opts_.taps;
    }
    if (d2_dropped_) opts_.taps = false;
    pcfg_.cap_tokens = cap_;
    pcfg_.taps = opts_.taps;
    if (cap_ != top || d2_dropped_)
      std::fprintf(stderr, "gpu: prefill: the context of %u cells leaves room for chunks of %u tokens%s (RUE_PREFILL_CHUNK sets it)\n", core.capacity(), cap_, d2_dropped_ ? " and no DFlash2 drafter" : "");
  }
  // the workspace is laid out from the SUPERSET plan (every stage kind of a chunk that crosses position 2,051)
  {
    ChunkSpec s;
    s.T = cap_;
    s.pos0 = 2040;
    s.superset = true;
    auto sp = build_prefill_plan(core.model(), core.seq(), pcfg_, s);
    ws_ = std::make_unique<Workspace>(core.ctx(), sp->plan, opts_.parity);
    // pipelines: record the superset plan once (creates every pipeline of the full-chunk path); a small chunk uses other expert variants
    ExecOptions weo;
    weo.parity = opts_.parity;
    PlanExecutor warm(core.ctx(), core.pipelines(), sp->plan, *ws_, weo);
    ChunkSpec small;
    small.T = std::min<uint32_t>(cap_, 64);   // (a chunk capacity below 64 used to fail here: the warm-up plan was larger than the workspace)
    small.pos0 = 0;
    auto sp2 = build_prefill_plan(core.model(), core.seq(), pcfg_, small);
    PlanExecutor warm2(core.ctx(), core.pipelines(), sp2->plan, *ws_, weo);
    ChunkSpec mid;
    mid.T = std::min<uint32_t>(cap_, 512);
    mid.pos0 = 0;
    auto sp3 = build_prefill_plan(core.model(), core.seq(), pcfg_, mid);
    PlanExecutor warm3(core.ctx(), core.pipelines(), sp3->plan, *ws_, weo);
  }
  for (int i = 0; i < 2; ++i) {
    emb_[i] = std::make_unique<vk::HostBuffer>(core.ctx(), size_t(cap_) * kEmbRowBytes, vk::HostBuffer::Use::ToDevice, "prefill.emb");
    ple_[i] = std::make_unique<vk::HostBuffer>(core.ctx(), size_t(cap_) * kPleRowBytes, vk::HostBuffer::Use::ToDevice, "prefill.ple");
  }
  if (opts_.verbose)
    std::fprintf(stderr, "gpu: prefill: chunk %u tokens, workspace %.0f MiB, staging 2 x %.1f MiB, ready in %.2f s\n", cap_, ws_->bytes() / 1048576.0,
                 double(cap_) * (kEmbRowBytes + kPleRowBytes) / 1048576.0, now_s() - t0);
}

GpuPrefill::~GpuPrefill() = default;

uint64_t GpuPrefill::workspace_bytes() const { return ws_->bytes(); }

void GpuPrefill::fill_rows(const std::vector<uint32_t>& all, uint32_t pos0, uint32_t T, uint32_t slot) const {
  const HostStep& hs = core_.host();
  uint8_t* emb = emb_[slot]->data();
  uint8_t* ple = ple_[slot]->data();
  const unsigned nt = std::max(1u, std::min<unsigned>(opts_.host_threads, (T + 255) / 256));
  auto work = [&](unsigned k) {
    const uint32_t a = static_cast<uint32_t>(uint64_t(T) * k / nt), b = static_cast<uint32_t>(uint64_t(T) * (k + 1) / nt);
    int32_t rows[16];
    for (uint32_t t = a; t < b; ++t) {
      hs.hasher().rows_at(all.data(), pos0 + t, rows);
      hs.copy_embedding(all[pos0 + t], emb + size_t(t) * kEmbRowBytes);
      hs.gather_ple(rows, ple + size_t(t) * kPleRowBytes);
    }
  };
  std::vector<std::thread> th;
  for (unsigned k = 1; k < nt; ++k) th.emplace_back(work, k);
  work(0);
  for (auto& t : th) t.join();
}

void GpuPrefill::attach_mtp(const MtpModel* model, const MtpState* state, uint64_t h_keep) {
  mtp_.model = model;
  mtp_.state = state;
  mtp_.h_keep = h_keep;
  mtp_.h_prev = h_keep;
}

std::unique_ptr<GpuPrefill::Prepared> GpuPrefill::prepare(const std::vector<uint32_t>& all, uint32_t pos0, uint32_t T, uint32_t slot) {
  (void)all;
  auto p = std::make_unique<Prepared>();
  ChunkSpec c;
  c.T = T;
  c.pos0 = pos0;
  if (mtp_attached()) {
    p->mtp = mtp_;
    p->mtp.h_prev = (pos0 == mtp_first_pos_ && mtp_h_first_ != 0) ? mtp_h_first_ : mtp_.h_keep;   // the first chunk of the feed: what the drafter says; later chunks: the row the previous chunk kept
    c.mtp = &p->mtp;
  }
  c.emb_rows = emb_[slot]->address();
  c.ple_rows = ple_[slot]->address();
  p->plan = build_prefill_plan(core_.model(), core_.seq(), pcfg_, c);
  ExecOptions eo;
  eo.parity = opts_.parity;
  if (opts_.stage_cbs && !opts_.parity) eo.max_stages_per_cb = 1;
  if (opts_.profile) eo.profile = vk::ProfileMode::Stages;
  p->ex = std::make_unique<PlanExecutor>(core_.ctx(), core_.pipelines(), p->plan->plan, *ws_, eo);
  p->pos0 = pos0;
  p->T = T;
  p->slot = slot;
  return p;
}

uint32_t GpuPrefill::feed(std::span<const int32_t> tokens, uint32_t from, uint32_t to, const std::function<bool(int, int)>& progress) {
  SeqState& seq = core_.seq();
  if (seq.pos != from || seq.tokens.size() != from) fail("GpuPrefill::feed: the sequence is at position %u (%zu tokens), the call starts at %u", seq.pos, seq.tokens.size(), from);
  if (to > tokens.size() || to < from) fail("GpuPrefill::feed: range [%u, %u) of %zu tokens", from, to, tokens.size());
  if (to > core_.capacity()) fail("GpuPrefill::feed: position %u exceeds the context capacity %u", to, core_.capacity());
  stats_ = PrefillStats{};
  mtp_first_pos_ = from;
  if (to == from) return from;
  std::vector<uint32_t> all(tokens.begin(), tokens.begin() + to);
  for (uint32_t i = 0; i < from; ++i)
    if (all[i] != seq.tokens[i]) fail("GpuPrefill::feed: token %u differs from the sequence history", i);
  const double t_start = now_s();
  std::map<std::string, std::pair<uint32_t, double>> prof;
  uint32_t pos = from;
  auto chunk_len = [&](uint32_t p) { return std::min<uint32_t>(cap_, to - p); };
  // first chunk: rows filled before anything runs
  {
    const double a = now_s();
    fill_rows(all, pos, chunk_len(pos), 0);
    stats_.host_wait_s += now_s() - a;
  }
  uint32_t slot = 0;
  double b0 = now_s();
  std::unique_ptr<Prepared> cur = prepare(all, pos, chunk_len(pos), slot);
  stats_.build_s += now_s() - b0;
  while (cur) {
    if (progress && !progress(static_cast<int>(pos), static_cast<int>(to))) break;
    const uint32_t T = cur->T;
    StepSubmitter& sub = core_.submitter();
    const bool hooked = static_cast<bool>(block_hook) || static_cast<bool>(stage_hook);
    running_plan_ = cur->plan.get();
    if (opts_.poison) {   // the card is idle here (the previous chunk was waited for); the next chunk's staging slot is not being written yet
      uint32_t* e = reinterpret_cast<uint32_t*>(emb_[cur->slot]->data());
      uint32_t* pl = reinterpret_cast<uint32_t*>(ple_[cur->slot]->data());
      uint32_t* e0 = e + size_t(T) * (kEmbRowBytes / 4);
      uint32_t* e1 = e + size_t(cap_) * (kEmbRowBytes / 4);
      uint32_t* p0 = pl + size_t(T) * (kPleRowBytes / 4);
      uint32_t* p1 = pl + size_t(cap_) * (kPleRowBytes / 4);
      if (opts_.poison_pattern == kPoisonRandom) {
        ws_->arena().fill_hash(0, ws_->arena().capacity() & ~size_t(3), ++poison_seq_);
        uint64_t x = 0x2545f4914f6cdd1dull ^ poison_seq_;
        auto rnd = [&]() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<uint32_t>(x >> 16); };
        for (uint32_t* q = e0; q < e1; ++q) *q = rnd();
        for (uint32_t* q = p0; q < p1; ++q) *q = rnd();
      } else {
        ws_->arena().fill_u32(0, ws_->arena().capacity() & ~size_t(3), opts_.poison_pattern);
        std::fill(e0, e1, opts_.poison_pattern);
        std::fill(p0, p1, opts_.poison_pattern);
      }
    }
    if (!hooked) {
      sub.submit(cur->ex->recorders(), 0);
    } else if (stage_hook) {
      const auto& st = cur->plan->plan.stages();
      for (size_t i = 0; i < st.size(); ++i) {
        sub.submit(cur->ex->recorders(i, i), 0);
        sub.wait_block(0, 600.0);
        stage_hook(pos, T, st[i].name, *ws_);
      }
    } else {
      const auto& st = cur->plan->plan.stages();
      for (size_t i = 0; i < st.size();) {
        size_t j = i;
        while (j + 1 < st.size() && st[j + 1].unit == st[i].unit) ++j;
        sub.submit(cur->ex->recorders(i, j), 0);
        sub.wait_block(0, 600.0);
        block_hook(pos, T, st[i].unit == "start" ? -1 : std::atoi(st[i].unit.c_str() + 1), *ws_);
        i = j + 1;
      }
    }
    const uint32_t npos = pos + T;
    std::unique_ptr<Prepared> next;
    std::thread filler;
    if (npos < to) {
      const uint32_t nslot = slot ^ 1u, nT = chunk_len(npos);
      filler = std::thread([&, nslot, nT, npos] { fill_rows(all, npos, nT, nslot); });
      b0 = now_s();
      next = prepare(all, npos, nT, nslot);
      stats_.build_s += now_s() - b0;
    }
    const double w0 = now_s();
    if (!hooked) sub.wait_block(0, 600.0);
    stats_.gpu_s += now_s() - w0;
    if (filler.joinable()) {
      const double a = now_s();
      filler.join();
      stats_.host_wait_s += now_s() - a;
    }
    if (chunk_hook) chunk_hook(pos, T);   // the chunk is complete on the card, R2 holds its final residuals; the next chunk is not submitted yet
    if (opts_.profile) {
      for (const auto& g : cur->ex->profile_groups()) {
        auto& e = prof[g.group];
        e.first += g.count;
        e.second += g.total_us;
      }
    }
    // the chunk is in the state: bookkeeping
    seq.tokens.insert(seq.tokens.end(), all.begin() + pos, all.begin() + pos + T);
    seq.pos = npos;
    pos = npos;
    ++stats_.chunks;
    stats_.tokens += T;
    last_T_ = T;
    last_plan_ = std::move(cur->plan);
    cur = std::move(next);
    slot ^= 1u;
  }
  running_plan_ = nullptr;
  stats_.total_s = now_s() - t_start;
  for (auto& kv : prof) stats_.groups.push_back({kv.first, kv.second.first, kv.second.second});
  std::sort(stats_.groups.begin(), stats_.groups.end(), [](const auto& a, const auto& b) { return a.us > b.us; });
  if (opts_.profile && stats_.tokens) {
    std::fprintf(stderr, "prefill profile: %u tokens in %u chunks, %.1f ms wall (profiled run: stages drain the GPU)\n", stats_.tokens, stats_.chunks, stats_.total_s * 1e3);
    double sum = 0;
    for (auto& g : stats_.groups) sum += g.us;
    for (auto& g : stats_.groups) std::fprintf(stderr, "  %-14s %5u stages %9.2f us/token\n", g.name.c_str(), g.count / std::max(1u, stats_.chunks), g.us / stats_.tokens);
    std::fprintf(stderr, "  %-14s              %9.2f us/token\n", "SUM", sum / stats_.tokens);
  }
  return pos;
}

uint64_t GpuPrefill::tap_address(uint32_t j) const {
  static const int layers[5] = {20, 24, 28, 32, 36};
  if (!opts_.taps || j >= 5) fail("GpuPrefill::tap_address: no tap arrays (PrefillOptions::taps) or index %u out of range", j);
  return ws_->address(strf("tap.x%d", layers[j]));
}

std::vector<GpuPrefill::Tap> GpuPrefill::taps() const {
  std::vector<Tap> v;
  if (!last_plan_) return v;
  v.push_back({"R", ws_->address("R2"), uint64_t(last_T_) * 4 * 2048 * 4, last_T_});
  for (const std::string& n : last_plan_->tap_names) v.push_back({n, ws_->address(n), uint64_t(last_T_) * 2048 * 4, last_T_});
  return v;
}

}  // namespace rue::engine
