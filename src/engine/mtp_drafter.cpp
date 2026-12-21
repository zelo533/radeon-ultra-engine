#include "engine/mtp_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/common.hpp"

namespace rue::engine {

namespace {
constexpr uint32_t kEmbBytes = 4096;               // one BF16 embedding row
constexpr uint32_t kHBytes = 8192 * 4;             // one trunk residual row
constexpr uint32_t kCatchRows = 8;
constexpr uint32_t kOffAnchorEmb = kCatchRows * kEmbBytes;
constexpr uint32_t kOffZeroH = kOffAnchorEmb + kEmbBytes;
struct PcCopy { uint64_t src, dst, step; uint32_t n, slot_words, pad0, pad1; };
}  // namespace

MtpDrafter::MtpDrafter(GpuCore& core, const MtpDrafterOptions& opts) : core_(core), opts_(opts), dump_(MtpDump::get()) {
  if (opts_.max_depth < 1 || opts_.max_depth > 4) fail("MtpDrafter: max_depth %u (1..4)", opts_.max_depth);
  vk::Context& ctx = core_.ctx();
  const double t0 = now_s();
  {   // block + shortlist head 0.72 GiB, the cache of its one attention layer, 4 MiB: the card must have it beyond the reserve (above 65,536 cells it may not)
    const uint64_t cells = core_.capacity();
    core_.require_device_memory((950ull << 20) + kv_layer_bytes(core_.kv_format().k, cells) + kv_layer_bytes(core_.kv_format().v, cells) + cells / 4 * 256 + (4ull << 20), "the MTP drafter");
  }
  MtpModelOptions mo;
  mo.ring_slots = opts_.ring_slots;
  mo.verbose = opts_.verbose;
  model_ = MtpModel::load(ctx, core_.weights_file(), mo);
  MtpStateConfig sc;
  sc.kv_cells = core_.capacity();
  sc.kv = core_.kv_format();
  state_ = std::make_unique<MtpState>(ctx, sc);
  // cells of positions that were never written (a gap, a cut) must hold finite numbers: the arena starts zeroed
  state_->kv_k.arena->fill_zero(0, state_->kv_k.arena->capacity());
  sub_ = std::make_unique<StepSubmitter>(ctx, 1);
  in_ = std::make_unique<vk::HostBuffer>(ctx, size_t(kOffZeroH) + kHBytes + 4096, vk::HostBuffer::Use::ToDevice, "mtp-drafter-in");
  res_ = std::make_unique<vk::HostBuffer>(ctx, 4096, vk::HostBuffer::Use::FromDevice, "mtp-drafter-res");
  samp_ = std::make_unique<vk::HostBuffer>(ctx, 4096, vk::HostBuffer::Use::ToDevice, "mtp-drafter-samp");
  std::memset(samp_->data(), 0, samp_->size());
  std::memset(in_->data(), 0, in_->size());
  std::memset(res_->data(), 0, res_->size());
  {
    vk::Arena::Options ao;
    ao.bytes = 2 * kHBytes;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = false;
    ao.name = "mtp-hkeep";
    keep_arena_ = std::make_unique<vk::Arena>(ctx, ao);
    h_keep_alloc_ = keep_arena_->alloc(kHBytes);
    h_keep_ = h_keep_alloc_.address;
    keep_arena_->fill_zero(0, keep_arena_->capacity());
  }
  vk::PipelineDesc d;
  d.shader = "decode_copy";
  d.spec.set(0, 0);
  d.subgroup = 32;
  copy_pipe_ = &core_.pipelines().get(d);
  keep_rec_ = std::make_unique<vk::Recorder>(ctx);
  if (opts_.verbose)
    std::fprintf(stderr, "mtp drafter: block + shortlist %.2f GiB, state %.0f MiB (%u cells), ready in %.2f s\n", (model_->weight_bytes() + model_->shortlist_bytes()) / 1073741824.0,
                 state_->device_bytes() / 1048576.0, sc.kv_cells, now_s() - t0);
}

MtpDrafter::~MtpDrafter() {
  try {
    if (sub_) sub_->wait_block(0, 5.0);
  } catch (...) {
  }
}

uint64_t MtpDrafter::device_bytes() const { return model_->weight_bytes() + model_->shortlist_bytes() + state_->device_bytes(); }

float MtpDrafter::confidence_of(float margin) {
  if (!(margin > 0.0f)) return 0.0f;
  return 1.0f - std::exp(-margin * 0.5f);
}

void MtpDrafter::warm() {
  for (uint32_t m = 1; m <= kCatchRows; ++m) catchup_for(m);
  for (uint32_t d = 1; d <= opts_.max_depth; ++d) chain_for(d, 0xFFFFFFFFu);
}

MtpChain& MtpDrafter::chain_for(uint32_t depth, uint32_t first_sparse, bool noise) {
  const ChainKey key{depth, first_sparse, noise};
  auto it = chains_.find(key);
  if (it != chains_.end()) return *it->second;
  MtpChainConfig cc;
  cc.depth = depth;
  cc.first_sparse = first_sparse;
  cc.two_stage_head = opts_.two_stage_head;
  cc.noise = noise;
  auto c = std::make_unique<MtpChain>(core_.ctx(), core_.pipelines(), *model_, *state_, cc, res_->address(), false, vk::ProfileMode::Off, noise ? samp_->address() : 0);
  MtpChain& ref = *c;
  chains_[key] = std::move(c);
  return ref;
}

MtpCatchup& MtpDrafter::catchup_for(uint32_t rows) {
  auto it = catchups_.find(rows);
  if (it != catchups_.end()) return *it->second;
  auto c = std::make_unique<MtpCatchup>(core_.ctx(), core_.pipelines(), *model_, *state_, rows);
  MtpCatchup& ref = *c;
  catchups_[rows] = std::move(c);
  return ref;
}

void MtpDrafter::write_emb(uint32_t offset, uint32_t token) { std::memcpy(in_->data() + offset, core_.host().embedding_row(token), kEmbBytes); }

void MtpDrafter::record_copy(vk::Recorder& rec, uint64_t src, uint64_t dst) {
  PcCopy pc{};
  pc.src = src;
  pc.dst = dst;
  pc.n = 8192;
  pc.slot_words = 8192;
  rec.begin();
  rec.barrier();
  rec.dispatch(*copy_pipe_, pc, 32, 1, 1, "h_keep");
  rec.barrier();
  rec.end();
}

double MtpDrafter::run(const std::vector<const vk::Recorder*>& recs) {
  sub_->submit(recs, 0);
  const double t = now_s();
  sub_->wait_poll(0);
  return (now_s() - t) * 1e6;
}

void MtpDrafter::truncate(uint32_t pos) {
  settle();
  if (dump_) dump_->new_request(pos);
  if (pos >= committed_end_) {
    exact_upto_ = std::min(exact_upto_, pos);
    return;
  }
  if (pos == 0) model_->reset_ring();
  h_exact_ = (pos == 0);
  committed_end_ = pos;
  exact_upto_ = std::min(exact_upto_, pos);
}

void MtpDrafter::align(uint32_t p0) {
  if (p0 != committed_end_) {   // a gap (positions never committed) or an overlap (a re-commit): cut back to p0; the h of row p0 - 1 is then unknown
    if (p0 < committed_end_) truncate(p0);
    else committed_end_ = p0;
    h_exact_ = (p0 == 0);
    exact_upto_ = std::min(exact_upto_, p0);
  }
}

uint64_t MtpDrafter::prefill_begin(uint32_t p0) {
  settle();
  align(p0);
  return (p0 > 0 && h_exact_) ? h_keep_ : in_->address(kOffZeroH);
}

void MtpDrafter::commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) { commit_impl(p0, tokens, f, false); }

void MtpDrafter::commit_lazy(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  // Under the dump nothing is kept back or started early: the dump chain reads the cell and the h_keep of the last catch-up pass, and every anchor is dumped once.
  if (dump_ || !(handover_flags() & kHandoverMtp) || f.mtp_done) commit_impl(p0, tokens, f, false);
  else commit_impl(p0, tokens, f, true);
}

void MtpDrafter::commit_async() {
  if (!held_on_ || async_on_) return;
  sub_->submit(held_, 0);
  held_on_ = false;
  async_on_ = true;
}

void MtpDrafter::settle() {
  if (fl_.on) {
    sub_->wait_poll(0);
    fl_.on = false;
    return;
  }
  if (async_on_) {
    sub_->wait_poll(0);
    async_on_ = false;
    return;
  }
  if (!held_on_) return;
  held_on_ = false;
  const double gpu = run(held_);
  timing_.commit_gpu_us += gpu;
}

void MtpDrafter::commit_impl(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f, bool keep_last) {
  settle();
  const double t0 = now_s();
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  if (n == 0) return;
  if (f.r_final == 0) fail("MtpDrafter::commit: the verifier provides no r_final features");
  align(p0);
  if (dump_) dump_->on_commit(p0, tokens.data(), tokens.size());
  if (dump_ && dump_->started() && !f.mtp_done) {
    commit_dump(p0, tokens, f);
    timing_.commit_us += (now_s() - t0) * 1e6;
    return;
  }
  for (uint32_t t : tokens) model_->observe(t);
  if (f.mtp_done) {   // the batched prompt read wrote the cells of these rows and kept the last row's h in h_keep (the same state the passes below leave)
    committed_end_ = p0 + n;
    exact_upto_ = p0 + n;
    h_exact_ = true;
    timing_.commits++;
    timing_.rows += n;
    timing_.commit_us += (now_s() - t0) * 1e6;
    return;
  }
  uint32_t r = exact_upto_ > p0 ? std::min(n, exact_upto_ - p0) : 0;   // row 0 already has its exact cell from the chain that started at this anchor
  double gpu = 0;
  uint64_t passes = 0;
  const uint64_t zero_h = in_->address(kOffZeroH);
  while (r < n) {
    uint32_t m;
    uint64_t h;
    uint32_t h_stride;
    if (r == 0) {   // the h of the row before the call: the kept row (or zero at the start of a sequence / after a cut)
      m = 1;
      h = (p0 > 0 && h_exact_) ? h_keep_ : zero_h;
      h_stride = kHBytes;
    } else {
      m = std::min(kCatchRows, n - r);
      h = f.r_final + uint64_t(r - 1) * f.r_final_stride;
      h_stride = f.r_final_stride;
    }
    for (uint32_t i = 0; i < m; ++i) write_emb(i * kEmbBytes, tokens[r + i]);
    MtpCatchup& cu = catchup_for(m);
    cu.bind(p0 + r, h, h_stride, in_->address(0), kEmbBytes);
    std::vector<const vk::Recorder*> recs = cu.recorders();
    const bool last = r + m >= n;
    if (last) {
      record_copy(*keep_rec_, f.r_final + uint64_t(n - 1) * f.r_final_stride, h_keep_);
      recs.push_back(keep_rec_.get());
    }
    if (keep_last && last) {   // the propose() that follows submits this pass together with its chain
      held_ = recs;
      held_on_ = true;
    } else {
      gpu += run(recs);
    }
    ++passes;
    r += m;
  }
  if (passes == 0) {   // nothing to compute, the h of the last row still has to be kept
    record_copy(*keep_rec_, f.r_final + uint64_t(n - 1) * f.r_final_stride, h_keep_);
    if (keep_last) {
      held_ = {keep_rec_.get()};
      held_on_ = true;
    } else {
      gpu += run({keep_rec_.get()});
    }
  }
  committed_end_ = p0 + n;
  exact_upto_ = p0 + n;
  h_exact_ = true;
  timing_.commits++;
  timing_.rows += n;
  timing_.passes += passes;
  timing_.commit_gpu_us += gpu;
  timing_.commit_us += (now_s() - t0) * 1e6;
}

// Everything of a chain up to its submit (the card works on it when this returns): the shortlist ring and the anchor's embedding are written, the chain is re-recorded for this position,
// and the catch-up pass kept back by commit_lazy() goes first in the same submit. false: no chain can run (nothing to propose, no cell for the last step).
bool MtpDrafter::begin_chain(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) {
  if (k == 0 || pos != committed_end_) return false;
  const uint32_t depth = std::min({k, opts_.max_depth, 4u});
  if (pos + depth > core_.capacity()) return false;   // the block's cache has no cell for the last step
  model_->observe(anchor);
  write_emb(kOffAnchorEmb, anchor);
  const uint32_t fs = pos >= 2051 ? 0u : (pos + depth > 2051 ? 2051 - pos : 0xFFFFFFFFu);
  const bool noise = opts_.noise && sampling.temperature > 0.0f;
  if (noise) {   // the target's draw of position pos + j + 1 (step j proposes the token that follows the token at position pos + j)
    const float a = 1.0f / sampling.temperature;
    uint32_t abits;
    std::memcpy(&abits, &a, 4);
    for (uint32_t j = 0; j < depth; ++j) {
      uint32_t* w = samp_->as<uint32_t>(size_t(j) * 32);
      w[0] = 1u; w[1] = abits; w[2] = pos + j + 1; w[3] = static_cast<uint32_t>(sampling.seed); w[4] = static_cast<uint32_t>(sampling.seed >> 32);
      w[5] = w[6] = w[7] = 0;
    }
  }
  MtpChain& ch = chain_for(depth, fs, noise);
  const uint64_t h = (pos > 0 && h_exact_) ? h_keep_ : in_->address(kOffZeroH);
  if (dump_) {
    dump_->on_anchor(anchor, pos);
    if (h_exact_) dump_chain(anchor, pos, h);
  }
  const double tb = now_s();
  ch.bind(pos, h, in_->address(kOffAnchorEmb));
  timing_.propose_bind_us += (now_s() - tb) * 1e6;
  std::vector<const vk::Recorder*> recs;
  if (held_on_) {   // the last catch-up pass of the commit goes first: the chain's first step reads the cell it writes and h_keep
    recs = held_;
    held_on_ = false;
  }
  const std::vector<const vk::Recorder*> cr = ch.recorders();
  recs.insert(recs.end(), cr.begin(), cr.end());
  sub_->submit(recs, 0);
  if (h_exact_ || pos == 0) exact_upto_ = std::max(exact_upto_, pos + 1);
  fl_ = Chain{true, anchor, pos, depth, noise ? sampling.seed + 1 : 0, now_s()};
  return true;
}

bool MtpDrafter::prelaunch(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) {
  if (dump_ || !(handover_flags() & kHandoverMtp) || fl_.on || async_on_) return false;
  return begin_chain(anchor, pos, k, sampling);
}

Proposal MtpDrafter::propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) {
  Proposal out;
  if (k == 0 || pos != committed_end_) return out;
  if (async_on_) settle();
  const double t0 = now_s();
  const uint32_t depth = std::min({k, opts_.max_depth, 4u});
  const bool noise = opts_.noise && sampling.temperature > 0.0f;
  if (fl_.on && !(fl_.anchor == anchor && fl_.pos == pos && fl_.depth == depth && fl_.noise_seed == (noise ? sampling.seed + 1 : 0))) {   // started for another request: let it finish, its result is not this one's
    sub_->wait_poll(0);
    fl_.on = false;
  }
  if (!fl_.on && !begin_chain(anchor, pos, k, sampling)) return out;
  const double tw = now_s();
  sub_->wait_poll(0);
  fl_.on = false;
  const double gpu = (now_s() - tw) * 1e6;
  for (uint32_t j = 0; j < depth; ++j) {
    MtpStepRecord rec;
    std::memcpy(&rec, res_->data() + size_t(j) * 32, 32);
    out.tokens.push_back(rec.token);
    out.margin.push_back(rec.margin);
    out.confidence.push_back(confidence_of(rec.margin));
    if (opts_.gate && rec.margin < opts_.gate_margin[std::min(j, 3u)]) break;   // the token of this step is still offered, nothing behind it
  }
  if (dump_ && h_exact_ && pos + 4 <= 2047) {   // the round's own chain against the dump chain of the same anchor
    bool same = true;
    for (uint32_t j = 0; j < depth; ++j) {
      MtpStepRecord rec;
      std::memcpy(&rec, res_->data() + size_t(j) * 32, 32);
      if (rec.token != last_dump_tok_[j] || rec.margin != last_dump_margin_[j]) same = false;
    }
    dump_->count_check(same);
  }
  out.gpu_us = gpu;
  timing_.proposes++;
  timing_.steps += depth;
  timing_.propose_gpu_us += gpu;
  timing_.propose_us += (now_s() - t0) * 1e6;
  return out;
}

// ---- measuring: the dump of the head input (RUE_MTP_DUMP) ------------------------------------------------------------------------------
// The dump chain at `anchor` / `pos`: the exact chain of propose() (same plan, depth 4, dense attention), one command buffer per stage, run step by step; after every step the head's
// input (act32 q, d of the head mixer's output) and the step's result record are copied out. h_addr = the trunk residual of the row before `pos`.
bool MtpDrafter::dump_chain(uint32_t anchor, uint32_t pos, uint64_t h_addr) {
  if (pos + 4 > 2047 || pos + 4 > core_.capacity()) return false;   // beyond that the chain uses the indexer plan: not dumped
  if (!dump_chain_) {
    MtpChainConfig cc;
    cc.depth = 4;
    cc.two_stage_head = opts_.two_stage_head;
    dump_chain_ = std::make_unique<MtpChain>(core_.ctx(), core_.pipelines(), *model_, *state_, cc, res_->address(), /*parity*/ true);
  }
  write_emb(kOffAnchorEmb, anchor);
  MtpChain& ch = *dump_chain_;
  ch.bind(pos, h_addr, in_->address(kOffAnchorEmb));
  const MtpChainPlan& pl = ch.plan();
  MtpDumpRec rec;
  std::memset(&rec, 0, sizeof rec);
  rec.req = dump_->req();
  rec.pos = static_cast<int32_t>(pos);
  rec.anchor = static_cast<int32_t>(anchor);
  for (uint32_t j = 0; j < 4; ++j) {
    run(ch.exec().recorders(pl.step_stage[j], pl.step_stage[j + 1] - 1));
    MtpStepRecord sr;
    std::memcpy(&sr, res_->data() + size_t(j) * 32, 32);
    rec.tok[j] = sr.token;
    rec.margin[j] = sr.margin;
    rec.logit1[j] = sr.logit;
    rec.tok2[j] = sr.token2;
    rec.logit2[j] = sr.logit2;
    last_dump_tok_[j] = sr.token;
    last_dump_margin_[j] = sr.margin;
    const std::vector<uint8_t> q = ch.ws().read("x.a.q"), d = ch.ws().read("x.a.d");
    if (q.size() < 2048 || d.size() < 256) fail("MtpDrafter: the head input buffers hold %zu / %zu bytes", q.size(), d.size());
    std::memcpy(rec.xq[j], q.data(), 2048);
    std::memcpy(rec.xd[j], d.data(), 256);
  }
  dump_->add(rec);
  return true;
}

// commit() for generated rows under the dump: the rows one at a time (a catch-up pass of one row each), and after every row except the last the dump chain of the next anchor (its token is
// the next row's). The last row's chain is the next round's own propose(). The ring of recent tokens grows with the rows, as it did when each of these anchors started a round.
void MtpDrafter::commit_dump(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  const uint64_t zero_h = in_->address(kOffZeroH);
  double gpu = 0;
  for (uint32_t r = 0; r < n; ++r) {
    model_->observe(tokens[r]);
    const uint32_t q = p0 + r;
    if (!(exact_upto_ > q)) {   // the row's cell is not there yet (the chain that started at this anchor wrote it otherwise)
      const uint64_t h = r == 0 ? ((p0 > 0 && h_exact_) ? h_keep_ : zero_h) : f.r_final + uint64_t(r - 1) * f.r_final_stride;
      write_emb(0, tokens[r]);
      MtpCatchup& cu = catchup_for(1);
      cu.bind(q, h, r == 0 ? kHBytes : f.r_final_stride, in_->address(0), kEmbBytes);
      gpu += run(cu.recorders());
    }
    committed_end_ = q + 1;
    exact_upto_ = q + 1;
    h_exact_ = true;
    if (r + 1 < n) {
      model_->observe(tokens[r + 1]);
      if (dump_chain(tokens[r + 1], q + 1, f.r_final + uint64_t(r) * f.r_final_stride)) exact_upto_ = q + 2;   // the chain's first step wrote the exact cell of its own anchor
    }
  }
  record_copy(*keep_rec_, f.r_final + uint64_t(n - 1) * f.r_final_stride, h_keep_);
  gpu += run({keep_rec_.get()});
  committed_end_ = p0 + n;
  exact_upto_ = p0 + n;
  h_exact_ = true;
  timing_.commits++;
  timing_.rows += n;
  timing_.passes += n;
  timing_.commit_gpu_us += gpu;
}

}  // namespace rue::engine
