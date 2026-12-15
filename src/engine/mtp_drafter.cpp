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

MtpDrafter::MtpDrafter(GpuCore& core, const MtpDrafterOptions& opts) : core_(core), opts_(opts) {
  if (opts_.max_depth < 1 || opts_.max_depth > 4) fail("MtpDrafter: max_depth %u (1..4)", opts_.max_depth);
  vk::Context& ctx = core_.ctx();
  const double t0 = now_s();
  MtpModelOptions mo;
  mo.ring_slots = opts_.ring_slots;
  mo.verbose = opts_.verbose;
  model_ = MtpModel::load(ctx, core_.weights_file(), mo);
  MtpStateConfig sc;
  sc.kv_cells = core_.capacity();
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
  align(p0);
  return (p0 > 0 && h_exact_) ? h_keep_ : in_->address(kOffZeroH);
}

void MtpDrafter::commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  const double t0 = now_s();
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  if (n == 0) return;
  if (f.r_final == 0) fail("MtpDrafter::commit: the verifier provides no r_final features");
  align(p0);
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
    gpu += run(recs);
    ++passes;
    r += m;
  }
  if (passes == 0) {   // nothing to compute, the h of the last row still has to be kept
    record_copy(*keep_rec_, f.r_final + uint64_t(n - 1) * f.r_final_stride, h_keep_);
    gpu += run({keep_rec_.get()});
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

Proposal MtpDrafter::propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) {
  Proposal out;
  if (k == 0 || pos != committed_end_) return out;
  const double t0 = now_s();
  const uint32_t depth = std::min({k, opts_.max_depth, 4u});
  if (pos + depth > core_.capacity()) return out;   // the block's cache has no cell for the last step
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
  const double tb = now_s();
  ch.bind(pos, h, in_->address(kOffAnchorEmb));
  timing_.propose_bind_us += (now_s() - tb) * 1e6;
  const double gpu = run(ch.recorders());
  if (h_exact_ || pos == 0) exact_upto_ = std::max(exact_upto_, pos + 1);
  for (uint32_t j = 0; j < depth; ++j) {
    MtpStepRecord rec;
    std::memcpy(&rec, res_->data() + size_t(j) * 32, 32);
    out.tokens.push_back(rec.token);
    out.margin.push_back(rec.margin);
    out.confidence.push_back(confidence_of(rec.margin));
    if (opts_.gate && rec.margin < opts_.gate_margin[std::min(j, 3u)]) break;   // the token of this step is still offered, nothing behind it
  }
  out.gpu_us = gpu;
  timing_.proposes++;
  timing_.steps += depth;
  timing_.propose_gpu_us += gpu;
  timing_.propose_us += (now_s() - t0) * 1e6;
  return out;
}

}  // namespace rue::engine
