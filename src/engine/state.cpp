#include "engine/state.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>

#include "engine/kv_cache.hpp"
#include "engine/poison_env.hpp"

namespace rue::engine {

void verify_dims(const gguf::File& m) {
  auto chk = [&](const char* key, uint64_t want) {
    if (!m.has(key)) fail("model file has no key '%s'", key);
    uint64_t got = m.get_uint(key);
    if (got != want) fail("model constant mismatch: %s = %llu in the file, the engine was written for %llu", key, (unsigned long long)got, (unsigned long long)want);
  };
  chk("qwen4exp.embedding_length", dims::n_embd);
  chk("qwen4exp.ssm.state_size", dims::gdn_head_dim);
  chk("qwen4exp.ssm.time_step_rank", dims::gdn_heads);
  chk("qwen4exp.ssm.conv_kernel", dims::gdn_conv_hist + 1);
  chk("qwen4exp.ssm.inner_size", dims::gdn_heads * dims::gdn_head_dim);
  chk("qwen4exp.attention.head_count_kv", dims::kv_heads);
  chk("qwen4exp.attention.key_length", dims::head_dim);
  chk("qwen4exp.attention.value_length", dims::head_dim);
  chk("qwen4exp.attention.indexer.key_length", dims::idx_dim);
  chk("qwen4exp.hyper_connection.count", dims::hc_streams);
  chk("qwen4exp.ple.conv_kernel", 4);
}

SmallLayout small_layout() {
  SmallLayout l;
  uint64_t off = 0;
  auto put = [&](uint64_t* at, uint64_t* bytes, uint64_t n) {
    *at = off;
    *bytes = n;
    off += (n + 255) / 256 * 256;
  };
  put(&l.gdn_state, &l.gdn_state_bytes, uint64_t(dims::n_gdn) * dims::gdn_heads * dims::gdn_head_dim * dims::gdn_head_dim * 4);
  put(&l.gdn_conv, &l.gdn_conv_bytes, uint64_t(dims::n_gdn) * dims::gdn_conv_ring * dims::gdn_channels * 4);
  put(&l.ple_conv, &l.ple_conv_bytes, uint64_t(dims::ple_conv_ring) * dims::ple_channels * 4);
  put(&l.idx_raw, &l.idx_raw_bytes, uint64_t(dims::n_attn) * dims::idx_ring * dims::idx_dim * 2);   // f16 (the attn_prep kernel keeps the raw index-key ring in f16)
  put(&l.penalty, &l.penalty_bytes, uint64_t(dims::vocab) * 2);
  l.total = off;
  return l;
}

SeqState::SeqState(vk::Context& ctx, const SeqConfig& cfg) : ctx_(ctx), cfg_(cfg), small_(small_layout()) {
  if (cfg.kv_cells == 0 || cfg.kv_cells % dims::block_tokens) fail("SeqConfig::kv_cells (%u) must be a positive multiple of %u", cfg.kv_cells, dims::block_tokens);
  vk::Arena::Options ao;
  ao.bytes = static_cast<size_t>(small_.total);
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = false;
  ao.name = "seq-small";
  ao.stream = true;
  small_arena_ = std::make_unique<vk::Arena>(ctx, ao);
  auto view = [&](vk::Allocation& a, uint64_t off, uint64_t bytes) {
    a.arena = small_arena_.get();
    a.offset = static_cast<size_t>(off);
    a.size = static_cast<size_t>(bytes);
    a.address = small_arena_->address(static_cast<size_t>(off));
  };
  view(gdn_state, small_.gdn_state, small_.gdn_state_bytes);
  view(gdn_conv, small_.gdn_conv, small_.gdn_conv_bytes);
  view(ple_conv, small_.ple_conv, small_.ple_conv_bytes);
  view(idx_raw, small_.idx_raw, small_.idx_raw_bytes);
  view(penalty, small_.penalty, small_.penalty_bytes);

  const uint64_t blocks = cfg.kv_cells / dims::block_tokens;
  kv_check_cells(cfg.kv_cells);
  const uint64_t kv_bytes_k = kv_layer_bytes(cfg.kv.k, cfg.kv_cells), kv_bytes_v = kv_layer_bytes(cfg.kv.v, cfg.kv_cells);   // f16: cells x 2 x 256 x 2; q8: blocks x 2,176; q4 / nvfp4: blocks x 1,152
  const uint64_t other_bytes = uint64_t(dims::n_attn) * blocks * dims::idx_dim * 2 + 256 + 2 * uint64_t(dims::ring_extra) * 5 * dims::n_embd * 4 + 4096;
  vk::ArenaSet::Options so;
  so.prefer_mapped = false;
  so.name = "seq-big";
  so.stream = true;   // the attention cache: read through once per token, in full
  so.chunk = static_cast<size_t>(std::min<uint64_t>(vk::kMaxArenaBytes, (dims::n_attn * (kv_bytes_k + kv_bytes_v) + other_bytes + (1 << 20) - 1) / (1 << 20) * (1 << 20) + (4 << 20)));
  so.expect = static_cast<size_t>((dims::n_attn * (kv_bytes_k + kv_bytes_v) + other_bytes + (1 << 20) - 1) / (1 << 20) * (1 << 20) + (4 << 20));   // every allocation below, so that the last arena is no larger than its rest
  big_ = std::make_unique<vk::ArenaSet>(ctx, so);
  for (uint32_t l = 0; l < dims::n_attn; ++l) {
    kv_k.push_back(big_->alloc(static_cast<size_t>(kv_bytes_k)));
    kv_v.push_back(big_->alloc(static_cast<size_t>(kv_bytes_v)));
  }
  pooled_keys = big_->alloc(static_cast<size_t>(uint64_t(dims::n_attn) * blocks * dims::idx_dim * 2));
  tok_ring = big_->alloc(64 * 4);
  if (cfg.taps) {
    tap_ring = big_->alloc(size_t(dims::ring_extra) * dims::tap_layers * dims::n_embd * 4);
    rfinal_ring = big_->alloc(size_t(dims::ring_extra) * dims::hc_streams * dims::n_embd * 4);
  }
  reset();
}

SeqState::~SeqState() = default;

uint64_t SeqState::device_bytes() const { return small_arena_->capacity() + big_->capacity(); }

void SeqState::reset() {
  if (drop) drop();
  small_arena_->fill_zero(0, small_arena_->capacity());
  pos = 0;
  tokens.clear();
  // Test mode: RUE_CELL_POISON=0xPATTERN fills every K / V cell, every pooled key and the raw index-key ring with the pattern at each reset (the contract above: a cell is written before it is
  // read; the ring is read only for the four rows of the block that a pass completes, and those rows were written by that pass or an earlier one). The pattern is parsed once (a malformed value fails in check_poison_environment, at start).
  static const std::optional<uint32_t> cell_poison = env_pattern32("RUE_CELL_POISON");
  if (cell_poison) {
    auto fill = [&](const vk::Allocation& a) { a.arena->fill_u32(a.offset, a.size & ~size_t(3), *cell_poison); };
    for (auto& a : kv_k) fill(a);
    for (auto& a : kv_v) fill(a);
    fill(pooled_keys);
    fill(idx_raw);
  }
}

void SeqState::snapshot(Snapshot& s) {
  if (commit_before) commit_before();
  if (!s.arena) {
    vk::Arena::Options ao;
    ao.bytes = static_cast<size_t>(small_.total);
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = false;
    ao.name = "snapshot";
    s.arena = std::make_unique<vk::Arena>(ctx_, ao);
  }
  ctx_.copy_buffer(small_arena_->buffer(), 0, s.arena->buffer(), 0, static_cast<size_t>(small_.total));
  s.pos = pos;
  s.tokens = tokens;
  s.valid = true;
}

void SeqState::restore(const Snapshot& s) {
  if (drop) drop();
  if (!s.valid || !s.arena) fail("SeqState::restore: the snapshot was never taken");
  ctx_.copy_buffer(s.arena->buffer(), 0, small_arena_->buffer(), 0, static_cast<size_t>(small_.total));
  pos = s.pos;
  tokens = s.tokens;
}

SeqState::Derived SeqState::derive(uint32_t p) const {
  if (p >= cfg_.kv_cells) fail("position %u is beyond the KV capacity of %u cells (SeqConfig::kv_cells)", p, cfg_.kv_cells);
  Derived d;
  d.kv_slot = p;                                        // cell index: absolute position (capacity is a hard limit, no wrap)
  d.kv_block_index = p / dims::block_tokens;
  d.pooled_block_index = p / dims::block_tokens;        // the block this position belongs to (completed when p mod 4 == 3)
  d.ple_ring_index = p % dims::ple_conv_ring;
  d.gdn_conv_ring_index = p % dims::gdn_conv_ring;
  d.idx_ring_index = p % dims::idx_ring;
  d.kv_cells = cfg_.kv_cells;
  return d;
}

// ---- step buffer -----------------------------------------------------------------------------------------------------------

StepBuffer::StepBuffer(vk::Context& ctx, const StepLayout& layout)
    : layout_(layout),
      in_(ctx, size_t(layout.slots) * layout.slot_bytes, vk::HostBuffer::Use::ToDevice, "step"),
      res_(ctx, size_t(layout.slots) * layout.max_rows * sizeof(ResultRow), vk::HostBuffer::Use::FromDevice, "result") {
  if (size_t(layout.max_rows) * step::kRowStride + step::kHeaderBytes > layout.slot_bytes)
    fail("StepLayout: %u rows of %u bytes do not fit a %u-byte slot", layout.max_rows, step::kRowStride, layout.slot_bytes);
  std::memset(in_.data(), 0, in_.size());
  std::memset(res_.data(), 0, res_.size());
  if (const auto p = env_pattern32("RUE_STEP_POISON")) {
    poison_on_ = true;
    poison_pattern_ = *p;
  }
}

void StepBuffer::write_row_control(uint32_t step_index, uint32_t r, uint32_t token, uint32_t pos, uint32_t ctx_len, uint32_t flags,
                                   const SeqState::Derived& d) const {
  uint32_t* w = reinterpret_cast<uint32_t*>(row(step_index, r));
  w[step::kTokenIn / 4] = token;
  w[step::kPos / 4] = pos;
  w[step::kCtxLen / 4] = ctx_len;
  w[step::kFlags / 4] = flags;
  w[step::kKvBlockIndex / 4] = d.kv_block_index;
  w[step::kKvSlot / 4] = d.kv_slot;
  w[step::kPooledBlockIndex / 4] = d.pooled_block_index;
  w[step::kPleRingIndex / 4] = d.ple_ring_index;
  w[step::kGdnConvRingIndex / 4] = d.gdn_conv_ring_index;
  w[step::kIdxRingIndex / 4] = d.idx_ring_index;
  w[step::kKvCells / 4] = d.kv_cells;
}

void StepBuffer::poison_slot_fill(uint32_t step_index) const {
  uint32_t* w = reinterpret_cast<uint32_t*>(slot(step_index));
  for (size_t i = 0; i < layout_.slot_bytes / 4; ++i) w[i] = poison_pattern_;
}

void StepBuffer::set_rows(uint32_t step_index, uint32_t n_rows) const {
  reinterpret_cast<uint32_t*>(slot(step_index) + layout_.header_offset())[0] = n_rows;
}

}  // namespace rue::engine
