#include "engine/mtp_state.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#include "common/common.hpp"
#include "engine/kv_cache.hpp"
#include "engine/state.hpp"

#ifndef RUE_MTP_DATA_DIR
#define RUE_MTP_DATA_DIR ""
#endif

namespace rue::engine {

namespace {
constexpr uint32_t kPreRow = 656, kLowRow = 1024, kEmbRow = 4096;

std::string default_static_ids_path() {
  std::string p = env_str("RUE_MTP_SHORTLIST");
  if (!p.empty()) return p;
  const std::string src = env_str("RUE_SRC");
  if (!src.empty()) {
    std::string q = src + "/src/engine/data/mtp_static_ids.txt";
    if (std::ifstream(q).good()) return q;
  }
  return std::string(RUE_MTP_DATA_DIR) + "/mtp_static_ids.txt";
}
}  // namespace

void mtp_split_q6k_row(const uint8_t* row, uint8_t* pre, uint8_t* low) {
  for (uint32_t sb = 0; sb < 8; ++sb) {
    const uint8_t* blk = row + sb * 210;
    std::memcpy(low + sb * 128, blk, 128);
    std::memcpy(pre + sb * 64, blk + 128, 64);
    std::memcpy(pre + 512 + sb * 16, blk + 192, 16);
    std::memcpy(pre + 640 + sb * 2, blk + 208, 2);
  }
}

MtpTop mtp_top_over(const float* logits, const std::vector<int32_t>& ids) {
  MtpTop t;
  bool have1 = false, have2 = false;
  for (int32_t id : ids) {
    const float v = logits[id];
    if (v != v) continue;
    auto better = [&](float bv, int32_t bid) { return v > bv || (v == bv && id < bid); };
    if (!have1 || better(t.l1, t.id)) {
      if (have1) { t.l2 = t.l1; t.id2 = t.id; have2 = true; }
      t.l1 = v; t.id = id; have1 = true;
    } else if (!have2 || better(t.l2, t.id2)) {
      t.l2 = v; t.id2 = id; have2 = true;
    }
  }
  return t;
}

MtpModel::~MtpModel() = default;

const MtpTensor& MtpModel::t(const std::string& role) const {
  auto it = tensors_.find(role);
  if (it == tensors_.end()) fail("MtpModel: no blk.40 tensor '%s'", role.c_str());
  return it->second;
}

std::unique_ptr<MtpModel> MtpModel::load(vk::Context& ctx, const gguf::File& model, const MtpModelOptions& opts) {
  const double t0 = now_s();
  std::unique_ptr<MtpModel> m(new MtpModel(ctx, model));
  // ---- the blk.40 tensors, GGUF bytes as they are (Q4_K keeps the GGUF layout on the card, F32 / BF16 too) ----
  const std::string prefix = "blk.40.";
  uint64_t total = 0;
  std::vector<const gguf::Tensor*> ts;
  for (const gguf::Tensor& t : model.tensors())
    if (t.name.rfind(prefix, 0) == 0) {
      ts.push_back(&t);
      total += (t.nbytes + 255) / 256 * 256;
    }
  if (ts.empty()) fail("MtpModel: the model file has no blk.40 tensors (no MTP block)");
  {
    vk::Arena::Options ao;
    ao.bytes = static_cast<size_t>(total + 4096);
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "mtp-weights";
    m->arena_ = std::make_unique<vk::Arena>(ctx, ao);
  }
  for (const gguf::Tensor* t : ts) {
    vk::Allocation a = m->arena_->alloc(static_cast<size_t>(t->nbytes));
    m->arena_->upload(a.offset, t->data, static_cast<size_t>(t->nbytes));
    MtpTensor mt;
    mt.address = a.address;
    mt.bytes = t->nbytes;
    mt.type = t->type;
    mt.cols = static_cast<uint32_t>(t->dims.empty() ? 1 : t->dims[0]);
    mt.rows = static_cast<uint32_t>(t->dims.size() > 1 ? t->dims[1] : 1);
    m->tensors_[t->name.substr(prefix.size())] = mt;
    m->weight_bytes_ += t->nbytes;
  }
  // ---- the shortlist ----
  {
    const std::string path = opts.static_ids.empty() ? default_static_ids_path() : opts.static_ids;
    std::ifstream f(path);
    if (!f) fail("MtpModel: cannot read the static shortlist '%s' (RUE_MTP_SHORTLIST)", path.c_str());
    std::vector<int32_t> ids;
    long long v;
    while (f >> v) ids.push_back(static_cast<int32_t>(v));
    if (opts.static_rows && ids.size() > opts.static_rows) ids.resize(opts.static_rows);
    const gguf::Tensor& out = model.get("output.weight");
    const gguf::Tensor& emb = model.get("token_embd.weight");
    if (out.type != gguf::Type::Q6_K || out.row_bytes() != 1680 || emb.type != gguf::Type::BF16 || emb.dims[0] != 2048)
      fail("MtpModel: output.weight / token_embd.weight are not Q6_K [2048] / BF16 [2048] rows");
    const uint32_t vocab = static_cast<uint32_t>(out.dims[1]);
    for (int32_t id : ids)
      if (id < 0 || uint32_t(id) >= vocab) fail("MtpModel: static id %d is outside the vocabulary", id);
    m->static_ids_ = ids;
    m->static_rows_ = static_cast<uint32_t>(ids.size());
    m->ring_slots_ = opts.ring_slots;
    const uint64_t cap = uint64_t(m->static_rows_) + m->ring_slots_;
    m->shortlist_bytes_ = cap * (kPreRow + kLowRow + kEmbRow + 4) + 16384;
    vk::Arena::Options ao;
    ao.bytes = static_cast<size_t>(m->shortlist_bytes_);
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "mtp-shortlist";
    m->sl_arena_ = std::make_unique<vk::Arena>(ctx, ao);
    vk::Allocation pre = m->sl_arena_->alloc(static_cast<size_t>(cap * kPreRow)), low = m->sl_arena_->alloc(static_cast<size_t>(cap * kLowRow)),
                   et = m->sl_arena_->alloc(static_cast<size_t>(cap * kEmbRow)), im = m->sl_arena_->alloc(static_cast<size_t>(cap * 4));
    m->head_pre_ = pre.address; m->head_low_ = low.address; m->emb_table_ = et.address; m->ids_map_ = im.address;
    m->off_pre_ = pre.offset; m->off_low_ = low.offset; m->off_emb_ = et.offset; m->off_ids_ = im.offset;
    const bool direct = m->sl_arena_->host_visible();
    const uint32_t chunk = 1024, rows = m->static_rows_;
    std::atomic<uint32_t> next{0};
    auto work = [&]() {
      std::vector<uint8_t> bp, bl, be;
      std::vector<uint32_t> bi;
      for (;;) {
        const uint32_t r0 = next.fetch_add(chunk);
        if (r0 >= rows) break;
        const uint32_t n = std::min(chunk, rows - r0);
        uint8_t *dp, *dl, *de;
        uint32_t* di;
        if (direct) {
          dp = m->sl_arena_->host(pre.offset) + size_t(r0) * kPreRow;
          dl = m->sl_arena_->host(low.offset) + size_t(r0) * kLowRow;
          de = m->sl_arena_->host(et.offset) + size_t(r0) * kEmbRow;
          di = reinterpret_cast<uint32_t*>(m->sl_arena_->host(im.offset)) + r0;
        } else {
          bp.assign(size_t(n) * kPreRow, 0); bl.assign(size_t(n) * kLowRow, 0); be.assign(size_t(n) * kEmbRow, 0); bi.assign(n, 0);
          dp = bp.data(); dl = bl.data(); de = be.data(); di = bi.data();
        }
        for (uint32_t r = 0; r < n; ++r) {
          const uint32_t id = static_cast<uint32_t>(ids[r0 + r]);
          mtp_split_q6k_row(out.data + size_t(id) * 1680, dp + size_t(r) * kPreRow, dl + size_t(r) * kLowRow);
          std::memcpy(de + size_t(r) * kEmbRow, emb.data + size_t(id) * kEmbRow, kEmbRow);
          di[r] = id;
        }
        if (!direct) {
          m->sl_arena_->upload(pre.offset + size_t(r0) * kPreRow, bp.data(), bp.size());
          m->sl_arena_->upload(low.offset + size_t(r0) * kLowRow, bl.data(), bl.size());
          m->sl_arena_->upload(et.offset + size_t(r0) * kEmbRow, be.data(), be.size());
          m->sl_arena_->upload(im.offset + size_t(r0) * 4, bi.data(), size_t(n) * 4);
        }
      }
    };
    std::vector<std::thread> th;
    for (unsigned i = 1; i < std::max(1u, opts.threads); ++i) th.emplace_back(work);
    work();
    for (auto& t : th) t.join();
    for (uint32_t r = 0; r < rows; ++r) m->member_[static_cast<uint32_t>(ids[r])] = r;
    m->ring_token_.assign(m->ring_slots_, -1);
    if (opts.verbose)
      std::fprintf(stderr, "mtp: blk.40 %.1f MiB (%zu tensors), shortlist %u static + %u ring rows = %.1f MiB, %.2f s\n", m->weight_bytes_ / 1048576.0, m->tensors_.size(),
                   m->static_rows_, m->ring_slots_, m->shortlist_bytes_ / 1048576.0, now_s() - t0);
  }
  return m;
}

void MtpModel::write_row(uint32_t slot, uint32_t token) {
  const gguf::Tensor& out = model_.get("output.weight");
  const gguf::Tensor& emb = model_.get("token_embd.weight");
  std::vector<uint8_t> pre(kPreRow), low(kLowRow);
  mtp_split_q6k_row(out.data + size_t(token) * 1680, pre.data(), low.data());
  sl_arena_->upload(off_pre_ + size_t(slot) * kPreRow, pre.data(), kPreRow);
  sl_arena_->upload(off_low_ + size_t(slot) * kLowRow, low.data(), kLowRow);
  sl_arena_->upload(off_emb_ + size_t(slot) * kEmbRow, emb.data + size_t(token) * kEmbRow, kEmbRow);
  sl_arena_->upload(off_ids_ + size_t(slot) * 4, &token, 4);
}

bool MtpModel::observe(uint32_t token) {
  if (ring_slots_ == 0 || member_.count(token)) return false;
  const uint32_t slot = ring_next_;
  const uint32_t row = static_rows_ + slot;
  if (ring_token_[slot] >= 0) member_.erase(static_cast<uint32_t>(ring_token_[slot]));
  write_row(row, token);
  ring_token_[slot] = token;
  member_[token] = row;
  ring_next_ = (ring_next_ + 1) % ring_slots_;
  if (ring_used_ < ring_slots_) ++ring_used_;
  return true;
}

void MtpModel::reset_ring() {
  for (int64_t t : ring_token_)
    if (t >= 0) member_.erase(static_cast<uint32_t>(t));
  std::fill(ring_token_.begin(), ring_token_.end(), -1);
  ring_used_ = ring_next_ = 0;
}

int64_t MtpModel::slot_of(uint32_t token) const {
  auto it = member_.find(token);
  return it == member_.end() ? -1 : int64_t(it->second);
}

// ======================================================================================================================================
MtpState::MtpState(vk::Context& ctx, const MtpStateConfig& cfg) : cells_(cfg.kv_cells), kv_(cfg.kv) {
  if (cells_ == 0 || cells_ % dims::block_tokens) fail("MtpStateConfig::kv_cells (%u) must be a positive multiple of %u", cells_, dims::block_tokens);
  kv_check_cells(cells_);
  const uint64_t kvk = kv_layer_bytes(kv_.k, cells_), kvv = kv_layer_bytes(kv_.v, cells_);
  const uint64_t ring = uint64_t(dims::idx_ring) * dims::idx_dim * 2;
  const uint64_t pool = uint64_t(cells_ / dims::block_tokens) * dims::idx_dim * 2;
  vk::Arena::Options ao;
  ao.bytes = static_cast<size_t>(kvk + kvv + ring + pool + 4096);
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = false;
  ao.name = "mtp-state";
  arena_ = std::make_unique<vk::Arena>(ctx, ao);
  kv_k = arena_->alloc(static_cast<size_t>(kvk));
  kv_v = arena_->alloc(static_cast<size_t>(kvv));
  idx_raw = arena_->alloc(static_cast<size_t>(ring));
  pooled = arena_->alloc(static_cast<size_t>(pool));
  arena_->fill_zero(0, arena_->capacity());
}

MtpState::~MtpState() = default;

uint64_t MtpState::device_bytes() const { return arena_->capacity(); }

}  // namespace rue::engine
