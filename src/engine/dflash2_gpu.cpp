#include "engine/dflash2_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <set>
#include <thread>

#include "common/common.hpp"

namespace rue::engine {

using gguf::Type;

void dfl_repack_q6k_row(const uint8_t* src, uint8_t* dst) {
  std::memset(dst, 0, 1680);
  uint8_t* ql = dst;
  uint8_t* qh = dst + 1024;
  for (int sb = 0; sb < 8; ++sb) {
    const uint8_t* blk = src + sb * 210;                  // ql[128] qh[64] sc[16] d[2]
    std::memcpy(dst + 1536 + sb * 16, blk + 192, 16);
    std::memcpy(dst + 1664 + sb * 2, blk + 208, 2);
    for (int jb = 0; jb < 8; ++jb) {
      const int b = sb * 8 + jb, h = jb >> 2, jj = jb & 3;
      for (int t = 0; t < 32; ++t) {
        const uint8_t lo = (blk[64 * h + 32 * (jj & 1) + t] >> (4 * (jj >> 1))) & 0xF;
        const uint8_t hi = (blk[128 + 32 * h + t] >> (2 * jj)) & 3;
        ql[b * 16 + (t & 15)] |= static_cast<uint8_t>(lo << (4 * (t >> 4)));
        qh[b * 8 + (t & 7)] |= static_cast<uint8_t>(hi << (2 * (t >> 3)));
      }
    }
  }
}

namespace {

size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

const gguf::Tensor& need(const gguf::File& f, std::string_view name, Type type, uint64_t n_elements) {
  const gguf::Tensor& t = f.get(name);
  if (t.type != type) fail("drafter: %s is %s, expected %s (every matrix of the file must have the type of fc.weight)", std::string(name).c_str(), gguf::type_name(t.type), gguf::type_name(type));
  if (t.n_elements() != n_elements) fail("drafter: %s has %llu elements, expected %llu", std::string(name).c_str(), static_cast<unsigned long long>(t.n_elements()), static_cast<unsigned long long>(n_elements));
  return t;
}

}  // namespace

DrafterGpu::DrafterGpu(vk::Context& ctx, const gguf::File& drafter, const gguf::File& target, const DrafterOptions& opts) : ctx_(ctx), target_(target) {
  const double t0 = now_s();
  using namespace dfl;
  if (drafter.get_string("general.architecture") != "dflash") fail("drafter: not a dflash model");
  if (drafter.get_int("dflash.block_count") != kLayers || drafter.get_int("dflash.embedding_length") != kD || drafter.get_int("dflash.feed_forward_length") != kFf ||
      drafter.get_int("dflash.attention.head_count") != kHeads || drafter.get_int("dflash.attention.head_count_kv") != kKvHeads ||
      drafter.get_int("dflash.attention.key_length") != kHeadDim || drafter.get_int("dflash.block_size") != kBlock || drafter.get_int("dflash.conv_kernel_size") != 2 ||
      drafter.get_int("dflash.conv_group_size") != 16 || drafter.get_int("dflash.selector_rank") != kRank || drafter.get_int("dflash.selector_top_k") != kTopK ||
      drafter.get_int("dflash.attention.sliding_window") != kRing || drafter.get_int("tokenizer.ggml.mask_token_id") != kMaskToken ||
      drafter.get_int("dflash.rope.dimension_count") != kHeadDim)
    fail("drafter: hyper-parameters differ from the compiled-in shapes");
  selector_in_vram = opts.selector_in_vram;
  memory.selector_in_vram_ = selector_in_vram;

  const gguf::Tensor& head_t = target.get("output.weight");
  if (head_t.type != Type::Q6_K || head_t.dims.size() != 2 || head_t.dims[0] != kD || head_t.row_bytes() != 1680) fail("drafter: output.weight of the target is not Q6_K 2048 wide");
  n_vocab = static_cast<uint32_t>(head_t.dims[1]);
  const gguf::Tensor& emb_t = target.get("token_embd.weight");
  if (emb_t.type != Type::BF16 || emb_t.dims[0] != kD || emb_t.dims[1] != n_vocab) fail("drafter: token_embd.weight of the target is not BF16 [2048][vocab]");

  double tp = now_s();
  auto phase = [&](const char* what) { const double t = now_s(); phases_ += strf(" %s %.2f s,", what, t - tp); tp = t; };
  drafter.map().will_need(0, drafter.map().size());   // sequential read-ahead of the 550 MB file
  // ---- weights arena: every tensor 256-byte aligned ----
  struct Item { const gguf::Tensor* t; uint64_t* addr; size_t off; };
  std::vector<Item> items;
  size_t total = 0;
  auto add = [&](const gguf::Tensor& t, uint64_t* addr) {
    items.push_back({&t, addr, total});
    total += align256(t.nbytes);
  };
  const int64_t D = kD;
  {   // the type of the matrices is the type of fc.weight
    const gguf::Tensor& f0 = drafter.get("fc.weight");
    if (f0.type == Type::Q8_0) mat_type = kMatQ8_0;
    else if (f0.type == Type::Q4_K) mat_type = kMatQ4_K;
    else if (f0.type == Type::Q5_K) mat_type = kMatQ5_K;
    else fail("drafter: fc.weight is %s; the matrices must be Q8_0, Q4_K or Q5_K", gguf::type_name(f0.type));
  }
  const Type MT = mat_type == kMatQ8_0 ? Type::Q8_0 : mat_type == kMatQ4_K ? Type::Q4_K : Type::Q5_K;
  add(need(drafter, "fc.weight", MT, uint64_t(10240) * D), &fc);
  add(need(drafter, "enc.output_norm.weight", Type::F32, D), &enc_norm);
  add(need(drafter, "output_norm.weight", Type::F32, D), &out_norm);
  add(need(drafter, "selector_hidden.weight", Type::BF16, uint64_t(kRank) * D), &sel_hidden);
  layers.resize(kLayers);
  for (uint32_t l = 0; l < kLayers; ++l) {
    auto nm = [&](const char* s) { return strf("blk.%u.%s", l, s); };
    Layer& L = layers[l];
    add(need(drafter, nm("attn_norm.weight"), Type::F32, D), &L.attn_norm);
    add(need(drafter, nm("ffn_norm.weight"), Type::F32, D), &L.ffn_norm);
    add(need(drafter, nm("attn_q_norm.weight"), Type::F32, kHeadDim), &L.q_norm);
    add(need(drafter, nm("attn_k_norm.weight"), Type::F32, kHeadDim), &L.k_norm);
    add(need(drafter, nm("attn_conv_base"), Type::F32, uint64_t(D) * 4), &L.attn_conv_base);
    add(need(drafter, nm("ffn_conv_base"), Type::F32, uint64_t(D) * 4), &L.ffn_conv_base);
    add(need(drafter, nm("attn_q.weight"), MT, uint64_t(D) * 2048), &L.wq);
    add(need(drafter, nm("attn_k.weight"), MT, uint64_t(D) * 256), &L.wk);
    add(need(drafter, nm("attn_v.weight"), MT, uint64_t(D) * 256), &L.wv);
    add(need(drafter, nm("attn_output.weight"), MT, uint64_t(D) * 2048), &L.wo);
    add(need(drafter, nm("ffn_gate.weight"), MT, uint64_t(D) * kFf), &L.gate);
    add(need(drafter, nm("ffn_up.weight"), MT, uint64_t(D) * kFf), &L.up);
    add(need(drafter, nm("ffn_down.weight"), MT, uint64_t(D) * kFf), &L.down);
    add(need(drafter, nm("attn_conv_proj.weight"), MT, uint64_t(D) * 512), &L.attn_conv_proj);
    add(need(drafter, nm("ffn_conv_proj.weight"), MT, uint64_t(D) * 512), &L.ffn_conv_proj);
  }
  const size_t knorm_off = total;
  total += align256(kLayers * kHeadDim * 4);
  {
    vk::Arena::Options ao;
    ao.bytes = total;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "dfl.weights";
    w_ = std::make_unique<vk::Arena>(ctx, ao);
    for (const Item& it : items) {
      w_->upload(it.off, it.t->data, it.t->nbytes);
      *it.addr = w_->address(it.off);
    }
    std::vector<float> kn(kLayers * kHeadDim);
    for (uint32_t l = 0; l < kLayers; ++l) std::memcpy(kn.data() + l * kHeadDim, drafter.get(strf("blk.%u.attn_k_norm.weight", l)).data, kHeadDim * 4);
    w_->upload(knorm_off, kn.data(), kn.size() * 4);
    k_norm_all = w_->address(knorm_off);
    memory.weights = total;
    phase("weights");
  }

  // ---- K / V ring (zeroed: a ring cell of a position that was never written is read as 0, masked anyway) ----
  {
    const size_t layer_bytes = size_t(kRing) * kKvHeads * kHeadDim * 2;
    vk::Arena::Options ao;
    ao.bytes = 2 * kLayers * layer_bytes;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "dfl.ring";
    ring_ = std::make_unique<vk::Arena>(ctx, ao);
    kring = ring_->address(0);
    vring = ring_->address(kLayers * layer_bytes);
    memory.ring = ao.bytes;
    zero_ring();
    phase("ring");
  }

  // ---- selector tables (BF16 [vocab][256]) ----
  {
    const gguf::Tensor& tp0 = drafter.get("selector_predecessor.weight");
    if (tp0.type == Type::BF16) sel_type = kSelBf16;
    else if (tp0.type == Type::Q8_0) sel_type = kSelQ8_0;
    else fail("drafter: selector_predecessor.weight is %s; the selector tables must be BF16 or Q8_0", gguf::type_name(tp0.type));
    const Type ST = sel_type == kSelBf16 ? Type::BF16 : Type::Q8_0;
    const gguf::Tensor& tp = need(drafter, "selector_predecessor.weight", ST, uint64_t(kRank) * n_vocab);
    const gguf::Tensor& ts = need(drafter, "selector_successor.weight", ST, uint64_t(kRank) * n_vocab);
    if (tp.nbytes != uint64_t(n_vocab) * sel_row_bytes(sel_type) || ts.nbytes != tp.nbytes) fail("drafter: selector table size %llu does not match %u rows", static_cast<unsigned long long>(tp.nbytes), n_vocab);
    vk::Arena::Options ao;
    ao.bytes = align256(tp.nbytes) + align256(ts.nbytes);
    ao.kind = selector_in_vram ? vk::Arena::Kind::Device : vk::Arena::Kind::DeviceToHost;
    ao.prefer_mapped = true;
    ao.name = "dfl.selector";
    sel_ = std::make_unique<vk::Arena>(ctx, ao);
    sel_->upload(0, tp.data, tp.nbytes);
    sel_->upload(align256(tp.nbytes), ts.data, ts.nbytes);
    sel_pred = sel_->address(0);
    sel_succ = sel_->address(align256(tp.nbytes));
    memory.selector = ao.bytes;
    phase("selector");
  }

  // ---- head shortlist (lane layout) ----
  {
    std::set<uint32_t> chosen;
    if (!opts.shortlist_ids.empty()) {
      chosen.insert(opts.shortlist_ids.begin(), opts.shortlist_ids.end());
    } else if (opts.shortlist == 0 || opts.shortlist >= n_vocab) {
      for (uint32_t i = 0; i < n_vocab; ++i) chosen.insert(i);
    } else {
      for (uint32_t id : opts.shortlist_corpus)
        if (id < n_vocab && chosen.size() < opts.shortlist) chosen.insert(id);
      for (uint32_t id = n_vocab - 320; id < n_vocab && chosen.size() < opts.shortlist; ++id) chosen.insert(id);   // the special tokens (end of text, ...)
      for (uint32_t id = 0; id < n_vocab && chosen.size() < opts.shortlist; ++id) chosen.insert(id);
    }
    target.map().populate(static_cast<size_t>(head_t.offset), static_cast<size_t>(head_t.nbytes));   // 417 MB read in order: row-by-row page faults on a cold file cost 25 s
    ids_.assign(chosen.begin(), chosen.end());
    head_static = static_cast<uint32_t>(ids_.size());
    const bool full = head_static == n_vocab;
    recent_cap_ = full ? 0 : opts.recent_rows;
    head_n = head_static + recent_cap_;
    vk::Arena::Options ao;
    ao.bytes = align256(size_t(head_n) * 1680) + align256(size_t(head_n) * 4) + 4096;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "dfl.head";
    head_ = std::make_unique<vk::Arena>(ctx, ao);
    vk::Allocation rows = head_->alloc(size_t(head_n) * 1680);
    vk::Allocation idm = head_->alloc(size_t(head_n) * 4);
    head_off_ = rows.offset;
    idm_off_ = idm.offset;
    const bool direct = head_->host_visible();
    std::atomic<uint32_t> next{0};
    const uint32_t chunk = 1024;
    auto work = [&]() {
      std::vector<uint8_t> buf(size_t(chunk) * 1680);
      for (;;) {
        const uint32_t r0 = next.fetch_add(chunk);
        if (r0 >= head_static) break;
        const uint32_t n = std::min(chunk, head_static - r0);
        // always repack into host memory first: the repacker ORs bits into its destination, and a read-modify-write on the mapped BAR memory is 300 x slower (25 s for the shortlist)
        for (uint32_t r = 0; r < n; ++r) dfl_repack_q6k_row(head_t.data + size_t(ids_[r0 + r]) * 1680, buf.data() + size_t(r) * 1680);
        if (direct) std::memcpy(head_->host(rows.offset) + size_t(r0) * 1680, buf.data(), size_t(n) * 1680);
        else head_->upload(rows.offset + size_t(r0) * 1680, buf.data(), size_t(n) * 1680);
      }
    };
    std::vector<std::thread> ts;
    for (unsigned i = 1; i < std::max(1u, opts.threads); ++i) ts.emplace_back(work);
    work();
    for (auto& th : ts) th.join();
    head_rows = rows.address;
    if (!full) {
      std::vector<uint32_t> idmap(head_n, 0);
      std::copy(ids_.begin(), ids_.end(), idmap.begin());
      head_->upload(idm.offset, idmap.data(), size_t(head_n) * 4);
      head_idmap = idm.address;
      in_static_.assign(n_vocab, 0);
      for (uint32_t id : ids_) in_static_[id] = 1;
      recent_slot_.assign(n_vocab, -1);
      recent_ids_.assign(recent_cap_, 0);
    } else {
      ids_.clear();   // identity
    }
    memory.head = ao.bytes;
    phase("head");
  }

  // ---- control and output blocks ----
  ctl_ = std::make_unique<vk::HostBuffer>(ctx, sizeof(Ctl), vk::HostBuffer::Use::ToDevice, "dfl.ctl");
  out_ = std::make_unique<vk::HostBuffer>(ctx, sizeof(Out), vk::HostBuffer::Use::FromDevice, "dfl.out");
  std::memset(ctl_->data(), 0, sizeof(Ctl));
  std::memset(out_->data(), 0, sizeof(Out));
  ctl()->tap_ring_rows = opts.tap_rows;
  ctl()->head_limit = head_static;
  {
    const uint16_t* e = reinterpret_cast<const uint16_t*>(emb_t.data + size_t(kMaskToken) * 4096);
    for (uint32_t i = 0; i < kD; ++i) {
      const uint32_t b = uint32_t(e[i]) << 16;
      std::memcpy(&ctl()->mask_emb[i], &b, 4);
    }
  }
  memory.small = sizeof(Ctl) + sizeof(Out);
  load_s_ = now_s() - t0;
}

DrafterGpu::~DrafterGpu() = default;

bool DrafterGpu::note_token(uint32_t id) {
  if (recent_cap_ == 0 || id >= n_vocab || in_static_[id] || recent_slot_[id] >= 0) return false;
  const uint32_t slot = recent_next_;
  if (recent_filled_ == recent_cap_) recent_slot_[recent_ids_[slot]] = -1;   // the oldest token leaves the ring
  uint8_t row[1680];
  dfl_repack_q6k_row(target_.get("output.weight").data + size_t(id) * 1680, row);
  head_->upload(head_off_ + size_t(head_static + slot) * 1680, row, 1680);
  head_->upload(idm_off_ + size_t(head_static + slot) * 4, &id, 4);
  recent_ids_[slot] = id;
  recent_slot_[id] = static_cast<int32_t>(slot);
  recent_next_ = (recent_next_ + 1) % recent_cap_;
  if (recent_filled_ < recent_cap_) ++recent_filled_;
  ctl()->head_limit = head_static + recent_filled_;
  return true;
}

void DrafterGpu::clear_recent() {
  if (recent_cap_ == 0) return;
  for (uint32_t i = 0; i < recent_filled_; ++i) recent_slot_[recent_ids_[i]] = -1;
  recent_filled_ = 0;
  recent_next_ = 0;
  ctl()->head_limit = head_static;
}

void DrafterGpu::zero_ring() { ring_->fill_zero(0, ring_->capacity()); }

void DrafterGpu::set_anchor(int32_t token, uint32_t pos) {
  if (token < 0 || static_cast<uint32_t>(token) >= n_vocab) fail("drafter: anchor token %d outside the vocabulary", token);
  const gguf::Tensor& emb_t = target_.get("token_embd.weight");
  const uint16_t* e = reinterpret_cast<const uint16_t*>(emb_t.data + size_t(token) * 4096);
  dfl::Ctl* c = ctl();
  for (uint32_t i = 0; i < dfl::kD; ++i) {
    const uint32_t b = uint32_t(e[i]) << 16;
    std::memcpy(&c->anchor_emb[i], &b, 4);
  }
  c->anchor_token = token;
  c->pos = pos;
}

std::string DrafterGpu::describe() const {
  static const char* kMat[] = {"Q8_0", "Q4_K", "Q5_K"};
  return strf("drafter on the card: %s matrices, selector tables %s, weights %.1f MiB, ring %.1f MiB, head shortlist %u rows + recent ring %u = %.1f MiB, small %.1f KiB = %.1f MiB device; selector tables %.1f MiB in %s; loaded in %.2f s (%s)",
              kMat[mat_type], sel_type == dfl::kSelBf16 ? "BF16" : "Q8_0", memory.weights / 1048576.0, memory.ring / 1048576.0, head_static, recent_cap_, memory.head / 1048576.0, memory.small / 1024.0, memory.device_total() / 1048576.0,
              memory.selector / 1048576.0, selector_in_vram ? "device memory" : "host memory", load_s_, phases_.c_str());
}

}  // namespace rue::engine
