// Radeon Ultra Engine, engine: the MTP drafter's device data. New files; nothing in state.* / loader.* is touched.
//
//   MtpModel   the weights of blk.40 (the model's own draft block, Q4_K / F32 / BF16, GGUF layout, ~0.46 GiB) in one arena, and the SHORTLIST of the
//              draft head: a compact copy of the output matrix (Q6_K, split "pre" 656 B + "low" 1,024 B per row as the trunk's head arrays), a compact
//              BF16 copy of the token embedding rows (4,096 B) and the slot -> token id map, for 40,960 static rows (src/engine/data/mtp_static_ids.txt,
//              ranked by frequency) followed by a RECENT RING of up to 8,192 slots (see observe()).
//   MtpState   the block's own sequence state: K / V cache (f16, [cell][2][256]), the raw index-key ring ([37][128] f16, slot = pos mod 37) and the pooled
//              keys ([cells / 4][128] f16): exactly the layouts attn_prep / attn_part / idx_score read for a trunk attention layer, ONE layer.
//
// Nothing is allocated per round. Everything lives in two arenas created here (weights + shortlist, state).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/kv_cache.hpp"
#include "gguf/gguf.hpp"
#include "vk/memory.hpp"

namespace rue::engine {

struct MtpTensor {
  uint64_t address = 0;       // device address of the first byte (256-byte aligned)
  uint64_t bytes = 0;
  gguf::Type type = gguf::Type::F32;
  uint32_t rows = 0, cols = 0;   // dims[1] (or 1) and dims[0]
};

struct MtpModelOptions {
  std::string static_ids;        // text file of token ids (whitespace separated, ranked); default: $RUE_MTP_SHORTLIST, else the file bundled in src/engine/data
  uint32_t static_rows = 0;      // 0 = every id of the file, else the first n (tests)
  uint32_t ring_slots = 8192;    // recent-ring capacity (rows reserved after the static rows)
  unsigned threads = 8;          // host threads of the shortlist build
  bool verbose = true;
};

class MtpModel {
 public:
  static std::unique_ptr<MtpModel> load(vk::Context& ctx, const gguf::File& model, const MtpModelOptions& opts = {});
  ~MtpModel();

  // blk.40 tensors by role ("attn_q.weight", "ffn_gate_exps.weight", "nextn.eh_proj.weight", "indexer.q_proj.weight" ...).
  const MtpTensor& t(const std::string& role) const;
  bool has(const std::string& role) const { return tensors_.count(role) > 0; }
  uint64_t weight_bytes() const { return weight_bytes_; }

  // ---- the shortlist head --------------------------------------------------------------------------------------------------------
  // Row r of the compact arrays (r < capacity_rows()): head_pre + r * 656 / head_low + r * 1024 (Q6_K, the split layout of head_exact), emb_table + r * 4096
  // (BF16 embedding of the same token), ids_map + r * 4 (u32 token id). Rows 0 .. static_rows() - 1 are the static list in file order; the ring follows.
  uint64_t head_pre() const { return head_pre_; }
  uint64_t head_low() const { return head_low_; }
  uint64_t emb_table() const { return emb_table_; }
  uint64_t ids_map() const { return ids_map_; }
  uint32_t static_rows() const { return static_rows_; }
  uint32_t ring_slots() const { return ring_slots_; }
  uint32_t capacity_rows() const { return static_rows_ + ring_slots_; }
  uint64_t shortlist_bytes() const { return shortlist_bytes_; }
  const std::vector<int32_t>& static_ids() const { return static_ids_; }

  // The recent ring (host side). A token seen in the request that is not in the static list gets a ring row (FIFO: the oldest slot is overwritten when the ring
  // is full): the host copies the token's Q6_K row (1,680 B, split into pre / low), its BF16 embedding row (4,096 B) and its id (4 B) into the slot, straight
  // through the BAR mapping of the arena (no GPU work, 5.8 KB per new token; an upload through a staging copy when the arena is not host visible). rows()
  // is the number of rows the head must read now (static + ring slots in use): the push constant `rows` of head_exact, so the plan is RE-RECORDED
  // when it changes (MtpChain::bind). The writes must not overlap a running draft that reads the slot being replaced (a torn row only changes a proposal,
  // never the model's output); the round loop writes between rounds.
  bool contains(uint32_t token) const { return member_.count(token) > 0; }
  bool observe(uint32_t token);       // true when a ring row was written
  void reset_ring();                  // new request
  uint32_t rows() const { return static_rows_ + ring_used_; }
  uint32_t ring_used() const { return ring_used_; }
  // CPU model of the choice (the same members as the device rows): slot of a token or -1.
  int64_t slot_of(uint32_t token) const;

  vk::Context& ctx() const { return ctx_; }

 private:
  MtpModel(vk::Context& ctx, const gguf::File& model) : ctx_(ctx), model_(model) {}
  void write_row(uint32_t slot, uint32_t token);
  vk::Context& ctx_;
  const gguf::File& model_;
  std::unique_ptr<vk::Arena> arena_, sl_arena_;
  std::map<std::string, MtpTensor> tensors_;
  uint64_t weight_bytes_ = 0, shortlist_bytes_ = 0;
  uint64_t head_pre_ = 0, head_low_ = 0, emb_table_ = 0, ids_map_ = 0;
  uint64_t off_pre_ = 0, off_low_ = 0, off_emb_ = 0, off_ids_ = 0;   // arena offsets (the ring writes)
  uint32_t static_rows_ = 0, ring_slots_ = 0, ring_used_ = 0, ring_next_ = 0;
  std::vector<int32_t> static_ids_;
  std::unordered_map<uint32_t, uint32_t> member_;   // token -> slot (static and ring)
  std::vector<int64_t> ring_token_;                 // slot -> token (-1 empty)
};

struct MtpStateConfig {
  uint32_t kv_cells = 65536;     // capacity in positions (multiple of 4)
  KvFmt kv;                      // the draft block's cache format, like the trunk's (kv_cache.hpp)
};

class MtpState {
 public:
  MtpState(vk::Context& ctx, const MtpStateConfig& cfg = {});
  ~MtpState();
  uint32_t cells() const { return cells_; }
  const KvFmt& kv_format() const { return kv_; }
  vk::Allocation kv_k, kv_v, idx_raw, pooled;
  uint64_t device_bytes() const;
  // New sequence: nothing needs clearing (a cell is written before it is read, the ring is indexed by absolute position); the position bookkeeping is the caller's.
 private:
  uint32_t cells_;
  KvFmt kv_;
  std::unique_ptr<vk::Arena> arena_;
};

// ---- a few host helpers shared with the tests ---------------------------------------------------------------------------------------------------------
// Q6_K row (1,680 bytes, GGUF) -> the split arrays of the trunk's head (pre 656 B, low 1,024 B); a copy of the loop of build_head_store (decode_plan.cpp).
void mtp_split_q6k_row(const uint8_t* row, uint8_t* pre, uint8_t* low);
// Top-2 over the members of a full logit row restricted to slots: the CPU model of mtp_pick (ties: lower token id).
struct MtpTop {
  int32_t id = -1, id2 = -1;
  float l1 = 0, l2 = 0;
  float margin() const { return l1 - l2; }
};
MtpTop mtp_top_over(const float* logits, const std::vector<int32_t>& member_ids);

}  // namespace rue::engine
