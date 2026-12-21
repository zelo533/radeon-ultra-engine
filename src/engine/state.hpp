// Radeon Ultra Engine, engine: per-sequence state, the step buffer and the result buffer.
//
// State follows docs/DESIGN.md 8.1 with the corrections of docs/DESIGN-windows.md 0.1 and section 2:
//   * every history ring is indexed by ABSOLUTE position (slot = pos mod ring_len) and has history + 33 entries, so a
//     window of up to 32 rows that is partly rejected never overwrites an entry a later row still needs;
//   * the small states (GDN matrices, GDN conv ring, n-gram conv ring, raw index-key ring, penalty counts) live in ONE
//     contiguous device range, so snapshot / restore is a single copy (about 100 MiB);
//   * the KV cache is f16 (K and V per layer, [cells/4][4][2 heads][256] f16) or, with SeqConfig::kv, a compressed layout of kv_cache.hpp (blocks of 4 cells: int8 values + f16
//     scales per 32 dims, 2,176 bytes per block); `kv_cells` cells (default 65,536; up to 131,072).
// Step buffer (host-visible, BAR memory): a ring of slots; a slot holds up to 32 rows (DESIGN-windows 0.1 item 6). Row r
// of a slot starts at r * kRowStride and has the layout of DESIGN 8.2 (offsets below), so row 0 of slot s is exactly the
// 8.2 layout at s * slot_bytes. `p[7]` of every kernel points at the slot of the current step.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "engine/kv_cache.hpp"
#include "gguf/gguf.hpp"
#include "vk/memory.hpp"

namespace rue::engine {

// ---- model constants (docs/MODEL.md section 1); verify_dims() checks them against the file ---------------------------
namespace dims {
constexpr uint32_t n_embd = 2048, n_layers = 40, n_gdn = 30, n_attn = 10, hc_streams = 4;
constexpr uint32_t gdn_heads = 32, gdn_head_dim = 128, gdn_channels = 8192, gdn_conv_hist = 3;
constexpr uint32_t ple_channels = 8192, ple_conv_hist = 9;       // 4 streams x 2048
constexpr uint32_t kv_heads = 2, head_dim = 256, idx_dim = 128, idx_hist = 4, block_tokens = 4;
constexpr uint32_t vocab = 248320;
constexpr uint32_t window_max = 32;                               // rows of one verification window
constexpr uint32_t ring_extra = window_max + 1;                   // ring length = history + 33
constexpr uint32_t gdn_conv_ring = gdn_conv_hist + ring_extra;    // 36
constexpr uint32_t ple_conv_ring = ple_conv_hist + ring_extra;    // 42
constexpr uint32_t idx_ring = idx_hist + ring_extra;              // 37
constexpr uint32_t tap_layers = 5;                                // DFlash2 taps (blocks 20/24/28/32/36)
}  // namespace dims

// Throws rue::Error naming the first constant that the file disagrees with.
void verify_dims(const gguf::File& model);

struct SeqConfig {
  uint32_t kv_cells = 65536;     // KV capacity in cells (tokens); multiple of 4
  KvFmt kv;                      // format of the K and V arrays of the attention cache and whether it is rotated (kv_cache.hpp); the default is f16
  bool taps = true;              // allocate the tap rings (DFlash2 taps, R_final)
  vk::Context::MemClass state_mem = vk::Context::MemClass::DeviceLocal;   // plain VRAM: kernels read and write it
};

// Byte offsets inside the small-state range (all 256-byte aligned).
struct SmallLayout {
  uint64_t gdn_state = 0, gdn_state_bytes = 0;     // [30][32][128 j][128 i] f32
  uint64_t gdn_conv = 0, gdn_conv_bytes = 0;       // [30][36][8192] f32, slot = pos mod 36
  uint64_t ple_conv = 0, ple_conv_bytes = 0;       // [42][8192] f32, slot = pos mod 42
  uint64_t idx_raw = 0, idx_raw_bytes = 0;         // [10][37][128] f16, slot = pos mod 37 (the attn_prep kernel stores f16)
  uint64_t penalty = 0, penalty_bytes = 0;         // u16[248320] counts
  uint64_t total = 0;
};
SmallLayout small_layout();

struct Snapshot;

class SeqState {
 public:
  SeqState(vk::Context& ctx, const SeqConfig& cfg = {});
  ~SeqState();
  SeqState(const SeqState&) = delete;
  SeqState& operator=(const SeqState&) = delete;

  const SeqConfig& config() const { return cfg_; }
  const SmallLayout& small() const { return small_; }
  vk::Allocation gdn_state, gdn_conv, ple_conv, idx_raw, penalty;           // views into the small range
  vk::Allocation pooled_keys;                                               // [10][cells/4][128] f16
  vk::Allocation tok_ring;                                                  // u32[64] token history ring (slot = pos mod 64)
  vk::Allocation tap_ring, rfinal_ring;                                     // [33][5][2048] f32, [33][4][2048] f32
  std::vector<vk::Allocation> kv_k, kv_v;                                   // per attention layer: [cells/4][4][2][256] f16, or a compressed layout (cfg.kv; kv_cache.hpp)
  uint64_t device_bytes() const;                                            // everything this sequence holds on the device

  // Host-side sequence bookkeeping (what the step needs to derive its control words).
  uint32_t pos = 0;                          // number of tokens already processed (= position of the next token)
  std::vector<uint32_t> tokens;              // token history (the n-gram hash needs the last two)

  // Zeroes the small states (one fill), clears history and position. KV and pooled keys need no clearing: a cell is
  // written before it is read.
  void reset();
  // Lazy recurrent-state commit of the verification windows (window_verify.hpp): a holder of pending state sets `commit_before` (run at the start of snapshot(): the
  // copy must hold the committed state) and `drop` (run by reset() and restore(): the state is replaced, whatever was pending is void).
  std::function<void()> commit_before, drop;
  // Copies the small states and the host bookkeeping; restore() puts them back. Both are device copies (one range).
  void snapshot(Snapshot& s);
  void restore(const Snapshot& s);

  // Derived control words for position `p` (the values the host writes into the step buffer).
  struct Derived {
    uint32_t kv_block_index, kv_slot, pooled_block_index, ple_ring_index, gdn_conv_ring_index, idx_ring_index, kv_cells;
  };
  Derived derive(uint32_t p) const;

 private:
  vk::Context& ctx_;
  SeqConfig cfg_;
  SmallLayout small_;
  std::unique_ptr<vk::Arena> small_arena_;
  std::unique_ptr<vk::ArenaSet> big_;
};

struct Snapshot {
  std::unique_ptr<vk::Arena> arena;     // created on first use, size = small range
  uint32_t pos = 0;
  std::vector<uint32_t> tokens;
  bool valid = false;
};

// ---- step buffer --------------------------------------------------------------------------------------------------------
namespace step {
constexpr uint32_t kRowStride = 0x1A00;            // one row block (DESIGN 8.2 up to 0x1900, padded to 256)
// offsets inside a row block
constexpr uint32_t kTokenIn = 0x000, kPos = 0x004, kCtxLen = 0x008, kFlags = 0x00C;
constexpr uint32_t kRng = 0x010 /*u32[2]*/, kTemperature = 0x018, kTopK = 0x01C, kTopP = 0x020, kPresence = 0x024, kFrequency = 0x028,
                   kRepetition = 0x02C, kMode = 0x030;
constexpr uint32_t kKvBlockIndex = 0x040, kKvSlot = 0x044, kPooledBlockIndex = 0x048, kPleRingIndex = 0x04C;   // DESIGN 8.2
constexpr uint32_t kGdnConvRingIndex = 0x050, kIdxRingIndex = 0x054, kKvCells = 0x058;                         // windows 0.1 rings
// Sampling record of the output head (read by head_pre / head_fb / head_exact / head_final, written per row by the host): 8 words.
//   [0] flags: bit 0 = Gumbel noise in the ranked values (greedy chain, full-vocabulary sampling), bit 1 = the Gumbel rule of head_final (top-k / top-p)
//   [1] a (float): 1/T, the scale of the ranked values q = fma(z, a, g)     [2] pos: absolute position of the token being sampled (fed position + 1)
//   [3], [4] seed (lo, hi)    [5] top_k (0 = none)    [6] top_p (float)    [7] 1/T (float) for head_final
constexpr uint32_t kSamp = 0x05C, kSampWords = 8;
// K-list record of the truncated head with penalties (the layout is include/head_krec.glsl in the kernels): 32 words in the free tail of the row block, written by
// GpuCore::write_samp_record for the K-list head form (head_pre KM, head_kfb, head_ksel), ignored by every other plan.
constexpr uint32_t kSamp2 = 0x1900, kSamp2Words = 32;
// Round work: the slot of the feature buffer that the decode plan's tail stage copies this row's final residual into (GpuCore::set_feature_slot).
constexpr uint32_t kFeatSlot = 0x034;
constexpr uint32_t kEmb = 0x080;                   // bf16 emb[2048] (4096 B)
constexpr uint32_t kPleRows = 0x1080;              // 16 x 136 B Q8_0 rows
constexpr uint32_t kPleRowBytes = 136, kPleRowCount = 16, kEmbBytes = 4096;
// flags
constexpr uint32_t kFlagEmbReady = 1, kFlagPleReady = 2, kFlagAbort = 4;
// slot header after the last row: u32 n_rows, u32 reserved...
constexpr uint32_t kHeaderBytes = 256;
}  // namespace step

struct StepLayout {
  uint32_t slots = 4;                        // ring of slots, slot = step_index mod slots
  uint32_t slot_bytes = 256 * 1024;          // >= max_rows * kRowStride + kHeaderBytes
  uint32_t max_rows = 32;
  uint32_t header_offset() const { return max_rows * step::kRowStride; }
};

// Result of one row (host-cached memory, written by the sampler; DESIGN 8.2 `res`).
struct ResultRow {
  uint32_t token_out, flags;                 // flags: bit0 fallback, bit1 error
  float logit_out;
  uint32_t topk_id[32];
  float topk_logit[32];
  float tau_max, l1;
  uint32_t pad[3];
};
static_assert(sizeof(ResultRow) == 288, "ResultRow layout");

class StepBuffer {
 public:
  StepBuffer(vk::Context& ctx, const StepLayout& layout = {});
  const StepLayout& layout() const { return layout_; }
  bool in_vram() const { return in_.in_vram(); }
  uint8_t* slot(uint32_t step_index) const { return in_.data() + size_t(step_index % layout_.slots) * layout_.slot_bytes; }
  uint8_t* row(uint32_t step_index, uint32_t r) const { return slot(step_index) + size_t(r) * step::kRowStride; }
  uint64_t slot_address(uint32_t step_index) const { return in_.address(size_t(step_index % layout_.slots) * layout_.slot_bytes); }
  uint64_t result_address(uint32_t step_index, uint32_t r = 0) const { return res_.address(result_offset(step_index, r)); }
  volatile ResultRow* result(uint32_t step_index, uint32_t r = 0) const { return res_.as<volatile ResultRow>(result_offset(step_index, r)); }
  vk::HostBuffer& input() { return in_; }
  vk::HostBuffer& results() { return res_; }

  // Writes the control words of one row (token, position, derived indices). Everything else is written by the caller.
  void write_row_control(uint32_t step_index, uint32_t r, uint32_t token, uint32_t pos, uint32_t ctx_len, uint32_t flags, const SeqState::Derived& d) const;
  void set_rows(uint32_t step_index, uint32_t n_rows) const;
  // Test mode: env RUE_STEP_POISON=0xPATTERN (read once when the buffer is created) fills a whole slot (every row, the header) with the pattern before the host writes the rows a step uses;
  // a kernel that reads a word the host did not write for this step then shows up as a difference. One branch on a member without the variable.
  void poison_slot(uint32_t step_index) const {
    if (poison_on_) poison_slot_fill(step_index);
  }

 private:
  void poison_slot_fill(uint32_t step_index) const;
  bool poison_on_ = false;
  uint32_t poison_pattern_ = 0;
  size_t result_offset(uint32_t step_index, uint32_t r) const { return (size_t(step_index % layout_.slots) * layout_.max_rows + r) * sizeof(ResultRow); }
  StepLayout layout_;
  vk::HostBuffer in_, res_;
};

}  // namespace rue::engine
