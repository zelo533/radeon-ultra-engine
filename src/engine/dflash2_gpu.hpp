// Radeon Ultra Engine, engine: the DFlash2 block drafter on the card, weights and state.
//
// DrafterGpu loads the drafter file (stock: $RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf; a Q4_K / Q5_K file with Q8_0 selector tables is read as well, see docs/USAGE.md) into device memory, owns the drafter's own state (K / V ring of 2,048
// positions x 5 layers in f16, a host-visible control block, a host-visible output block) and the head shortlist (rows of the TARGET's Q6_K output.weight in a lane
// friendly layout, see glsl/dfl_head.comp). The recorded plans live in dflash2_plan.hpp; the computation is defined by src/draft/dflash2_*.cpp (CPU reference).
//
// INTERFACE (everything a round loop needs):
//   inputs   taps    device buffer of tap rows [rows][5][2048] f32 (tap A, the hyper-connection-mixed attention input of blocks 20,24,28,32,36 of the committed
//                    positions; a ring: row index modulo `tap_rows`), address given to the plan builder
//            ctl     host-visible control block (Ctl below): inject passes (first position, first tap row), the anchor token (id and embedding row), the
//                    position of the anchor (= number of committed positions = next ring position)
//   outputs  out     host-visible block (Out below): token[1..7], conf[1..7], choice[1..7], cand[1..7][16], logit[1..7][16]
//   state    ring    K / V cells of the 2,048 newest committed positions, f16, [layer][slot = position mod 2048][2 kv heads][128]; positions >= pos are never read
// Memory (device): see DrafterGpu::Memory. The selector tables (2 x 127 MB BF16, read sparsely) go to device memory (254 MB; the total is 584 MiB with a 32,768-row shortlist, inside the 0.6 GiB budget) unless DrafterOptions::selector_in_vram is false (host memory: +22 us per round).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"

namespace rue::engine {

namespace dfl {
constexpr uint32_t kD = 2048, kFf = 6144, kLayers = 5, kRing = 2048, kBlock = 8, kTopK = 16, kRank = 256, kTapRow = 5 * 2048, kHeads = 16, kKvHeads = 2, kHeadDim = 128;
constexpr uint32_t kProposals = 7, kMaxInject = 8, kMaxPasses = 4;
constexpr uint32_t kRingChunks = 16, kNPart = kRingChunks + 1;   // dfl_attn: workgroups per kv head (NSUB = 4: 128 slots each) + the block's own keys
constexpr uint32_t kMaskToken = 248077;

// Weight type of the drafter's matrices (fc, the five layers' q / k / v / o, gate / up / down, the two conv projections): the TYPE constant of mv_k. One type for the whole
// file (the stock file is Q8_0; a file made with llama-quantize --pure is Q4_K or Q5_K). Selector tables: BF16 (stock) or Q8_0.
enum MatType : uint32_t { kMatQ8_0 = 0, kMatQ4_K = 1, kMatQ5_K = 2 };
enum SelType : uint32_t { kSelBf16 = 0, kSelQ8_0 = 1 };
constexpr uint64_t mat_row_bytes(uint32_t type, uint32_t k) { return type == kMatQ8_0 ? uint64_t(k) / 32 * 34 : type == kMatQ4_K ? uint64_t(k) / 256 * 144 : uint64_t(k) / 256 * 176; }
constexpr uint64_t sel_row_bytes(uint32_t type) { return type == kSelBf16 ? uint64_t(kRank) * 2 : uint64_t(kRank) / 32 * 34; }

// Control block, host-written (HostBuffer ToDevice). Word offsets are fixed: the kernels read words 0..10 directly.
struct Ctl {
  uint32_t inj_pos0[4];       // word 0..3   first position of inject pass p
  uint32_t inj_tap_row0[4];   // word 4..7   first tap row of inject pass p (row index modulo tap_ring_rows)
  int32_t anchor_token;       // word 8      token id of the anchor (the last committed token, not yet in the context)
  uint32_t pos;               // word 9      position of the anchor = number of injected rows (ring positions 0 .. pos-1 are valid)
  uint32_t tap_ring_rows;     // word 10
  uint32_t head_limit;        // word 11     valid head rows: the static shortlist + the filled part of the recent ring (set by DrafterGpu::note_token)
  uint32_t pad[4];
  float anchor_emb[2048];     // byte 64     embedding row of the anchor token (f32)
  float mask_emb[2048];       //             embedding row of the mask token
};
static_assert(sizeof(Ctl) == 64 + 2 * 8192, "Ctl layout");

// Output block, device-written (HostBuffer FromDevice). Rows 1..7 are filled (row 0 is the anchor).
struct Out {
  int32_t token[8];           // proposed token ids
  int32_t choice[8];          // index of the chosen candidate
  int32_t cand[8][16];        // the 16 best ids of the row (logit descending, ties: lower id first)
  float conf[8];              // max softmax of the walk's score row
  float logit[8][16];         // their logits
};
static_assert(sizeof(Out) == (8 + 8 + 128) * 4 + (8 + 128) * 4, "Out layout");
}  // namespace dfl

struct DrafterOptions {
  uint32_t shortlist = 32768;               // rows of the head shortlist (token ids); 0 = every row of the vocabulary (exact head, 417 MB)
  std::vector<uint32_t> shortlist_ids;      // explicit list (ascending, unique); when non-empty it replaces the automatic one (`shortlist` is ignored)
  std::vector<uint32_t> shortlist_corpus;   // token ids that must be on the list first (their distinct ids), then the list is filled in id order
  bool selector_in_vram = true;             // selector tables (254 MB) in device memory (fits the 0.6 GiB budget: 584 MiB with a 32,768-row shortlist); false: host memory, about +22 us per round
  unsigned threads = 8;
  uint32_t tap_rows = 0;                    // rows of the tap buffer (ring modulus)
  uint32_t recent_rows = 4096;              // capacity of the recent-token ring: head rows of tokens seen in the request that are not on the static list (0 = none)
};

class DrafterGpu {
 public:
  // `target` provides token_embd.weight (BF16, the embedding rows of anchor and mask token) and output.weight (Q6_K, the head). Throws rue::Error.
  DrafterGpu(vk::Context& ctx, const gguf::File& drafter, const gguf::File& target, const DrafterOptions& opts);
  ~DrafterGpu();
  DrafterGpu(const DrafterGpu&) = delete;
  DrafterGpu& operator=(const DrafterGpu&) = delete;

  struct Layer {
    uint64_t attn_norm = 0, ffn_norm = 0, q_norm = 0, k_norm = 0, attn_conv_base = 0, ffn_conv_base = 0;
    uint64_t wq = 0, wk = 0, wv = 0, wo = 0, gate = 0, up = 0, down = 0, attn_conv_proj = 0, ffn_conv_proj = 0;
  };
  std::vector<Layer> layers;
  uint64_t fc = 0, enc_norm = 0, out_norm = 0, sel_hidden = 0, sel_pred = 0, sel_succ = 0;
  uint64_t k_norm_all = 0;                  // [5][128] f32: the layers' k_norm, contiguous (dfl_kvwrite)
  uint64_t head_rows = 0, head_idmap = 0;   // lane-layout Q6_K rows of the shortlist, token id of every row (0 = identity)
  uint32_t head_n = 0;                      // rows of the head arrays (static shortlist + recent ring capacity): what the head kernel is recorded for
  uint32_t head_static = 0;                 // rows of the static shortlist
  uint64_t kring = 0, vring = 0;            // [5][2048][2][128] f16
  uint32_t n_vocab = 0;
  bool selector_in_vram = false;
  uint32_t mat_type = dfl::kMatQ8_0;        // dfl::MatType of every matrix of the file
  uint32_t sel_type = dfl::kSelBf16;        // dfl::SelType of the two selector tables

  vk::HostBuffer& ctl_buffer() { return *ctl_; }
  vk::HostBuffer& out_buffer() { return *out_; }
  dfl::Ctl* ctl() const { return ctl_->as<dfl::Ctl>(); }
  const volatile dfl::Out* out() const { return out_->as<volatile dfl::Out>(); }
  uint64_t ctl_address() const { return ctl_->address(); }
  uint64_t out_address() const { return out_->address(); }

  // Sets the anchor: token id and its embedding row (from the target's token_embd.weight) in the control block.
  void set_anchor(int32_t token, uint32_t pos);
  // Forgets every committed row (the ring needs no clearing: positions >= pos are never read).
  void reset() { ctl()->pos = 0; }
  void zero_ring();
  vk::Arena& ring_arena() { return *ring_; }   // K cells of layer l at byte l * 1 MiB, V cells after the 5 K layers (tests)
  // The recent-token ring: tells the drafter that token `id` is part of the request (prompt or generated). A token that is not on the static shortlist and not in the ring yet gets
  // its head row copied into the next ring slot (1.7 KB: host work of about 5 us; the GPU must be idle) and ctl.head_limit grows. Returns true when a row was added.
  // Call it for every committed token before the forecast that follows (the prompt tokens at the start of the request).
  bool note_token(uint32_t id);
  void clear_recent();                      // new request
  uint32_t recent_count() const { return recent_filled_; }
  // Shortlist ids (ascending token ids of the static head rows); empty when the head covers the whole vocabulary.
  const std::vector<uint32_t>& shortlist_ids() const { return ids_; }

  struct Memory {
    uint64_t weights = 0, ring = 0, head = 0, selector = 0, small = 0;   // device bytes (selector: host bytes when !selector_in_vram)
    uint64_t device_total() const { return weights + ring + head + small + (selector_in_vram_ ? selector : 0); }
    bool selector_in_vram_ = false;
  } memory;
  std::string describe() const;

 private:
  vk::Context& ctx_;
  const gguf::File& target_;
  std::unique_ptr<vk::Arena> w_, ring_, head_, sel_, small_;
  std::unique_ptr<vk::HostBuffer> ctl_, out_;
  std::vector<uint32_t> ids_;
  std::vector<uint8_t> in_static_;                // vocab bitmap of the static list
  std::vector<int32_t> recent_slot_;              // token -> slot in the recent ring (-1)
  std::vector<uint32_t> recent_ids_;              // slot -> token
  uint32_t recent_cap_ = 0, recent_filled_ = 0, recent_next_ = 0;
  uint64_t head_off_ = 0, idm_off_ = 0;           // arena offsets of the rows and of the id map
  double load_s_ = 0;
  std::string phases_;
};

// Lane layout of one Q6_K row (1680 bytes) for dfl_head: ql [64][16] | qh [64][8] | sc [64][2] | d [8] (see glsl/dfl_head.comp). Exposed for the CPU tests.
void dfl_repack_q6k_row(const uint8_t* src, uint8_t* dst);

}  // namespace rue::engine
