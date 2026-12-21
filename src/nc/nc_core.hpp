// nc_core: the Mistral 5 Nano (nemochonk) decode on the card, one token at a time (research/m5n/DESIGN.md W3-plan, milestone 1).
//
// Weights: every dense matrix (BF16 / F32 in the file) is quantised to Q8_0 at load (ref::gm::quantize_q8_0, rows concatenated
// where one product feeds one kernel: GDP wq|wk|wv -> the conv ring, wg|ssm_beta|ssm_alpha -> z|ba, MQA wk|wv|indexer k|indexer
// proj), products with act32 activations (nc_mv_k). The router keeps the file's F32 / BF16 gate (nc_router). The head is
// output.weight as Q8_0 plus nc_argmax (lowest id on ties): the qwen4 head table (head_exact) is Q6_K and fingerprinted to qwen4.
// Experts: nc_experts.hpp. The embedding row is converted on the host (BF16 -> f32) and copied into the three streams.
//
// A token is submitted in SEGMENTS that end after the shared expert of each MoE layer (the router of that layer ran before the
// mixer): the host reads the router's mail, the ExpertStore makes the picks readable (cold loads, VRAM fills), the next segment
// starts with the fill copies and the expert kernels. Every segment is recorded when it is needed (positions are push constants).
// With hostmoe the misses that remain after the store's fills are computed by nc_hostmoe's workers at that boundary (the latent
// is written to host memory); nc_moe_up then runs mode 1 (hits) + mode 2 (misses the host did not answer) and nc_moe_down takes
// the host partials (hp / hstat). No event gate: the card is idle while the host computes (milestone 2, simple form).
// ONE SUBMIT (RUE_M5N_ONESUB=1, milestone 2 in the form of spike/hetero/README.md "the mail inside a token"): the whole token is
// one command buffer. After each MoE router (and the latent) a compute barrier, a 4-byte fill writes the token's serial into mail
// word 63 and another barrier follows; mails (and, with hostmoe, the latent) live in VK_AMD_device_coherent_memory host memory
// (DEVICE_UNCACHED: the card's stores bypass its L2). The host polls the serial while the card runs the block's attention and
// shared expert, runs the ExpertStore (cold loads; policy lru only with fill=async) and the host workers, writes the status word
// and sets the layer's event; the card runs nc_moe_up mode 1 (hits) before vkCmdWaitEvents2 and mode 2 + nc_moe_down after it.
// Every error path and SIGINT / SIGTERM set all events before the process goes on, so the card never waits for a dead host.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nc/nc_experts.hpp"
#include "ref/nc_ref.hpp"

namespace rue::nc {

struct NcCoreOptions {
  std::string model;
  std::string device;          // "" = RUE_DEVICE or the default card
  int n_ctx = 4096;            // up to 262144 (MQA caches are allocated for n_ctx cells; nc.cpp serves at most 131072)
  int threads = 0;             // load threads, 0 = all cores
  long cache_mib = -1;         // RUE_M5N_CACHE_MIB: VRAM for expert slots, -1 = what is left after the rest (minus RUE_VRAM_RESERVE_MIB)
  long host_mib = -1;          // RUE_M5N_HOST_MIB: host tier, -1 = the host heap's budget minus 2 GiB (at most what VRAM does not hold)
  ExpertStoreOptions experts;  // policy, fill, rank file, fill_max (RUE_M5N_POLICY, RUE_M5N_FILL, RUE_M5N_RANK, RUE_M5N_FILL_MAX)
  bool hostmoe = false;        // RUE_M5N_HOSTMOE (from_env default 1): misses that stay misses (static, fill=after, fill_max) are computed by the
                               // host workers (nc_hostmoe, bit-identical partials) instead of the card reading them over PCIe
  int prefill = 0;             // RUE_M5N_PREFILL=B (from_env default 2048): prompts are consumed in batches of up to B tokens, layer by layer (prefill());
  bool reseed = false;         // RUE_M5N_RESEED (from_env default 0): ExpertStore::reseed() after every prefill()
                               // 0 = token by token (step)
  int ckpt_slots = 0;          // RUE_M5N_CKPT (from_env default 8; 0 = none): state checkpoints (ckpt_save / ckpt_restore), 30.2 MiB each
  bool ckpt_vram = false;      // RUE_M5N_CKPT_VRAM=1: the checkpoints live in VRAM (they cost expert slots); default: host memory (no VRAM cost)
  bool onesub = false;         // RUE_M5N_ONESUB (from_env default 1, 0 with policy lru and fill before / after): one submit per token, host events at the MoE layers (see above)
  bool verbose = false;
  static NcCoreOptions from_env(const std::string& model, int n_ctx);
};

struct NcTiming {
  uint64_t tokens = 0, segments = 0;
  double record_ms = 0, wait_ms = 0, host_ms = 0, total_ms = 0;
  uint64_t host_experts = 0;   // misses answered by the host workers
  double hostmoe_ms = 0;       // wall time waiting for them
  double mail_ms = 0;          // onesub: host time spent waiting for the routers' mails (the card is ahead of the host when small)
  uint64_t windows = 0, window_cols = 0;   // verify windows (window()) and their columns
  uint64_t window_misses = 0, window_miss_union = 0;   // host-computed misses of window columns, summed and as distinct experts per layer
  uint64_t latchecks = 0, latchanged = 0;   // RUE_M5N_LATCHECK: host jobs, and those whose latent changed while they ran
  // RUE_M5N_DETLOG=1 (debug): per MoE layer of every step, 4 hashes: latent (act32), router mail (ids + miss marks), host
  // answer bits, host partials of the answered slots
  std::vector<uint64_t> detlog;
  // RUE_M5N_PFDBG=1 (debug): per prefill segment (one per MoE layer, then the batch's end), 8 hashes: streams, router mails,
  // latent, the previous MoE layer's expert hidden (q plane), its per-pick outputs, its combined output, the GDP output (q plane),
  // the last MQA attention output (q plane)
  std::vector<uint64_t> pflog;
  std::vector<std::vector<uint8_t>> pfat;   // debug (RUE_M5N_PFDBG=1 RUE_M5N_PFAT=1): the attention output q plane after every prefill segment
  double window_ms = 0;
};

class NcCore {
 public:
  explicit NcCore(const NcCoreOptions& o);
  ~NcCore();
  NcCore(const NcCore&) = delete;
  NcCore& operator=(const NcCore&) = delete;

  const ref::nc::Config& config() const;
  int n_ctx() const;
  int pos() const;     // tokens consumed since reset()
  void reset();        // position 0, recurrent state zero

  // Consumes `token` at pos(). head: computes the logits and returns the greedy token (lowest id among equal maxima); logits
  // (optional, n_vocab floats) receives them. Without head returns -1 and skips the output layer.
  int32_t step(int32_t token, bool head, float* logits = nullptr);

  // Consumes n tokens without head, the same as n calls of step(token, false) bit for bit (the same kernels per column), but with
  // RUE_M5N_PREFILL=B in batches of up to B tokens LAYER BY LAYER: the dense products in COLS = 8 passes, the routed experts of a
  // layer grouped over the batch (every expert's weights read once per batch and layer, nc_moe_up / nc_moe_down GROUP modes),
  // one submit per MoE layer. With RUE_M5N_PREFILL=0 it is the step loop. The batches themselves fill nothing; with
  // NcCoreOptions::reseed, ExpertStore::reseed() then moves the most picked experts into VRAM.
  void prefill(const int32_t* tokens, int n);

  // Speculative verify (research/m5n/SPEC.md). window(t, n), n = 1 .. 8: the tokens t[0..n-1] at positions pos() .. pos() + n - 1
  // in one submit, the head on every column: argmax[c] (and logits[c * n_vocab ..] when given) are bit for bit what step(t[c],
  // true) returns after step(t[0]) .. step(t[c-1]). Nothing is committed until accept(a), a = 1 .. n: the first a tokens stay
  // (pos() += a), the rest are forgotten (GDP state: lazy commit of the kept columns by the next window / step / prefill; MQA
  // cells are overwritten later). Needs one submit per token and the host workers (the defaults).
  void window(const int32_t* tokens, int n, int32_t* argmax, float* logits = nullptr);
  void accept(int a);

  // State checkpoints (research/m5n/CACHE.md). The recurrent state after pos() tokens (GDP state f32 [24][64][128] and the 3 conv ring
  // slots of positions pos()-1 .. pos()-3, per GDP layer: ckpt_slot_bytes() in all) is copied into `slot`; ckpt_restore(slot) puts it
  // back and sets pos() to the position it was taken at. The MQA k / v and indexer key cells are addressed by position and are NOT
  // copied: after a restore to q the cells below q are what they were when the checkpoint was taken only if nothing wrote them since,
  // which the caller guarantees (nc.cpp: restoring q drops every checkpoint above q; reset() drops all). A pending verify-window
  // replay is committed first (save) or discarded (restore). Blocking; ~3 ms for 30 MiB.
  int ckpt_slots() const;
  size_t ckpt_slot_bytes() const;
  void ckpt_save(int slot);
  void ckpt_restore(int slot);
  int ckpt_pos(int slot) const;   // the position a slot was taken at, -1 = empty

  // Debug taps (rue-ncgpu taps): while on, every step() also copies the three streams after each block (f32 [NS][E], the
  // nc_ref tap L<block>.l_out) and, with head, result_norm (f32 [E]) into host memory. Slow (one copy per block); off by default.
  void set_taps(bool on);
  const float* tap_l_out(int block) const;   // null when taps are off or the block does not exist
  const float* tap_result_norm() const;
  // Debug (rue-ncgpu det): per block (in order) the recurrent state the next step reads: GDP state f32 [24][64][128] + the conv
  // ring slots of positions pos()-1, pos()-2, pos()-3 (f32 [16896] each); MQA k, v cells 0 .. pos()-1 (512 bytes each), then the
  // indexer k cells (256 bytes each). Blocking copies, slow.
  std::vector<std::vector<uint8_t>> debug_state_bytes();
  std::vector<uint8_t> debug_part_bytes();   // debug (RUE_M5N_PARTDBG=block): that block's attention partials [512][8][16][260] f32
  std::string debug_attn_replay(int reps, bool serial, bool full);   // debug: reruns of the last prefill's last attention partials, diffs
  // debug: the last MQA layer's indexer scores and selection recomputed on the host with the reference's functions (last step(), or
  // up to max_cols columns of the last prefill batch's last score slab); one line per column + a summary ("all equal" / "MISMATCH")
  std::string debug_idx_check(bool prefill, int max_cols = 4);
  std::string debug_idx_bench(int reps);   // debug: time per decode nc_idx_score / nc_idx_select dispatch at the current position
  const uint32_t* mail_ids(int block) const;   // the 10 expert ids the router of MoE block `block` picked last (null: no MoE)

  const ExpertStats& expert_stats() const;
  void reset_stats();
  const NcTiming& timing() const;
  std::string describe() const;   // configuration and memory (VRAM, host tier, RSS)

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

long process_rss_mib();   // VmRSS of this process

}  // namespace rue::nc
