// Radeon Ultra Engine, engine: the plain-decode StepPlan (one token, COLS = 1).
//
// build_decode_plan() turns the loaded model (DeviceModel), the sequence state (SeqState) and the head arrays into ONE StepPlan of
// the stages of docs/DESIGN.md section 5 (docs/ARCHITECTURE.md describes the plan as built):
//
//   start        step_begin (the embedding row from the step buffer) + ple_proj (beside it, depends on the host rows only)
//   block il     [il == 1: ple_mix]  hc_norm, hc_down, hc_up | mixer stages | hc_write | hc_norm, hc_down, hc_up | FFN stages | hc_write
//   head         hc_norm (float), hc_head_down, hc_head_up, head_exact (+ head_final)
//
// Stage names are "L<il>.<what>" (start: "start.*", head: "head.*") so a test can run a stage range. Workspace buffer names are shared by
// all layers ("R", "x", "hc.lo", "qraw" ...): a test reads them after the stage range of the block it is looking at.
//
// Per-token inputs: the kernels take the POSITION as a push constant (ring slots, cache cells), so the executor re-records the command
// buffers every token: DecodePlan::pos_refs lists every u32 payload field that holds the position of the token (the engine writes
// `pos` there with PlanExecutor::set_u32 and calls rerecord()). Everything else (step buffer slot, weights, state) is static.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "engine/loader.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"
#include "vk/shader_blob.hpp"

namespace rue::engine {

// The embedded SPIR-V of the engine's own shaders (src/engine/glsl: decode_*.comp), generated at build time.
vk::ShaderSet decode_shaders();

// The output head as the head kernels read it: Q6_K rows split into a "pre" array (656 B per row) and a "low" array (1,024 B per row).
struct HeadArrays {
  uint64_t pre = 0, low = 0;     // device addresses
  uint64_t kappa = 0;            // per-workgroup error bounds of the preselector (243 floats, already x 1.5), two-stage head
  uint32_t rows = 0;             // 248,320
  uint32_t nwg() const { return (rows + 1023) / 1024; }
};

struct DecodeConfig {
  uint32_t kv_cells = 65536;     // capacity of the KV cache and pooled keys (idx_score grid, score buffer)
  bool sparse = false;           // attention over the indexer's selection (needed once a token sees more than 2,051 cells)
  bool head = true;              // false: the plan ends after the last block (prompt reading steps, tests)
  uint32_t head_kout = 1;        // 1 = greedy (head_final picks the argmax), 20 = top-20 lists for the GPU sampler, 0 = no head_final (logits only)
  bool head_logits = false;      // head_exact also writes all 248,320 logits (CPU sampling, tests)
  bool head_lse = false;         // head_exact also writes the log-sum-exp parts per workgroup (top-p over the whole vocabulary; with head_logits and head_kout = 20)
  bool bf16_round = true;        // round the activations of the BF16 products like llama.cpp does where a kernel has the switch
  bool taps = false;             // kernels with an optional debug output write it (ple_mix cin)
  int first_block = 0;           // blocks [first_block, last_block] are in the plan (tests); the start stage only when first_block == 0
  int last_block = 39;
  bool final_mixer = true;       // hc_norm .. hc_head_up before the head (requires head)
  uint64_t rfinal_dst = 0;       // != 0: a tail stage copies the residual streams after the last block (f32 [4][2048], before the head mixer) to rfinal_dst + slot * 32 KiB,
                                 // slot = the word step::kFeatSlot of the step row (the drafters' `h`, round.hpp RowFeatures::r_final)
  uint64_t taps_dst = 0;         // != 0: the five taps (x of the attention hyper-connection read of blocks 20, 24, 28, 32, 36; f32 [5][2048]) are copied to taps_dst + slot * 40 KiB (+ tap * 8 KiB), same slot word
                                 // (round.hpp RowFeatures::taps; the DFlash2 drafter). Window plans (cols / window) write the same two rings by column instead (PlanExternals::rfinal / taps)
  bool head_ktop = false;        // the K-list head: top-k <= 32 / top-p of the kept entries / presence, frequency and repetition penalties, keyed Gumbel draw
                                 // over the survivors, exact; head_pre KM + head_kfb + head_ksel; plain steps and windows (head_kout must be 1: the result slot is the greedy one)
  bool slow_head = false;        // the exact slow path: ONE stage, head_exact with all 248,320 logits of a column whose act32 addresses are patched in (DecodePlan::addr_refs)
  bool two_stage_head = true;    // greedy only: preselector on the 2 high bits of the Q6_K quants + exact rescoring + guard (docs/DESIGN.md 6.1)
  // ---- verification windows (docs/DESIGN-windows.md): the SAME builder produces the plain token (cols = 1, window = false) and the window ----
  uint32_t cols = 1;             // W: rows (token columns) of the pass, 1..kMaxCols; column c is the position pos0 + c. Every per-token buffer is [cols] times as large
  bool window = false;           // a verification window: the recurrent state is committed lazily (gdn_delta no-commit + replay of the previous window's accepted rows from
                                 // the stores of PlanExternals), the plan ends with the accept walk (win_accept) when the head is the greedy / keyed one, and the row features
                                 // (residual after the last block, taps) are written to the external rings
};

// Addresses of buffers that live outside the plan.
struct PlanExternals {
  uint64_t step = 0;             // the step buffer slot of this executor (overridden per executor)
  uint64_t result = 0;           // head_final's result slot (host-visible), 48 words per column
  uint64_t params = 0;           // head_final's sampler parameters, 16 words per column (host-written)
  uint64_t ctrl = 0;             // 8,192 bytes of persistent, zero-initialised VRAM: [0, 64) the completion counters of the fused head (head_pre: 16 bytes per group of columns, from 0; head_fb up to 8 columns: one word per column, from 32);
                                 // [64, 3,904) the head counters of gdn_delta (30 layers x 32);
                                 // [3,968, 4,032) the row counters of the K-list head; [4,032, 4,096) head_fb's words of a window of more than 8 columns, one per column;
                                 // [4,096, 4,160) the completion counter of the router product of a window (mv_f PLAN)
  std::vector<uint64_t> router16;   // per block: address of the exact BF16 copy of [router 256 rows | shared gate 1 row] (0 = use the F32 tensors)
  // window plans (DecodeConfig::window)
  uint64_t gdn_store[2] = {0, 0};   // the two replay stores: [30 layers][32 rows][6208] f32 each (a window writes store[p], replays store[p ^ 1])
  uint64_t accept = 0;              // host-visible record of win_accept: m, flags, tokens[W], logit bits[W]
  uint64_t rfinal = 0;              // f32 [rows][4][2048]: the residual after the last block of every row (RowFeatures::r_final); 0 = not written
  uint64_t counts = 0;              // u32 [248,320]: how often every token was generated so far in this call (the penalties of the K-list head); 0 = none
  uint64_t taps = 0;                // f32 [rows][5][2048]: x of the attention hyper-connection read of blocks 20, 24, 28, 32, 36 (RowFeatures::taps); 0 = not written
};

struct PosRef {
  uint32_t stage = 0, disp = 0, off = 0;
};

// Fields of the gdn_delta dispatch of recurrent layer `layer` that change per window: n_replay (u32), store and replay (u64 addresses of that layer's slice of the stores).
struct GdnRef {
  uint32_t stage = 0, disp = 0, layer = 0;
};

struct DecodePlan {
  StepPlan plan;
  DecodeConfig cfg;
  std::vector<PosRef> pos_refs;                       // u32 fields = the position of the token (pos0 of column 0)
  std::vector<PosRef> addr_refs;                      // slow_head plans: the u64 push fields xq, xd, xs of the head_exact dispatch (set_u64 before the re-record)
  std::vector<GdnRef> gdn_refs;                       // window plans (and the flush plan): the gdn_delta dispatches, in layer order
  int stage_index(const std::string& name) const;     // -1 when absent
  // First and last stage index whose name starts with `prefix` ("L12." = block 12, "L12.attn" ...). {-1, -1} when none.
  std::pair<int, int> stage_range(const std::string& prefix) const;
  // Counts for the report.
  size_t barrier_stages() const { return plan.stages().size(); }
};

std::unique_ptr<DecodePlan> build_decode_plan(const DeviceModel& dm, const SeqState& seq, const HeadArrays& head, const PlanExternals& ext, const DecodeConfig& cfg);

// The flush of the lazy recurrent-state commit: ONE stage of 30 gdn_delta dispatches (flags 2 | 4: replay the accepted rows of the last window from its store, write the state
// back, nothing else). The host sets n_replay, replay (and the state addresses are fixed) through DecodePlan::gdn_refs like for a window.
std::unique_ptr<DecodePlan> build_flush_plan(const SeqState& seq, const PlanExternals& ext);

// Byte layout of the replay store of one recurrent layer inside a store: kStoreRows rows of kStoreRowFloats f32 (gdn_delta STORE_COL).
// Widest verification window the plan builder and the kernels' column-count specialisations are built for (round.hpp kMaxWindowRows is the policy's limit).
inline constexpr uint32_t kMaxCols = 16;
inline constexpr uint32_t kStoreRows = 32, kStoreRowFloats = 6208;
inline constexpr uint64_t kStoreLayerBytes = uint64_t(kStoreRows) * kStoreRowFloats * 4;
inline constexpr uint64_t kStoreBytes = 30 * kStoreLayerBytes;
// Byte offsets inside the push block of gdn_delta (PcGdn in decode_plan.cpp, checked there by static_assert): where the window verifier patches the per-window fields.
inline constexpr uint32_t kGdnPushStore = 112, kGdnPushReplay = 120, kGdnPushNReplay = 148;

// Builds the head arrays from the GGUF bytes of output.weight (Q6_K, 248,320 rows of 1,680 bytes) and uploads them. Multi-threaded host work.
// The two-stage head needs the bound table of head_kappa.hpp, which is valid for one output matrix only: build_head_store hashes the matrix
// while it copies it (HeadStore::fingerprint) and, when the hash is not kHeadKappaFingerprint, leaves arrays.kappa at 0, which makes every
// plan use the exact full head (head_fingerprint.hpp). RUE_HEAD_FP_WRONG=1 corrupts the computed hash on purpose (a test of that path).
struct HeadStore {
  std::unique_ptr<vk::Arena> arena;
  HeadArrays arrays;
  bool two_stage = false;       // the bound table matches this file; false: kappa is 0 and the full head is used
  uint64_t fingerprint = 0;     // hash of the bytes of output.weight
  double fingerprint_cpu_s = 0; // CPU seconds spent hashing, summed over the threads
  std::string message;          // the log line of a mismatch (empty when the table matches)
};
HeadStore build_head_store(vk::Context& ctx, const gguf::File& model, unsigned threads = 8);

}  // namespace rue::engine

namespace rue::engine {
// Exact BF16 copies of the routers (every router value of the file is exactly representable in 16 bits,
// the shared-expert gate row is checked here as well): per block one array of 257 rows x 2048 BF16 (router, then the gate row). A block whose
// values are not all exact gets address 0 (the plan then reads the F32 tensors). Uploaded into a new arena.
struct Router16 {
  std::unique_ptr<vk::Arena> arena;
  std::vector<uint64_t> addr;
  int exact_blocks = 0;
};
Router16 build_router16(vk::Context& ctx, const gguf::File& model);
}  // namespace rue::engine
