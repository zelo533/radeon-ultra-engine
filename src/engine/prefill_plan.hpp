// Radeon Ultra Engine, engine: the StepPlan of one prompt-reading CHUNK (batched prefill).
//
// build_prefill_plan() turns the loaded model, the sequence state and one chunk (T tokens starting at position pos0) into a StepPlan made of
// the batched pf_* kernels of src/kernels (docs/DESIGN-prefill.md section 1):
//
//   start        pf_emb (host-staged BF16 embedding rows -> the four residual streams R [T][4][2048])
//   block il     [il == 1: n-gram injection pf_ple (+ ple_key / ple_value products): R -> R2]
//                HC read  pf_hc_norm -> pf_mm hc_down (split 1) -> pf_mm_hcfin -> pf_mm hc_up (stream mix + act32 of x)
//                GDN:  qkvz product || ba product -> pf_gdn prep / scan / fin -> ssm_out product with the residual write-back
//                QSA:  q product || k, v, indexer projections -> pf_kv -> [pf_idx_score -> idx_select -> pf_idx_union] -> pf_attn -> attn_output + write-back
//                FFN:  HC read, router || shared SwiGLU, pf_moe_book (3), pf_moe_gu, pf_moe_down || shared down, pf_moe_combine
//   (no head: the last prompt token is read by an ordinary decode step, which also gives the logits)
//
// Everything that persists is written where decode expects it (recurrent states, conv rings, K / V cells, index-key ring, pooled keys, n-gram ring).
// A plan is built per chunk (the host work is a few milliseconds): the chunk's T and pos0 are baked into the push constants and grids, while every
// workspace buffer is declared at the capacity `cap_tokens`, so the Workspace laid out once from the SUPERSET plan (ChunkSpec::superset) serves every chunk.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "engine/decode_plan.hpp"
#include "engine/loader.hpp"
#include "engine/mtp_state.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"

namespace rue::engine {

struct PrefillConfig {
  uint32_t cap_tokens = 2048;     // largest chunk (multiple of 16); workspace buffers are declared for this many tokens
  uint32_t kv_cells = 65536;      // context capacity of the sequence state (sizes the indexer score buffer)
  uint32_t idx_group = 1024;      // rows per indexer pass (score buffer = idx_group x blocks)
  bool taps = false;              // keep the drafters' per-row inputs: R after the last block, x of blocks 20, 24, 28, 32, 36 (buffers "tap.x20" ...)
  bool bf16_round = true;         // same switch as DecodeConfig::bf16_round (n-gram injection)
  bool mtp = false;               // the workspace is laid out for the draft block's catch-up stages appended to every chunk (ChunkSpec::mtp)
  // kernel choices (all measured; see prefill_plan.cpp and docs/FINDINGS.md)
  uint32_t moe_form = 1;          // routed-expert GEMM form for chunks >= moe_form_min tokens: 1 int8 matrix cores; 0 packed dot products
  uint32_t moe_form_min = 1024;
  uint32_t moe_tn = 64;           // pairs per work item for full chunks (smaller chunks use 32 / 16)
};

// The draft block (blk.40, MTP) on the card, for the stages that write ITS attention cache for every row of the chunk right behind the chunk's last block (batched catch-up:
// mtp_in -> eh_proj -> hyper-connection read -> k / v / index-key projections -> pf_kv). Row t of the chunk pairs the token at pos0 + t with the residual after the last
// block of row t - 1; row 0 takes h_prev (the previous chunk's last row, kept in h_keep by the stage that ends every chunk's catch-up, or zeros at the start of a sequence).
struct PrefillMtp {
  const MtpModel* model = nullptr;
  const MtpState* state = nullptr;
  uint64_t h_prev = 0;            // f32 [8192]: the residual of the row before the chunk's first row
  uint64_t h_keep = 0;            // f32 [8192]: receives the chunk's last row (the h of the next chunk's row 0)
};

struct ChunkSpec {
  uint32_t T = 0, pos0 = 0;
  uint64_t emb_rows = 0, ple_rows = 0;   // device addresses of the host-staged rows of THIS chunk: BF16 embedding [T][4096 B], n-gram rows [T][16 x 136 B]
  bool superset = false;                 // build every stage kind (dense AND sparse attention, all groups): used to lay out the Workspace
  const PrefillMtp* mtp = nullptr;       // set (with a model): append the draft block's catch-up stages; superset with cfg.mtp: the stages with placeholder addresses (layout only)
};

struct PrefillPlan {
  StepPlan plan;
  PrefillConfig cfg;
  ChunkSpec chunk;
  std::vector<std::string> tap_names;    // buffer names of the kept arrays (empty unless cfg.taps)
};

// Row staging layout (host side): per token 4,096 bytes of BF16 embedding and 16 x 136 bytes of n-gram rows.
constexpr uint32_t kEmbRowBytes = 4096, kPleRowBytes = 16 * 136;

std::unique_ptr<PrefillPlan> build_prefill_plan(const DeviceModel& dm, const SeqState& seq, const PrefillConfig& cfg, const ChunkSpec& chunk);

}  // namespace rue::engine
