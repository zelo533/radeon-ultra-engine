// Radeon Ultra Engine, engine: the attention cache format and the host helpers that read cells back.
//
// The cache of one attention layer is two arrays, K and V (state.hpp SeqState::kv_k / kv_v, mtp_state.hpp MtpState::kv_k / kv_v). `--kv f16` (the default) stores a cell as [2 heads][256 dims] f16
// (1,024 bytes): lossless, the cache of v1.2.0. The other formats store blocks of 4 cells (the unit the indexer selects) as small integer codes with a scale per group of 32 (q8, q4) or 16 (nvfp4)
// dims; the layouts, quantisers and the rotation are in kernels/support/kv_fmt.hpp (the shaders' twin is kernels/glsl/include/kv_fmt.glsl):
//
//   --kv f16      K and V f16                                          4,096 bytes per block of 4 cells   100 %
//   --kv q8       K and V int8 + f16 scale per 32, ROTATED             2,176 + 2,176                      53 %
//   --kv q8q4     K int8, V 4-bit (llama.cpp q4_0), ROTATED            2,176 + 1,152                      41 %
//   --kv nvfp4    K and V NVFP4 (E2M1 values, UE4M3 scale per 16), ROTATED   1,152 + 1,152                28 %   (emulated: the card has no FP4 hardware)
//   a suffix "-norot" leaves the rotation out (the 8-bit cache of the branch tune/kv8 is q8-norot), "-rot" adds it (f16-rot: the rotation alone, for measuring)
//   --kv auto     (default $RUE_KV, else f16)
//   cells:        at most 131,072 in every format (idx_select with 32 scores per thread above 65,536 cells, 16 up to it = the v1.2.0 plans)
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kernels/support/kv_fmt.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"

namespace rue::engine {

using kernels::kvf::Fmt;
using kernels::kvf::KvFmt;

constexpr uint32_t kMaxCells = 131072;       // idx_select with 32 scores per thread covers 32,768 blocks
constexpr uint32_t kBlocksEpt16 = 16384;     // blocks (4 cells) one idx_select workgroup handles with 16 scores per thread; above it the plans use 32

// "f16" | "q8" | "q8q4" | "nvfp4" with an optional "-norot" / "-rot" suffix; "auto" and "" = $RUE_KV, else f16. Throws rue::Error.
KvFmt parse_kv_format(const std::string& s);
std::string kv_format_name(const KvFmt& f);   // the text parse_kv_format accepts
const char* kv_fmt_name(Fmt f);               // "f16" | "q8" | "q4" | "nvfp4"
// Throws rue::Error when the context cannot be served (above 131,072 cells).
void kv_check_cells(uint32_t cells);

// The specialisation of a kernel that reads or writes the cache: constants 16 (K format), 17 (V format) and 18 (rotation) are set when they are not 0, so the f16 pipelines are exactly the ones
// the engine had before the compressed caches existed.
inline vk::PipelineDesc kv_spec(vk::PipelineDesc d, const KvFmt& f) {
  if (f.k != kernels::kvf::F16 || f.v != kernels::kvf::F16) { d.spec.set(16, f.k); d.spec.set(17, f.v); }
  if (f.rot) d.spec.set(18, 1);
  return d;
}
// attn_merge only rotates the output back: constant 18
inline vk::PipelineDesc kv_spec_merge(vk::PipelineDesc d, const KvFmt& f) {
  if (f.rot) d.spec.set(18, 1);
  return d;
}

// idx_select: scores per thread for a cache of `blocks` blocks (1,024 threads each)
inline uint32_t idx_select_ept(uint32_t blocks) { return blocks > kBlocksEpt16 ? 32u : 16u; }

// bytes of one layer's K (or V) array
inline uint64_t kv_layer_bytes(Fmt f, uint64_t cells) { return kernels::kvf::layer_bytes(f, cells); }

// Test / tool access (the card must be idle): cells [cell0, cell0 + n) of one layer's K or V array.
//  kv_read_f16: f16 bits [n][2][256]; a compressed cache is dequantised exactly as the prompt-reading kernel does (value = f16(code * d)). The values are in the stored domain (rotated when the cache rotates).
//  kv_read_raw: the stored bytes of the cells in a layout that does not depend on the neighbours: f16: 1,024 bytes per cell; compressed: per cell the values of both heads then their scales
//               (kvf::record_bytes). Two caches are bit-identical exactly when these are equal.
std::vector<uint16_t> kv_read_f16(const vk::Allocation& a, Fmt f, uint64_t cell0, uint64_t n);
std::vector<uint8_t> kv_read_raw(const vk::Allocation& a, Fmt f, uint64_t cell0, uint64_t n);
inline uint32_t kv_record_bytes(Fmt f) { return kernels::kvf::record_bytes(f); }

}  // namespace rue::engine
