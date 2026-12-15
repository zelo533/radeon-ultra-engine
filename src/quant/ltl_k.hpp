// LTL-K: GPU weight layout of the K-quants Q4_K, Q5_K, Q6_K. Header of ltl_k.cpp.
//
// Pure byte permutation inside one SECTOR = 2,048 weights = 8 super-blocks = 2 tiles of ltl.hpp. Sectors stay where they
// are in the row (a row of K weights is K/2048 sectors, in order), so the row stride is unchanged and no rows move.
// Tensors whose row length is not a multiple of 2,048 do not use LTL-K (none of the dense K-quant matrices of the model
// file has one: K is 2,048 or 4,096). A trailing odd tile (never in the model) is copied unchanged.
//
// Inside a sector the bytes are cut into atoms (16 bytes, except Q6_K scales and d) and arranged in PLANES: a plane holds
// one atom per lane, lane l at plane offset l * atom, so a wave that reads plane p with lane = unit index loads
// 32 * 16 = 512 contiguous bytes with one instruction. "Unit" = the 64 weights (Q4_K, Q5_K: two 32-weight sub-blocks that
// share 32 bytes of nibbles) or 128 weights (Q6_K: one half of a super-block) one lane owns; a sector has 32 resp. 16 units.
//
//   Q4_K (1152 B): [0,512)    plane qs0: unit u = 4*sb + p: bytes 16..31 of 32-byte group p of super-block sb  (16 B x 32 units)
//                  [512,1024) plane qs1: the second 16 bytes of that group
//                  [1024,1152) meta: for sb 0..7 the first 16 bytes of the super-block (half d, half dmin, scales[12])
//   Q5_K (1408 B): planes qs0 [0,512), qs1 [512,1024) as Q4_K; qh [1024,1280): the 32 qh bytes of super-block sb at 1024 + 32*sb;
//                  meta [1280,1408): the 16 header bytes of super-block sb at 1280 + 16*sb
//   Q6_K (1680 B): unit u = 2*sb + n (n = half of the super-block): ql planes i = 0..3 at i*256 + 16*u hold ql[64n + 16i .. +16),
//                  qh planes j = 0..1 at 1024 + 256*j + 16*u hold qh[32n + 16j .. +16), scales [1536,1664): scales[8n .. 8n+8)
//                  of unit u at 1536 + 8*u, d [1664,1680): the half d of super-block sb at 1664 + 2*sb
// ADOPTED: Q6_K only. Q8_0, Q4_K and Q5_K keep the GGUF layout (measured: no speed difference for them).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "gguf/gguf.hpp"
#include "quant/ltl.hpp"

namespace rue::quant {

constexpr uint64_t kLtlKSectorWeights = 2048;

// All three codecs of the family (Q4_K, Q5_K, Q6_K), including the two that are NOT adopted (ltl_codec_k() returns only Q6_K).
const LtlCodec* ltl_k_codec_any(gguf::Type t);

// Bytes of one sector (1152, 1408, 1680) for Q4_K / Q5_K / Q6_K; 0 for any other type.
size_t ltl_k_sector_bytes(gguf::Type t);

// Round-trip self test on `n_sectors` random sectors of every type of the family (unrepack(repack(x)) == x, and the
// permutation covers every byte exactly once). Returns "" when fine, else a message.
std::string ltl_k_selftest(unsigned n_sectors = 64, uint64_t seed = 1);

// Round trip of a whole tensor (rows * row_bytes bytes at `data`); returns "" when fine. Used on every K-quant tensor of the model.
std::string ltl_k_roundtrip_tensor(gguf::Type t, const uint8_t* data, uint64_t n_bytes);

}  // namespace rue::quant
