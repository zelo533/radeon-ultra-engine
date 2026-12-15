// Lane-tile layout (LTL): the GPU weight layout of docs/DESIGN.md section 3.
//
// LTL is a pure permutation of a tensor's GGUF bytes: no bit changes, no bytes added. The 32-weight sub-blocks of a
// matrix are numbered row-major (idx = row * (K/32) + kb); a TILE is 32 consecutive sub-blocks (1,024 weights). Inside a
// tile the per-sub-block payload is stored as lane planes (plane p holds one word per sub-block, sub-block l at word l,
// so a 32-lane wave loads a plane with one coalesced instruction), followed by the tile's metadata (scales, d, ...).
// Every quantised matrix of the target model has a whole number of tiles.
//
// Two families implement their codecs in their own file, so two people can work in parallel:
//   ltl_k.cpp   Q8_0, Q4_K, Q5_K, Q6_K
//   ltl_iq.cpp  IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M
// A type without a codec keeps the GGUF layout on the GPU (F32, BF16, and any type whose author decides so).
#pragma once

#include <cstddef>
#include <cstdint>

#include "gguf/gguf.hpp"

namespace rue::quant {

struct LtlCodec {
  gguf::Type type;
  size_t tile_bytes;       // bytes of one tile = bytes of 1,024 weights in GGUF form (the layout adds nothing)
  // Both directions work on whole tiles; src and dst must not overlap. unrepack(repack(x)) == x bit for bit.
  void (*repack)(const uint8_t* gguf, uint8_t* ltl, uint64_t n_tiles);
  void (*unrepack)(const uint8_t* ltl, uint8_t* gguf, uint64_t n_tiles);
  // One paragraph for kernel writers: the planes in order (width, content), then the metadata layout.
  const char* layout;
};

constexpr uint64_t kLtlTileWeights = 1024;

// nullptr when the type keeps the GGUF layout.
const LtlCodec* ltl_codec(gguf::Type t);

// Implemented by the two family files. Each returns nullptr for types it does not handle.
const LtlCodec* ltl_codec_k(gguf::Type t);
const LtlCodec* ltl_codec_iq(gguf::Type t);

}  // namespace rue::quant
