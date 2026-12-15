// Host-side helpers of the i-quant kernel family (dec_iq_dump, moe_gu, moe_down, dec_iq_mv): type table, layer/type map of the
// real model, random and adversarial weight blocks, GGUF -> GPU layout, act32 column packing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"

namespace rue::kernels::iq {

// Type ids are those of dec_iq.glsl: 0 IQ3_S, 1 IQ4_XS, 2 IQ3_XXS, 3 IQ2_S, 4 IQ2_XS, 5 IQ2_XXS, 6 IQ1_M.
struct TypeInfo {
  int id;
  gguf::Type type;
  const char* name;
  uint32_t block_bytes;   // GGUF bytes per 256 weights
  uint32_t tile_bytes;    // 4 blocks
  double dfactor;         // float scale of a sub-block = half(d) * dfactor (see dec_iq.glsl)
  bool ltl;               // has an LTL codec (IQ1_M keeps the GGUF layout)
};
constexpr int kNumTypes = 8;   // 7 = CONTROL: IQ3_S expanded to nibbles (block_bytes = the GGUF IQ3_S block, tile_bytes = the expanded tile)
const TypeInfo& info(int id);

// The half scale d of a block, times dfactor, as an exact double (IQ1_M: d is spread over the four scale words).
double block_dscale(const TypeInfo& t, const uint8_t* block);

// n_blocks random blocks of type t with a normal, small scale (adversarial: patterns of all-ones / all-zeros / alternating
// code bytes and extreme but finite scales). Written as GGUF bytes.
void random_blocks(const TypeInfo& t, Rng& rng, uint8_t* out, size_t n_blocks, bool adversarial);

// GGUF bytes -> the layout the kernels read (LTL tiles, or a plain copy for IQ1_M). n_blocks % 4 == 0.
std::vector<uint8_t> to_gpu(const TypeInfo& t, const uint8_t* gguf, size_t n_blocks);

// What the real model has (docs/FORMATS.md role table): type id of the routed gate/up (down) tensor of a layer.
int type_gate_up(int layer);
int type_down(int layer);

// act32 of `cols` columns of n floats, laid out as the act32.glsl contract says: q at c*n, d at c*(n/32), s at c*(n/16).
struct ActCols {
  std::vector<int8_t> q;
  std::vector<float> d;
  std::vector<int32_t> s;
  std::vector<float> deq;   // q * d, what the dot products see (cols * n floats)
};
ActCols pack_cols(const std::vector<float>& x, size_t n, size_t cols);

// Row-exactness across variants: the first call with a key stores `words`, later calls (other COLS, workgroup size, ...) in the same
// process must give the identical bytes. Returns "" when equal or first, else a message.
std::string golden_compare(const std::string& key, const std::vector<uint8_t>& words);

std::vector<uint8_t> bytes_of(const void* p, size_t n);
template <class T>
std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
  return bytes_of(v.data(), v.size() * sizeof(T));
}

// Real model access: tensor name -> rows [row0, row0 + n) as GGUF bytes (copy). Throws rue::Error when absent.
std::vector<uint8_t> real_rows(const std::string& tensor, uint64_t row0, uint64_t nrows);

}  // namespace rue::kernels::iq
