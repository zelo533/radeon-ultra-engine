// Random-data parity of every decoder against ggml's own to_float (libggml-base of the reference llama.cpp tree).
// No model file needed. Every grid index, sign code and scale value shows up (4096 random blocks per type).
#include <cstdio>
#include <cstring>
#include <strings.h>

#include "oracle_util.hpp"

using rue::gguf::Type;

int main() {
  int bad = 0;
  // 1. geometry and numbering against ggml, for every type our enum names
  for (uint32_t raw = 0; raw < GGML_TYPE_COUNT; raw++) {
    if (!rue::gguf::type_known(raw)) continue;
    const Type t = Type(raw);
    const ggml_type g = ggml_type(raw);
    const bool ok = ::strcasecmp(ggml_type_name(g), rue::gguf::type_name(t)) == 0 &&
                    size_t(ggml_blck_size(g)) == rue::gguf::type_block_elems(t) &&
                    ggml_type_size(g) == rue::gguf::type_block_bytes(t);
    if (!ok) {
      std::fprintf(stderr, "FAIL type %u: ggml says %s blck=%lld size=%zu, we say %s blck=%zu size=%zu\n", raw,
                   ggml_type_name(g), (long long)ggml_blck_size(g), ggml_type_size(g), rue::gguf::type_name(t),
                   rue::gguf::type_block_elems(t), rue::gguf::type_block_bytes(t));
      bad++;
    }
  }
  std::printf("type table: numbering, names, block sizes and byte sizes agree with ggml for every Type\n");

  // 2. decoders on random blocks
  for (Type t : oracle::kRequiredTypes) {
    const size_t be = rue::gguf::type_block_elems(t);
    const size_t nblocks = be == 1 ? 1u << 20 : 4096;
    const size_t n = nblocks * be;
    std::vector<uint8_t> src = oracle::random_blocks(t, 7, nblocks);
    std::vector<float> a(n), b(n);
    rue::quant::dequantize(t, src.data(), a.data(), n);
    oracle::ggml_decode(t, src.data(), b.data(), int64_t(n));
    oracle::Diff d = oracle::compare(a.data(), b.data(), n);
    std::printf("%-8s %9zu elements  bit-identical: %s  (differing %llu, max abs %.3g, max rel %.3g)\n",
                rue::gguf::type_name(t), n, d.bit_diff == 0 ? "yes" : "NO", (unsigned long long)d.bit_diff,
                d.max_abs, d.max_rel);
    if (d.bit_diff) bad++;
    // the same bytes at an odd address (decoders must not assume alignment)
    std::vector<uint8_t> shifted(src.size() + 1);
    std::memcpy(shifted.data() + 1, src.data(), src.size());
    std::vector<float> c(n);
    rue::quant::dequantize(t, shifted.data() + 1, c.data(), n);
    if (std::memcmp(a.data(), c.data(), n * 4) != 0) {
      std::fprintf(stderr, "FAIL %s: result depends on source alignment\n", rue::gguf::type_name(t));
      bad++;
    }
  }
  // 3. fp16 / bf16 conversion: every one of the 65536 patterns (random_blocks avoids NaN/Inf only in the data above)
  {
    std::vector<uint16_t> all(65536);
    for (uint32_t i = 0; i < 65536; i++) all[i] = uint16_t(i);
    std::vector<float> a(65536), b(65536);
    for (uint32_t i = 0; i < 65536; i++) a[i] = rue::quant::f16_to_f32(all[i]);
    oracle::ggml_decode(Type::F16, reinterpret_cast<const uint8_t*>(all.data()), b.data(), 65536);
    oracle::Diff d = oracle::compare(a.data(), b.data(), 65536);
    std::printf("f16 all 65536 patterns: %llu differ (%llu of them NaN/Inf-related)\n", (unsigned long long)d.bit_diff,
                (unsigned long long)d.nan_diff);
    if (d.bit_diff) bad++;
    for (uint32_t i = 0; i < 65536; i++) a[i] = rue::quant::bf16_to_f32(all[i]);
    oracle::ggml_decode(Type::BF16, reinterpret_cast<const uint8_t*>(all.data()), b.data(), 65536);
    d = oracle::compare(a.data(), b.data(), 65536);
    std::printf("bf16 all 65536 patterns: %llu differ\n", (unsigned long long)d.bit_diff);
    if (d.bit_diff) bad++;
  }
  std::printf("oracle_test: %s\n", bad ? "FAILED" : "all bit-identical");
  return bad ? 1 : 0;
}
