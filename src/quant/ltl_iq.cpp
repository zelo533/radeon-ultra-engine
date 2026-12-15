// LTL codecs of the i-quant family: IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS (docs/DESIGN.md section 3).
//
//
// IQ1_M keeps the GGUF layout (one layer, 3.5 MB per token, speed irrelevant: DESIGN 3.2); ltl_codec_iq(IQ1_M) is nullptr.
//
// The layout is FIELD-MAJOR over the four super-blocks of a tile: for every field of the GGUF block (in the order of the
// table below) the bytes of that field of super-block 0, then of super-block 1, 2, 3. Because each field of a super-block
// is an array with one fixed-size record per 32-weight sub-block (8 sub-blocks per super-block), the record of sub-block
// l of a tile (lane l of a wave32) sits at `plane_offset + l * record_size`: one coalesced 4-, 8- or 16-byte load per lane
// and plane. Fields with one record per SUPER-block (d, scales_h of IQ4_XS) are an array of 4 records, record j = l / 8.
//
// This is a pure permutation of the bytes of 4 consecutive GGUF blocks (the tile): nothing is added, nothing is changed.
//
//   type      tile bytes  planes (offset, bytes, what; lane record in brackets)
//   IQ4_XS    544   0:512 qs [16 B]    512:8 d [2 B per SB]  520:8 scales_h [2 B per SB]  528:16 scales_l [4 B per SB]
//   IQ3_S     440   0:256 qs [8 B]     256:128 signs [4 B]   384:8 d [2 B per SB]  392:32 qh [1 B]  424:16 scales [4 B per SB]
//   IQ3_XXS   392   0:256 qi [8 B]     256:128 ss u32 [4 B]  384:8 d [2 B per SB]
//   IQ2_S     328   0:128 qs [4 B]     128:128 sg [4 B]      256:32 qh [1 B]  288:32 scales [1 B]  320:8 d [2 B per SB]
//   IQ2_XS    296   0:256 qs u16x4 [8 B]  256:32 scales [1 B]  288:8 d [2 B per SB]
//   IQ2_XXS   264   0:256 (4 grid bytes + u32) [8 B]  256:8 d [2 B per SB]
//
// "[x B per SB]" fields hold one record per super-block: lane l reads record l / 8 (and for scales the byte inside it).
#include <cstring>

#include "quant/ltl.hpp"

namespace rue::quant {
namespace {

struct Field {
  uint32_t off, size;   // inside one GGUF block
};
struct Plan {
  uint32_t block_bytes;
  uint32_t nfields;
  Field f[5];
};

// field order = plane order inside the tile
constexpr Plan kIq4xs = {136, 4, {{8, 128}, {0, 2}, {2, 2}, {4, 4}, {0, 0}}};
constexpr Plan kIq3s = {110, 5, {{2, 64}, {74, 32}, {0, 2}, {66, 8}, {106, 4}}};
constexpr Plan kIq3xxs = {98, 3, {{2, 64}, {66, 32}, {0, 2}, {0, 0}, {0, 0}}};
constexpr Plan kIq2s = {82, 5, {{2, 32}, {34, 32}, {66, 8}, {74, 8}, {0, 2}}};
constexpr Plan kIq2xs = {74, 3, {{2, 64}, {66, 8}, {0, 2}, {0, 0}, {0, 0}}};
constexpr Plan kIq2xxs = {66, 2, {{2, 64}, {0, 2}, {0, 0}, {0, 0}, {0, 0}}};

template <const Plan& P>
void repack(const uint8_t* g, uint8_t* l, uint64_t n_tiles) {
  for (uint64_t t = 0; t < n_tiles; ++t, g += 4 * P.block_bytes, l += 4 * P.block_bytes) {
    uint8_t* o = l;
    for (uint32_t fi = 0; fi < P.nfields; ++fi)
      for (uint32_t j = 0; j < 4; ++j) {
        std::memcpy(o, g + j * P.block_bytes + P.f[fi].off, P.f[fi].size);
        o += P.f[fi].size;
      }
  }
}

template <const Plan& P>
void unrepack(const uint8_t* l, uint8_t* g, uint64_t n_tiles) {
  for (uint64_t t = 0; t < n_tiles; ++t, g += 4 * P.block_bytes, l += 4 * P.block_bytes) {
    const uint8_t* o = l;
    for (uint32_t fi = 0; fi < P.nfields; ++fi)
      for (uint32_t j = 0; j < 4; ++j) {
        std::memcpy(g + j * P.block_bytes + P.f[fi].off, o, P.f[fi].size);
        o += P.f[fi].size;
      }
  }
}

const LtlCodec kCodecIq4xs = {gguf::Type::IQ4_XS, 4 * 136, repack<kIq4xs>, unrepack<kIq4xs>,
    "IQ4_XS tile 544 B: qs 0:512 (16 B per lane: 4 words, low nibble = weights 0..15, high nibble = 16..31), d 512:8 (half per super-block j = lane/8), "
    "scales_h 520:8 (u16 per super-block), scales_l 528:16 (4 bytes per super-block; lane s = lane%8 uses byte s/2)."};
const LtlCodec kCodecIq3s = {gguf::Type::IQ3_S, 4 * 110, repack<kIq3s>, unrepack<kIq3s>,
    "IQ3_S tile 440 B: qs 0:256 (8 B per lane), signs 256:128 (u32 per lane), d 384:8 (half per super-block), qh 392:32 (byte per lane), "
    "scales 424:16 (4 bytes per super-block; lane s = lane%8 uses byte s/2, nibble s%2)."};
const LtlCodec kCodecIq3xxs = {gguf::Type::IQ3_XXS, 4 * 98, repack<kIq3xxs>, unrepack<kIq3xxs>,
    "IQ3_XXS tile 392 B: qi 0:256 (8 grid-index bytes per lane), ss 256:128 (u32 per lane: 4 x 7-bit signs, 4-bit scale in bits 28..31), "
    "d 384:8 (half per super-block)."};
const LtlCodec kCodecIq2s = {gguf::Type::IQ2_S, 4 * 82, repack<kIq2s>, unrepack<kIq2s>,
    "IQ2_S tile 328 B: qs 0:128 (4 index bytes per lane), sg 128:128 (4 sign bytes per lane), qh 256:32 (byte per lane), scales 288:32 "
    "(byte per lane: low nibble groups 0,1, high nibble groups 2,3), d 320:8 (half per super-block)."};
const LtlCodec kCodecIq2xs = {gguf::Type::IQ2_XS, 4 * 74, repack<kIq2xs>, unrepack<kIq2xs>,
    "IQ2_XS tile 296 B: qs 0:256 (4 x u16 per lane), scales 256:32 (byte per lane), d 288:8 (half per super-block)."};
const LtlCodec kCodecIq2xxs = {gguf::Type::IQ2_XXS, 4 * 66, repack<kIq2xxs>, unrepack<kIq2xxs>,
    "IQ2_XXS tile 264 B: sub-block records 0:256 (8 B per lane: 4 grid-index bytes, then u32 = 4 x 7-bit signs + 4-bit scale), d 256:8 "
    "(half per super-block)."};

}  // namespace

const LtlCodec* ltl_codec_iq(gguf::Type t) {
  switch (t) {
    case gguf::Type::IQ4_XS: return &kCodecIq4xs;
    case gguf::Type::IQ3_S: return &kCodecIq3s;
    case gguf::Type::IQ3_XXS: return &kCodecIq3xxs;
    case gguf::Type::IQ2_S: return &kCodecIq2s;
    case gguf::Type::IQ2_XS: return &kCodecIq2xs;
    case gguf::Type::IQ2_XXS: return &kCodecIq2xxs;
    default: return nullptr;   // IQ1_M (and every type of the other family) keeps the GGUF layout
  }
}

}  // namespace rue::quant
