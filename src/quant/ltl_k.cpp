// LTL codecs of the K-quant family: Q4_K, Q5_K, Q6_K (layout description in ltl_k.hpp). Q8_0 keeps the GGUF layout.
// Pure byte permutation inside sectors of 2,048 weights.
#include "quant/ltl_k.hpp"

#include <cstring>
#include <vector>

#include "quant/ltl.hpp"

namespace rue::quant {
namespace {

struct Seg {
  uint16_t src, dst, len;
};

struct SectorMap {
  size_t bytes = 0;
  std::vector<Seg> segs;
};

void add(SectorMap& m, unsigned src, unsigned dst, unsigned len) { m.segs.push_back(Seg{static_cast<uint16_t>(src), static_cast<uint16_t>(dst), static_cast<uint16_t>(len)}); }

SectorMap build_q4k() {
  SectorMap m;
  m.bytes = 1152;
  for (unsigned sb = 0; sb < 8; ++sb) {
    for (unsigned p = 0; p < 4; ++p) {
      const unsigned u = 4 * sb + p;
      add(m, sb * 144 + 16 + 32 * p, u * 16, 16);
      add(m, sb * 144 + 16 + 32 * p + 16, 512 + u * 16, 16);
    }
    add(m, sb * 144, 1024 + sb * 16, 16);
  }
  return m;
}

SectorMap build_q5k() {
  SectorMap m;
  m.bytes = 1408;
  for (unsigned sb = 0; sb < 8; ++sb) {
    for (unsigned p = 0; p < 4; ++p) {
      const unsigned u = 4 * sb + p;
      add(m, sb * 176 + 48 + 32 * p, u * 16, 16);
      add(m, sb * 176 + 48 + 32 * p + 16, 512 + u * 16, 16);
    }
    add(m, sb * 176 + 16, 1024 + sb * 32, 32);
    add(m, sb * 176, 1280 + sb * 16, 16);
  }
  return m;
}

SectorMap build_q6k() {
  SectorMap m;
  m.bytes = 1680;
  for (unsigned sb = 0; sb < 8; ++sb) {
    for (unsigned n = 0; n < 2; ++n) {
      const unsigned u = 2 * sb + n;
      for (unsigned i = 0; i < 4; ++i) add(m, sb * 210 + 64 * n + 16 * i, i * 256 + 16 * u, 16);
      for (unsigned j = 0; j < 2; ++j) add(m, sb * 210 + 128 + 32 * n + 16 * j, 1024 + 256 * j + 16 * u, 16);
      add(m, sb * 210 + 192 + 8 * n, 1536 + 8 * u, 8);
    }
    add(m, sb * 210 + 208, 1664 + 2 * sb, 2);
  }
  return m;
}

const SectorMap& map_of(gguf::Type t) {
  static const SectorMap q4 = build_q4k(), q5 = build_q5k(), q6 = build_q6k();
  static const SectorMap none;
  switch (t) {
    case gguf::Type::Q4_K: return q4;
    case gguf::Type::Q5_K: return q5;
    case gguf::Type::Q6_K: return q6;
    default: return none;
  }
}

template <gguf::Type T>
void repack_t(const uint8_t* gguf, uint8_t* ltl, uint64_t n_tiles) {
  const SectorMap& m = map_of(T);
  const uint64_t n_sectors = n_tiles / 2;
  for (uint64_t s = 0; s < n_sectors; ++s) {
    const uint8_t* src = gguf + s * m.bytes;
    uint8_t* dst = ltl + s * m.bytes;
    for (const Seg& g : m.segs) std::memcpy(dst + g.dst, src + g.src, g.len);
  }
  if (n_tiles & 1) std::memcpy(ltl + n_sectors * m.bytes, gguf + n_sectors * m.bytes, m.bytes / 2);   // trailing odd tile: unchanged
}

template <gguf::Type T>
void unrepack_t(const uint8_t* ltl, uint8_t* gguf, uint64_t n_tiles) {
  const SectorMap& m = map_of(T);
  const uint64_t n_sectors = n_tiles / 2;
  for (uint64_t s = 0; s < n_sectors; ++s) {
    const uint8_t* src = ltl + s * m.bytes;
    uint8_t* dst = gguf + s * m.bytes;
    for (const Seg& g : m.segs) std::memcpy(dst + g.src, src + g.dst, g.len);
  }
  if (n_tiles & 1) std::memcpy(gguf + n_sectors * m.bytes, ltl + n_sectors * m.bytes, m.bytes / 2);
}

const LtlCodec kQ4K = {gguf::Type::Q4_K, 576, repack_t<gguf::Type::Q4_K>, unrepack_t<gguf::Type::Q4_K>,
                       "Q4_K, sector = 2048 weights = 1152 B: plane qs0 [0,512) (16 B per unit, unit = 4*sb+p, lane = unit), plane qs1 [512,1024), "
                       "meta [1024,1152) = the 16-byte headers (d, dmin, scales[12]) of the 8 super-blocks."};
const LtlCodec kQ5K = {gguf::Type::Q5_K, 704, repack_t<gguf::Type::Q5_K>, unrepack_t<gguf::Type::Q5_K>,
                       "Q5_K, sector = 1408 B: planes qs0 [0,512) and qs1 [512,1024) as Q4_K, qh [1024,1280) = 32 B per super-block, "
                       "meta [1280,1408) = 16-byte headers."};
const LtlCodec kQ6K = {gguf::Type::Q6_K, 840, repack_t<gguf::Type::Q6_K>, unrepack_t<gguf::Type::Q6_K>,
                       "Q6_K, sector = 1680 B, unit = half super-block (lane = 2*sb+n): ql planes 4 x 256 B at i*256, qh planes 2 x 256 B at 1024, "
                       "scales 8 B per unit at 1536, d (2 B per super-block) at 1664."};

uint64_t splitmix(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

}  // namespace

// The loader repacks exactly the types that have a codec here: only Q6_K is adopted (measured:
// Q4_K and Q5_K read as fast from the GGUF layout, 723-731 GB/s on 12288 x 2048 with either layout; Q6_K blocks are only 2-byte
// aligned in GGUF, so its 128-bit loads need the planes). The Q4_K / Q5_K codecs stay available through ltl_k_codec_any().
const LtlCodec* ltl_codec_k(gguf::Type t) { return t == gguf::Type::Q6_K ? &kQ6K : nullptr; }

const LtlCodec* ltl_k_codec_any(gguf::Type t) {
  switch (t) {
    case gguf::Type::Q4_K: return &kQ4K;
    case gguf::Type::Q5_K: return &kQ5K;
    case gguf::Type::Q6_K: return &kQ6K;
    default: return nullptr;
  }
}

size_t ltl_k_sector_bytes(gguf::Type t) { return map_of(t).bytes; }

std::string ltl_k_roundtrip_tensor(gguf::Type t, const uint8_t* data, uint64_t n_bytes) {
  const LtlCodec* c = ltl_k_codec_any(t);
  if (!c) return "not a type of the LTL-K family";
  if (n_bytes % (2 * c->tile_bytes) != 0) return "tensor size is not a whole number of sectors";
  const uint64_t n_tiles = n_bytes / c->tile_bytes;
  std::vector<uint8_t> ltl(n_bytes), back(n_bytes);
  c->repack(data, ltl.data(), n_tiles);
  c->unrepack(ltl.data(), back.data(), n_tiles);
  if (std::memcmp(back.data(), data, n_bytes) != 0) return "unrepack(repack(x)) != x";
  if (std::memcmp(ltl.data(), data, n_bytes) == 0) return "repack changed nothing (suspicious)";
  return "";
}

std::string ltl_k_selftest(unsigned n_sectors, uint64_t seed) {
  for (gguf::Type t : {gguf::Type::Q4_K, gguf::Type::Q5_K, gguf::Type::Q6_K}) {
    const SectorMap& m = map_of(t);
    // coverage: every byte of the sector is written exactly once, and read exactly once
    std::vector<int> src_cover(m.bytes, 0), dst_cover(m.bytes, 0);
    for (const Seg& g : m.segs)
      for (unsigned i = 0; i < g.len; ++i) {
        if (g.src + i >= m.bytes || g.dst + i >= m.bytes) return std::string(gguf::type_name(t)) + ": segment outside the sector";
        ++src_cover[g.src + i];
        ++dst_cover[g.dst + i];
      }
    for (size_t i = 0; i < m.bytes; ++i)
      if (src_cover[i] != 1 || dst_cover[i] != 1) return std::string(gguf::type_name(t)) + ": byte " + std::to_string(i) + " is not covered exactly once";
    std::vector<uint8_t> x(static_cast<size_t>(n_sectors) * m.bytes);
    uint64_t s = seed ^ static_cast<uint64_t>(t);
    for (auto& b : x) b = static_cast<uint8_t>(splitmix(s) >> 56);
    if (std::string r = ltl_k_roundtrip_tensor(t, x.data(), x.size()); !r.empty()) return std::string(gguf::type_name(t)) + ": " + r;
  }
  return "";
}

}  // namespace rue::quant
