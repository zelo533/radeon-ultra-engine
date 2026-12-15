// pf_mm_host.hpp: host-side helpers shared by the prefill GEMM registrations (defs/pf_mm.cpp, defs/pf_mm_out.cpp, defs/pf_mm_hc.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/ltl.hpp"
#include "quant/ltl_k.hpp"

namespace rue::kernels::pfh {

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

enum PfTy : int { kPQ8 = 0, kPQ4 = 1, kPQ5 = 2, kPQ6 = 3, kPIQ4 = 4 };

struct PfPC {   // mirrors `PC` of pf_mm.comp
  uint64_t w = 0, y = 0, aq = 0, ad = 0, as_ = 0, w2 = 0, p[7] = {0, 0, 0, 0, 0, 0, 0};
  uint32_t M = 0, K = 0, T = 0, row_bytes = 0, ldy = 0, row0 = 0, order = 1, ksteps = 0, aux = 0, pad0 = 0, pad1 = 0, pad2 = 0;
};
static_assert(sizeof(PfPC) == 152, "push block");

inline gguf::Type pf_gtype(int ty) { return ty == kPIQ4 ? gguf::Type::IQ4_XS : gguf_type(ty); }
inline uint32_t pf_row_bytes(int ty, uint32_t K) { return ty == kPIQ4 ? K / 256 * 136 : row_bytes_of(ty, K); }
inline uint32_t pf_k_multiple(int ty) { return ty == kPQ8 ? 64 : ty == kPQ4 || ty == kPQ5 ? 256 : ty == kPQ6 ? 2048 : 1024; }
inline const char* pf_name(int ty) { return ty == kPQ8 ? "Q8_0" : ty == kPQ4 ? "Q4_K" : ty == kPQ5 ? "Q5_K" : ty == kPQ6 ? "Q6_K" : "IQ4_XS"; }

// cfg encoding: type*1000 + tile*100 + wave64*10 + a0   tile 0 128x128, 1 64x128, 2 128x64, 3 64x64   (see the rue:variant lines of pf_mm.comp)
inline int cfg_of(int ty, int tile, int wave, int a0) { return ty * 1000 + tile * 100 + (wave == 64 ? 10 : 0) + a0; }
inline int cfg_wave(int64_t cfg) { return (cfg / 10) % 10 ? 64 : 32; }   // tens digit: 0 wave32, 1 wave64, 2 w64 pad 0, 3 w64 pad 2, 4 w64 4x1 waves, 5 w64 1x4 waves
inline int cfg_tile_bt(int64_t cfg) { const int t = (cfg / 100) % 10; return t == 7 ? 192 : t == 0 || t == 2 || t == 4 || t == 6 || t == 8 || t == 9 ? 128 : 64; }
inline int cfg_tile_bw(int64_t cfg) { const int t = (cfg / 100) % 10; return t == 6 ? 192 : t == 5 ? 96 : t == 0 || t == 1 || t == 7 || t == 8 || t == 9 ? 128 : t == 4 ? 32 : 64; }
inline bool cfg_a0(int64_t cfg) { return cfg % 10 == 1; }

// random IQ4_XS blocks in GGUF layout (sane half scale; adversarial: patterned bytes)
inline std::vector<uint8_t> gen_iq4(const std::string& kind, uint64_t rows, uint32_t K, Rng& rng) {
  const uint32_t nb = K / 256;
  std::vector<uint8_t> w(rows * nb * 136);
  for (uint64_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < nb; ++b) {
      uint8_t* blk = w.data() + (r * nb + b) * 136;
      for (int i = 0; i < 136; ++i) blk[i] = static_cast<uint8_t>(rng.u32() >> 24);
      if (kind == "adversarial") {
        const uint32_t mode = static_cast<uint32_t>((r + b) % 4);
        for (int i = 2; i < 136; ++i) blk[i] = mode == 0 ? 0xFF : mode == 1 ? 0x00 : mode == 2 ? (i % 2 ? 0x0F : 0xF0) : blk[i];
      }
      uint16_t d = kind == "exact" ? 0x3C00 : sane_half(rng, false);
      if (kind == "adversarial") { static const uint16_t kAd[4] = {0x4400, 0x0001, 0x3C00, 0x0400}; d = kAd[(r + b) % 4]; }
      std::memcpy(blk, &d, 2);
      if (kind == "exact") {   // small scales so that every float stays an exact integer: ls in 28..36, quants as they are (codebook values <= 127)
        blk[2] = 0; blk[3] = 0;                                                  // scales_h = 0 -> ls = low nibble only (0..15)
        for (int i = 4; i < 8; ++i) blk[i] = static_cast<uint8_t>(rng.below(16) | (rng.below(16) << 4));
      }
    }
  return w;
}

struct PfCfg {
  int ty = kPQ5;
  uint32_t M = 0, K = 0, T = 0, order = 1;
  int64_t cfg = 0;
  std::shared_ptr<std::vector<uint8_t>> gguf = std::make_shared<std::vector<uint8_t>>();   // M rows, GGUF layout
  std::vector<Act32> acts;                                                                  // T columns
  std::string kind, note;
  bool control = false;   // control kernel: no reference, no checks
};

inline std::vector<uint8_t> pf_gpu_layout(int ty, const std::vector<uint8_t>& g, uint32_t M, uint32_t K) {
  if (ty == kPQ6) return to_gpu_layout(kQ6K, 1, g);
  if (ty == kPIQ4) {
    const quant::LtlCodec* c = quant::ltl_codec_iq(gguf::Type::IQ4_XS);
    std::vector<uint8_t> out(g.size());
    c->repack(g.data(), out.data(), g.size() / c->tile_bytes);
    (void)M; (void)K;
    return out;
  }
  return g;
}


inline std::vector<uint8_t> synth_weights(int ty, const std::string& kind, uint32_t M, uint32_t K, Rng& rng) {
  const uint64_t bytes = static_cast<uint64_t>(M) * pf_row_bytes(ty, K);
  const bool big = bytes > (48u << 20);
  auto gen = [&](uint32_t rows) { return ty == kPIQ4 ? gen_iq4(kind, rows, K, rng) : gen_blocks(ty, kind, rows, K, rng); };
  if (!big) return gen(M);
  std::vector<uint8_t> w = gen(std::min<uint32_t>(M, 2048)), out(bytes);   // benchmark-size: tiled random rows
  for (size_t off = 0; off < bytes; off += w.size()) std::memcpy(out.data() + off, w.data(), std::min(w.size(), bytes - static_cast<size_t>(off)));
  return out;
}


}  // namespace rue::kernels::pfh
