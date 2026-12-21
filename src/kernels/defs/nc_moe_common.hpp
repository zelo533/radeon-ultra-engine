// nc_moe_common.hpp: test cases shared by defs/nc_moe_up.cpp and defs/nc_moe_down.cpp: random experts in the card layout,
// a VRAM slot pool, a host copy, a router mail with a chosen hit / miss pattern.
//
// Layout (research/m5n/DESIGN.md 3.2, as the kernels read it): one expert = [up tensor 4096 x 768][down tensor 768 x 4096],
// each in card tiles (MXFP4: MX tiles, nc_mxfp4.glsl; IQ: LTL tiles, dec_iq.glsl), the down tensor at down_off (the up
// tensor's size, a multiple of 256). Slot pool: slot s at pool + s * slot_bytes. Host copy: expert e at host + e * slot_bytes.
// Slot table (nc_router): u32 [layer][512] -> slot or 0xFFFFFFFF; the mail carries the looked-up slot per pick.
// Directory form (dir = 1, the engine's): the experts of the host copy and the slots of the pool are stored in a scrambled order and
// the kernels find them through u64 byte-offset directories (hdir [kHostExperts], pdir [kSlots]); slot_bytes / host_stride are 0.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/nc_host.hpp"
#include "kernels/kernel.hpp"

namespace rue::kernels::ncm {

constexpr uint32_t kHostExperts = 12;   // experts in the test's host copy (ids 0..11)
constexpr uint32_t kSlots = 10;         // VRAM slots in the test's pool
constexpr size_t kUpWeights = static_cast<size_t>(nc::kHidden) * nc::kLatent;

inline int iq_id(int t) { return t == 1 ? 0 : t == 2 ? 3 : 5; }   // dec_iq.glsl type ids of IQ3_S, IQ2_S, IQ2_XXS
inline uint32_t tensor_bytes(int t) { return static_cast<uint32_t>(kUpWeights / 1024) * nc::nc_tile_bytes(t); }

struct Expert {
  std::vector<uint8_t> gguf;   // the tensor that is tested (up or down), GGUF bytes
  nc::BlockInts ints;
};

struct MoeCase {
  int t = 0;
  bool down = false;           // which tensor the case fills (the other one stays zero)
  uint32_t tb = 0, slot_bytes = 0, down_off = 0;
  std::vector<Expert> ex;      // kHostExperts
  std::vector<uint8_t> host, pool;
  uint32_t ids[nc::kUsed], slots[nc::kUsed];
  float w[nc::kUsed];
  std::vector<uint32_t> mail;  // 64 words, as nc_router writes it
  std::string kind;
  bool dir = false;            // directory form: hdir / pdir hold the byte offsets of the scrambled host copy and pool
  std::vector<uint64_t> hdir, pdir;
};

// tensor of one expert: GGUF bytes of kUpWeights weights (random / adversarial)
inline std::vector<uint8_t> random_tensor(int t, Rng& rng, bool adv) {
  if (t == 0) {
    const size_t nb = kUpWeights / 32;
    std::vector<uint8_t> g(nb * 17);
    rng.fill(g.data(), g.size());
    static const uint8_t adv_e[] = {0, 1, 255, 127, 100, 140, 254, 121};
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* blk = g.data() + b * 17;
      if (adv) {
        blk[0] = adv_e[(b + b / 7) % 8];
        if (b % 5 == 0) std::memset(blk + 1, 0x77, 16);        // all +12
        else if (b % 5 == 1) std::memset(blk + 1, 0xFF, 16);   // all -12
        else if (b % 5 == 2) std::memset(blk + 1, 0x88, 16);   // all -0
      } else {
        blk[0] = static_cast<uint8_t>(119 + rng.below(6));   // value scale 2^-9 .. 2^-4
      }
    }
    return g;
  }
  const iq::TypeInfo& ti = iq::info(iq_id(t));
  const size_t nb = kUpWeights / 256;
  std::vector<uint8_t> g(nb * ti.block_bytes);
  iq::random_blocks(ti, rng, g.data(), nb, adv);
  return g;
}

inline std::vector<uint8_t> to_card(int t, const std::vector<uint8_t>& g) {
  if (t == 0) return nc::mx_to_card(g.data(), kUpWeights / 32);
  return iq::to_gpu(iq::info(iq_id(t)), g.data(), kUpWeights / 256);
}

// hits: 0 every pick misses, 1 every pick is in a slot, 2 picks 1, 2, 4, 6, 7 miss.
inline std::shared_ptr<MoeCase> make_case(int t, bool down, int hits, const std::string& kind, Rng& rng) {
  auto c = std::make_shared<MoeCase>();
  c->t = t;
  c->down = down;
  c->kind = kind;
  c->tb = tensor_bytes(t);
  c->down_off = c->tb;
  c->slot_bytes = 2 * c->tb;
  c->ex.resize(kHostExperts);
  c->host.assign(static_cast<size_t>(kHostExperts) * c->slot_bytes, 0);
  c->pool.assign(static_cast<size_t>(kSlots) * c->slot_bytes, 0);
  const bool adv = kind == "adversarial";
  const size_t off = down ? c->down_off : 0;
  for (uint32_t e = 0; e < kHostExperts; ++e) {
    c->ex[e].gguf = random_tensor(t, rng, adv && e % 2 == 0);
    c->ex[e].ints = nc::block_ints(t, c->ex[e].gguf.data(), kUpWeights);
    const std::vector<uint8_t> card = to_card(t, c->ex[e].gguf);
    std::memcpy(c->host.data() + static_cast<size_t>(e) * c->slot_bytes + off, card.data(), card.size());
  }
  // 10 distinct experts in a random order, hit slots in a scrambled order
  std::vector<uint32_t> perm(kHostExperts);
  for (uint32_t i = 0; i < kHostExperts; ++i) perm[i] = i;
  for (uint32_t i = kHostExperts - 1; i > 0; --i) std::swap(perm[i], perm[rng.below(i + 1)]);
  c->mail.assign(64, 0);
  uint32_t miss = 0, nmiss = 0;
  for (int j = 0; j < nc::kUsed; ++j) {
    c->ids[j] = perm[j];
    const bool hit = hits == 1 || (hits == 2 && !(j == 1 || j == 2 || j == 4 || j == 6 || j == 7));
    c->slots[j] = hit ? static_cast<uint32_t>((j * 3 + 5) % kSlots) : nc::kMiss;
    if (hit) {
      std::memcpy(c->pool.data() + static_cast<size_t>(c->slots[j]) * c->slot_bytes, c->host.data() + static_cast<size_t>(c->ids[j]) * c->slot_bytes, c->slot_bytes);
    } else {
      miss |= 1u << j;
      ++nmiss;
    }
    c->w[j] = static_cast<float>(rng.uniform(0.05, 0.6));
    c->mail[j] = c->ids[j];
    c->mail[10 + j] = nc::f_bits(c->w[j]);
    c->mail[20 + j] = c->slots[j];
  }
  c->mail[30] = miss;
  c->mail[31] = nmiss;
  return c;
}

// The directory form of a case: expert e of the host copy moves to position kHostExperts - 1 - e, pool slot s to (7 s + 3) mod kSlots;
// the directories give the byte offsets of the new positions.
inline void make_directory(MoeCase& c) {
  c.dir = true;
  const size_t sb = c.slot_bytes;
  std::vector<uint8_t> host(c.host.size()), pool(c.pool.size());
  c.hdir.resize(kHostExperts);
  c.pdir.resize(kSlots);
  for (uint32_t e = 0; e < kHostExperts; ++e) {
    const uint32_t at = kHostExperts - 1 - e;
    std::memcpy(host.data() + at * sb, c.host.data() + e * sb, sb);
    c.hdir[e] = static_cast<uint64_t>(at) * sb;
  }
  for (uint32_t s = 0; s < kSlots; ++s) {
    const uint32_t at = (7 * s + 3) % kSlots;
    std::memcpy(pool.data() + at * sb, c.pool.data() + s * sb, sb);
    c.pdir[s] = static_cast<uint64_t>(at) * sb;
  }
  c.host.swap(host);
  c.pool.swap(pool);
}

inline std::vector<uint8_t> u64_bytes(const std::vector<uint64_t>& v) {
  std::vector<uint8_t> b(v.size() * 8);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

inline std::vector<uint8_t> u32_bytes(const std::vector<uint32_t>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

}  // namespace rue::kernels::ncm
