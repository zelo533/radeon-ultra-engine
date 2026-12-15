#include "kernels/defs/dec_iq_host.hpp"

#include <cmath>
#include <cstring>
#include <map>
#include <mutex>

#include "kernels/support/fixtures.hpp"
#include "quant/ltl.hpp"
#include "quant/quant.hpp"
#include "quant/tables.hpp"

namespace rue::kernels::iq {

static const TypeInfo kTypes[kNumTypes] = {
    {0, gguf::Type::IQ3_S, "IQ3_S", 110, 440, 1.0, true},      {1, gguf::Type::IQ4_XS, "IQ4_XS", 136, 544, 1.0, true},
    {2, gguf::Type::IQ3_XXS, "IQ3_XXS", 98, 392, 0.25, true},  {3, gguf::Type::IQ2_S, "IQ2_S", 82, 328, 0.125, true},
    {4, gguf::Type::IQ2_XS, "IQ2_XS", 74, 296, 0.125, true},   {5, gguf::Type::IQ2_XXS, "IQ2_XXS", 66, 264, 0.125, true},
    {6, gguf::Type::IQ1_M, "IQ1_M", 56, 224, 0.125, false},
    {7, gguf::Type::IQ3_S, "IQ3_S/x", 110, 536, 1.0, false},
};

const TypeInfo& info(int id) {
  if (id < 0 || id >= kNumTypes) fail("iq::info: bad type id %d", id);
  return kTypes[id];
}

static uint16_t ld16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}

double block_dscale(const TypeInfo& t, const uint8_t* b) {
  uint16_t h;
  if (t.id == 6) {
    uint16_t s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
    h = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0xF0) | ((s2 >> 4) & 0xF00) | (s3 & 0xF000));
  } else {
    h = ld16(b);
  }
  return static_cast<double>(f16_to_f32(h)) * t.dfactor;
}

static void set_d(const TypeInfo& t, uint8_t* b, uint16_t h) {
  if (t.id == 6) {
    for (int i = 0; i < 4; ++i) {
      uint16_t w = ld16(b + 48 + 2 * i);
      w = static_cast<uint16_t>((w & 0x0FFF) | (((h >> (4 * i)) & 0xF) << 12));
      std::memcpy(b + 48 + 2 * i, &w, 2);
    }
  } else {
    std::memcpy(b, &h, 2);
  }
}

void random_blocks(const TypeInfo& t, Rng& rng, uint8_t* out, size_t n, bool adv) {
  static const uint16_t adv_scales[] = {0x3C00, 0xB800, 0x2400, 0x4000, 0x3800, 0xA000};   // 1, -0.5, 2^-6, 2, 0.5, -2^-7
  for (size_t i = 0; i < n; ++i) {
    uint8_t* b = out + i * t.block_bytes;
    if (!adv) {
      rng.fill(b, t.block_bytes);
      uint32_t sign = rng.u32() & 1u, e = 11u + rng.below(4), m = rng.u32() & 0x3FFu;   // 2^-4 .. 2^-1
      set_d(t, b, static_cast<uint16_t>((sign << 15) | (e << 10) | m));
    } else {
      switch (i % 6) {
        case 0: std::memset(b, 0xFF, t.block_bytes); break;
        case 1: std::memset(b, 0x00, t.block_bytes); break;
        case 2: std::memset(b, 0xAA, t.block_bytes); break;
        case 3: std::memset(b, 0x55, t.block_bytes); break;
        case 4:
          for (uint32_t j = 0; j < t.block_bytes; ++j) b[j] = static_cast<uint8_t>(j * 37u + i);
          break;
        default: rng.fill(b, t.block_bytes);
      }
      set_d(t, b, adv_scales[(i / 6 + i) % 6]);
    }
  }
}

// IQ3_S block -> the weights of sub-block s as signed odd integers (-15..15), straight from the format of docs/FORMATS.md
static void iq3s_weights(const uint8_t* b, int s, int w[32]) {
  const uint8_t* qs = b + 2 + 8 * s;
  const uint8_t qh = b[66 + s];
  const uint8_t* sg = b + 74 + 4 * s;
  for (int l = 0; l < 4; ++l) {
    const uint32_t g0 = quant::tables::iq3s_grid[qs[2 * l] | (((qh >> (2 * l)) & 1) << 8)];
    const uint32_t g1 = quant::tables::iq3s_grid[qs[2 * l + 1] | (((qh >> (2 * l + 1)) & 1) << 8)];
    for (int j = 0; j < 4; ++j) {
      w[8 * l + j] = static_cast<int>((g0 >> (8 * j)) & 0xFF) * ((sg[l] >> j) & 1 ? -1 : 1);
      w[8 * l + 4 + j] = static_cast<int>((g1 >> (8 * j)) & 0xFF) * ((sg[l] >> (j + 4)) & 1 ? -1 : 1);
    }
  }
}

static std::vector<uint8_t> expand_iq3s(const uint8_t* g, size_t n_blocks) {
  std::vector<uint8_t> out(n_blocks / 4 * 536);
  for (size_t tile = 0; tile < n_blocks / 4; ++tile) {
    uint8_t* o = out.data() + tile * 536;
    for (int j = 0; j < 4; ++j) {
      const uint8_t* b = g + (tile * 4 + j) * 110;
      for (int s = 0; s < 8; ++s) {
        int w[32];
        iq3s_weights(b, s, w);
        uint8_t* lane = o + 16 * (j * 8 + s);
        for (int k = 0; k < 4; ++k)
          for (int jj = 0; jj < 4; ++jj) {
            const int lo = (w[4 * k + jj] + 15) / 2, hi = (w[16 + 4 * k + jj] + 15) / 2;
            lane[4 * k + jj] = static_cast<uint8_t>(lo | (hi << 4));
          }
      }
      std::memcpy(o + 512 + 2 * j, b, 2);          // d
      std::memcpy(o + 520 + 4 * j, b + 106, 4);    // scales
    }
  }
  return out;
}

std::vector<uint8_t> to_gpu(const TypeInfo& t, const uint8_t* g, size_t n_blocks) {
  if (n_blocks % 4) fail("iq::to_gpu: %zu blocks is not a whole number of tiles", n_blocks);
  if (t.id == 7) return expand_iq3s(g, n_blocks);
  std::vector<uint8_t> out(n_blocks * t.block_bytes);
  const quant::LtlCodec* c = t.ltl ? quant::ltl_codec(t.type) : nullptr;
  if (!c) {
    std::memcpy(out.data(), g, out.size());
    return out;
  }
  if (c->tile_bytes != t.tile_bytes) fail("iq::to_gpu: codec tile size mismatch for %s", t.name);
  c->repack(g, out.data(), n_blocks / 4);
  return out;
}

int type_gate_up(int l) {
  if (l == 0 || l == 2) return 5;                 // IQ2_XXS
  if (l == 1) return 6;                           // IQ1_M
  if (l == 3) return 4;                           // IQ2_XS
  if (l == 4 || l == 22) return 3;                // IQ2_S
  if (l == 8 || l == 9 || l == 18 || l == 37 || (l >= 11 && l <= 13)) return 2;   // IQ3_XXS
  return 0;                                       // IQ3_S
}

int type_down(int l) {
  if (l >= 8 && l <= 33) return 1;                // IQ4_XS
  if (l == 2) return 3;                           // IQ2_S
  if (l == 35) return 2;                          // IQ3_XXS
  return 0;                                       // IQ3_S
}

ActCols pack_cols(const std::vector<float>& x, size_t n, size_t cols) {
  ActCols a;
  a.q.resize(n * cols);
  a.d.resize(n / 32 * cols);
  a.s.resize(n / 16 * cols);
  a.deq.resize(n * cols);
  for (size_t c = 0; c < cols; ++c) {
    Act32 r = act32_quantize(x.data() + c * n, n);
    std::memcpy(a.q.data() + c * n, r.q.data(), n);
    std::memcpy(a.d.data() + c * (n / 32), r.d.data(), r.d.size() * 4);
    std::memcpy(a.s.data() + c * (n / 16), r.s.data(), r.s.size() * 4);
    for (size_t i = 0; i < n; ++i) a.deq[c * n + i] = static_cast<float>(r.q[i]) * r.d[i / 32];
  }
  return a;
}

std::string golden_compare(const std::string& key, const std::vector<uint8_t>& words) {
  static std::mutex mu;
  static std::map<std::string, std::vector<uint8_t>> store;
  std::lock_guard<std::mutex> lock(mu);
  auto it = store.find(key);
  if (it == store.end()) {
    store[key] = words;
    return "";
  }
  if (it->second.size() != words.size()) return "row-exact: size differs from the first run with key " + key;
  for (size_t i = 0; i < words.size(); ++i)
    if (it->second[i] != words[i]) return strf("row-exact: byte %zu differs from the first run with key %s (%02x vs %02x)", i, key.c_str(), it->second[i], words[i]);
  return "";
}

std::vector<uint8_t> bytes_of(const void* p, size_t n) {
  std::vector<uint8_t> v(n);
  if (n) std::memcpy(v.data(), p, n);
  return v;
}

std::vector<uint8_t> real_rows(const std::string& name, uint64_t row0, uint64_t nrows) {
  const gguf::Tensor& t = model_file().get(name);
  if (row0 + nrows > t.n_rows()) fail("real_rows(%s): rows %llu..%llu outside %llu", name.c_str(), (unsigned long long)row0,
                                      (unsigned long long)(row0 + nrows), (unsigned long long)t.n_rows());
  const uint64_t rb = t.row_bytes();
  return bytes_of(t.data + row0 * rb, nrows * rb);
}

}  // namespace rue::kernels::iq
