// kv8_probe (glsl/kv8_probe.comp): the arithmetic of the 8-bit attention cache on the card against its CPU twin (kernels/support/kv_q8.hpp), word for word: the dequantisers of the two readers,
// the f16 rounding done in integer arithmetic, the quantiser of the writers (scale, int8 values), the integers-as-f16 of the decode reader. Every check is exact (tolerance 0).
// Shape key: n (tests). Variant axis mode: 0 kv8_k8, 1 kv8_v4, 2 kv8_f16_rne, 3 kv8_quant, 5 kv8_q8.
#include <cmath>
#include <cstring>

#include "kernels/kernel.hpp"
#include "kernels/support/kv_q8.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t src, dst;
  uint32_t n, pad0;
};

std::vector<uint8_t> words(const std::vector<uint32_t>& w) {
  std::vector<uint8_t> b(w.size() * 4);
  std::memcpy(b.data(), w.data(), b.size());
  return b;
}
float as_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
uint32_t as_u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
uint32_t pack2(uint16_t a, uint16_t b) { return uint32_t(a) | (uint32_t(b) << 16); }
// a random f16 scale: a normal one mostly, subnormal and tiny / huge ones now and then
uint16_t rand_scale(Rng& r, bool adv) {
  const uint32_t k = r.below(16);
  if (adv && k == 0) return static_cast<uint16_t>(r.below(0x400));              // subnormal
  if (adv && k == 1) return static_cast<uint16_t>(0x7000 + r.below(0xBFF));    // large, below 65504
  if (adv && k == 2) return 0;
  return static_cast<uint16_t>(0x2400 + r.below(0x1800));                       // 0.0049 .. 6
}
}  // namespace

RUE_KERNEL(kv8_probe) {
  k.doc = "the arithmetic of the 8-bit attention cache (dequantisers, f16 rounding in integer arithmetic, quantiser) against its CPU twin, word for word";
  k.spec_axis("mode", 1, {0, 1, 2, 3, 5}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"n", 1}}, Params{{"n", 100}}, Params{{"n", 4099}}};
  k.bench_shapes = {Params{{"n", 1 << 20}}};
  k.kinds = {"random", "adversarial"};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n"), mode = c.variant.u32("mode");
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    const uint32_t in_words = mode == 0 ? 4 : mode == 1 ? 2 : mode == 2 ? 1 : mode == 3 ? 32 : 2;
    const uint32_t out_words = mode == 0 ? 4 : mode == 1 ? 2 : mode == 2 ? 1 : mode == 3 ? 33 : 4;
    std::vector<uint32_t> in(static_cast<size_t>(n) * in_words);
    for (uint32_t t = 0; t < n; ++t) {
      uint32_t* w = &in[static_cast<size_t>(t) * in_words];
      if (mode == 0 || mode == 1 || mode == 5) {
        for (uint32_t j = 0; j < (mode == 1 ? 1u : 2u); ++j) w[j] = r.u32();
        if (mode == 0) w[2] = rand_scale(r, adv);
        if (mode == 1) w[1] = rand_scale(r, adv);
      } else if (mode == 2) {
        // products q * d (what the readers round), ties included, and random floats over the whole range of f16 and beyond
        const uint32_t kind = r.below(4);
        if (kind == 0) w[0] = as_u(static_cast<float>(static_cast<int>(r.below(255)) - 127) * f16_to_f32(rand_scale(r, adv)));
        else if (kind == 1) w[0] = as_u(std::ldexp(static_cast<float>(1 + 2 * r.below(1 << 12)), -25 + static_cast<int>(r.below(45))));   // exact ties of the f16 grid (odd mantissas at a random scale)
        else if (kind == 2) w[0] = as_u(static_cast<float>(r.normal() * std::pow(10.0, r.uniform(-9, 5))));
        else w[0] = as_u(static_cast<float>(r.normal()));
        if (!std::isfinite(as_f(w[0]))) w[0] = 0;
        if (adv && r.below(2) == 0) w[0] ^= 0x80000000u;
      } else {
        const double scale = adv ? std::pow(10.0, r.uniform(-7, 5)) : 1.0;
        const uint32_t mode_t = adv ? r.below(4) : 0;
        for (uint32_t j = 0; j < 32; ++j) {
          double v = r.normal() * scale;
          if (mode_t == 1) v = 0;                               // an all-zero group
          if (mode_t == 2 && j == 5) v *= 1000;                 // one large value
          w[j] = as_u(static_cast<float>(v));
        }
      }
    }
    Problem p;
    BufferSpec bi, bo;
    bi.name = "in"; bi.role = Role::Input; bi.bytes = in.size() * 4; bi.init = words(in);
    bo.name = "out"; bo.role = Role::Output; bo.bytes = static_cast<size_t>(n) * out_words * 4;
    p.bufs.push_back(std::move(bi));
    p.bufs.push_back(std::move(bo));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{a[0], a[1], n, 0};
      return std::vector<Launch>{Launch::make(pc, mode == 3 ? n : (n + 31) / 32)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      std::vector<uint32_t> src(in.size()), dst(static_cast<size_t>(n) * out_words);
      std::memcpy(src.data(), host[0].data(), src.size() * 4);
      for (uint32_t t = 0; t < n; ++t) {
        const uint32_t* w = &src[static_cast<size_t>(t) * in_words];
        uint32_t* o = &dst[static_cast<size_t>(t) * out_words];
        if (mode == 0 || mode == 1) {
          const uint16_t s = static_cast<uint16_t>(mode == 0 ? w[2] : w[1]);
          const uint32_t nw = mode == 0 ? 2 : 1;
          for (uint32_t j = 0; j < nw; ++j)
            for (uint32_t h = 0; h < 2; ++h) {
              const int8_t qa = static_cast<int8_t>((w[j] >> (16 * h)) & 0xFF), qb = static_cast<int8_t>((w[j] >> (16 * h + 8)) & 0xFF);
              o[j * 2 + h] = pack2(kv8::dequant_f16(qa, s), kv8::dequant_f16(qb, s));
            }
        } else if (mode == 2) {
          o[0] = f32_to_f16(as_f(w[0]));
        } else if (mode == 3) {
          float x[32];
          for (int j = 0; j < 32; ++j) x[j] = as_f(w[j]);
          int8_t q[32];
          const uint16_t s = kv8::quant_group(x, q);
          for (int j = 0; j < 32; ++j) o[j] = static_cast<uint32_t>(static_cast<int32_t>(q[j]));
          o[32] = s;
        } else {
          for (uint32_t j = 0; j < 2; ++j)
            for (uint32_t h = 0; h < 2; ++h) {
              const int8_t qa = static_cast<int8_t>((w[j] >> (16 * h)) & 0xFF), qb = static_cast<int8_t>((w[j] >> (16 * h + 8)) & 0xFF);
              o[j * 2 + h] = pack2(f32_to_f16(static_cast<float>(qa)), f32_to_f16(static_cast<float>(qb)));
            }
        }
      }
      out.expected[1].resize(dst.size() * 4);
      std::memcpy(out.expected[1].data(), dst.data(), dst.size() * 4);
    };
    p.checks = {Check{1, Elem::U32, 0.0, 0.0}};
    p.note = strf("mode %u, %u tests", mode, n);
    return p;
  };
}
