// ple_emb: the n-gram embedding decoded once per column (GLSL: glsl/ple_emb.comp). emb[c][h*128 + b*32 + e] = float(f16 d) * float(int8 q) of the
// 16 raw Q8_0 rows (16 x 136 bytes) of the column, rounded to bf16 when rndbf = 1 (what ple_proj's prologue computed in every workgroup). Exact: compared bit for bit
// with the CPU dequantizer (+ round_bf16).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t rows, emb;
  uint32_t rows_stride, pad;
};
constexpr uint32_t kStride = 2304;   // bytes between the raw rows of two columns (2176 used)
}  // namespace

RUE_KERNEL(ple_emb) {
  k.doc = "n-gram embedding decode: 16 raw Q8_0 rows -> 2048 f32 per column (optionally rounded to bf16)";
  k.spec_axis("rndbf", 2, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"cols", 1}}, Params{{"cols", 3}}, Params{{"cols", 8}}};
  k.bench_shapes = {Params{{"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.shape.u32("cols"), RB = c.variant.u32("rndbf");
    const bool adv = c.kind == "adversarial";
    std::vector<uint8_t> raw(static_cast<size_t>(COLS) * kStride, 0);
    std::vector<uint8_t> want(static_cast<size_t>(COLS) * 2048 * 4);
    for (uint32_t col = 0; col < COLS; ++col) {
      Rng cr(mix64(c.rng.u64() ^ (0x2000u + col)));
      std::vector<uint8_t> r = random_q8(cr, 16, 128, adv);
      std::memcpy(raw.data() + static_cast<size_t>(col) * kStride, r.data(), 2176);
      std::vector<float> emb(2048);
      for (int h = 0; h < 16; ++h) quant::dequantize(gguf::Type::Q8_0, raw.data() + static_cast<size_t>(col) * kStride + h * 136, emb.data() + h * 128, 128);
      cr.fill(raw.data() + static_cast<size_t>(col) * kStride + 2176, kStride - 2176);   // junk behind the rows must not matter
      for (int i = 0; i < 2048; ++i) {
        const float v = RB ? round_bf16(emb[i]) : emb[i];
        std::memcpy(want.data() + (static_cast<size_t>(col) * 2048 + i) * 4, &v, 4);
      }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"rows", Role::Input, raw.size(), raw});
    p.bufs.push_back(BufferSpec{"emb", Role::Output, static_cast<size_t>(COLS) * 2048 * 4, {}});
    p.checks = {Check{1, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = static_cast<uint64_t>(COLS) * 2176;
    p.note = strf("cols %u rndbf %u", COLS, RB);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], kStride, 0}, 8, COLS)}; };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[1] = want; };
    return p;
  };
}
