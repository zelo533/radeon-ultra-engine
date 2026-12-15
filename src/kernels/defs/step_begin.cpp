// step_begin: the BF16 embedding row of the token becomes the 4 residual streams (GLSL: glsl/step_begin.comp).
// gather = 0: rows given by the host (step buffer), gather = 1: rows of a BF16 token table selected by u32 token ids.
// Real data: the row of token_embd for the oracle's input token, expected = hc_init (bit-exact).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t emb, tok, R;
  uint32_t emb_stride, pad;
};
constexpr uint32_t kStride = 6272;   // bytes between the rows of two columns in the step buffer (4 KB embedding + 2.2 KB PLE rows)
}  // namespace

RUE_KERNEL(step_begin) {
  k.doc = "token embedding row (BF16) -> 4 residual streams f32, from the step buffer (gather=0) or from a token table (gather=1)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 128);
  k.spec_axis("gather", 1, {0, 1}, 0);
  k.info_axis("cols", {1, 2, 3, 8}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) return v.get("gather") == 0 && v.get("wg") == 128 && v.get("cols") <= 3;
    return true;
  };
  k.parity_shapes = {Params{{"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int p = 0; p < 6; ++p) k.parity_shapes.push_back(Params{{"real", 1}, {"pidx", p}});
  }
  k.bench_shapes = {Params{{"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.variant.u32("cols"), GATHER = c.variant.u32("gather"), wg = c.variant.u32("wg");
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    Rng& rng = c.rng;
    const uint32_t V = 64;
    std::vector<uint8_t> emb(static_cast<size_t>(COLS) * kStride, 0), table(GATHER ? static_cast<size_t>(V) * 4096 : 16, 0);
    std::vector<uint32_t> tok(COLS, 0);
    std::vector<float> want(static_cast<size_t>(COLS) * 8192);
    if (GATHER) {
      rng.fill(table.data(), table.size());   // every row junk first; the columns' rows are written over it
      for (uint32_t col = 0; col < COLS; ++col) {   // distinct tokens
        bool dup;
        do {
          tok[col] = rng.below(V);
          dup = false;
          for (uint32_t o = 0; o < col; ++o) dup = dup || tok[o] == tok[col];
        } while (dup);
      }
    }
    for (uint32_t col = 0; col < COLS; ++col) {
      std::vector<uint8_t> row(4096);
      if (real) {
        const int pos = short24_pos(static_cast<int>(c.shape.get("pidx")) + static_cast<int>(col));
        const OracleSet& o = short24();
        const std::vector<int32_t> id = o.load_i32(o.get(pos, "inp_tokens"));
        const gguf::Tensor& t = model_file().get("token_embd.weight");
        std::memcpy(row.data(), t.data + static_cast<size_t>(id[0]) * 4096, 4096);
        const std::vector<float> hc = node_f32(o, pos, "hc_init");
        for (int s = 0; s < 4; ++s)
          for (int i = 0; i < 2048; ++i) want[static_cast<size_t>(col) * 8192 + s * 2048 + i] = hc[s * 2048 + i];
      } else {
        rng.fill(row.data(), 4096);
        if (col == 0 && c.kind == "adversarial") {
          const uint16_t sp[8] = {0x0000, 0x8000, 0x7F80, 0xFF80, 0x0001, 0x7F7F, 0x3F80, 0xBF80};   // zeros, infinities, tiny, huge, +-1
          for (int i = 0; i < 2048; ++i) std::memcpy(row.data() + 2 * i, &sp[i % 8], 2);
        }
      }
      if (GATHER) {
        std::memcpy(table.data() + static_cast<size_t>(tok[col]) * 4096, row.data(), 4096);
      } else {
        std::memcpy(emb.data() + static_cast<size_t>(col) * kStride, row.data(), 4096);
        rng.fill(emb.data() + static_cast<size_t>(col) * kStride + 4096, kStride - 4096);   // the PLE rows behind the embedding: must not leak in
      }
      if (!real)
        for (int s = 0; s < 4; ++s)
          for (int i = 0; i < 2048; ++i) {
            uint16_t h;
            std::memcpy(&h, row.data() + 2 * i, 2);
            want[static_cast<size_t>(col) * 8192 + s * 2048 + i] = bf16_to_f(h);
          }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"emb", Role::Input, emb.size(), emb});
    p.bufs.push_back(BufferSpec{"tok", Role::Input, 32, [&] { std::vector<uint8_t> b(32, 0); std::memcpy(b.data(), tok.data(), COLS * 4); return b; }()});
    p.bufs.push_back(BufferSpec{"table", Role::Input, table.size(), table});
    p.bufs.push_back(BufferSpec{"R", Role::Output, static_cast<size_t>(COLS) * 8192 * 4, {}});
    p.checks = {Check{3, Elem::U32, 0.0, 0.0}};   // exact words (bf16 -> f32 widening); NaN payloads included
    p.note = strf("cols %u gather %u", COLS, GATHER);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{GATHER ? a[2] : a[0], a[1], a[3], kStride, 0}, (512 + wg - 1) / wg, COLS)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[3] = bytes_of(want); };
    return p;
  };
}
