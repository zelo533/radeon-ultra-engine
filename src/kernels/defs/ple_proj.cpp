// ple_proj: the two BF16 projections of the n-gram module (ple_key 2048 -> 8192, ple_value 2048 -> 2048) applied to the 2048-float
// n-gram embedding, which the kernel decodes from the 16 raw Q8_0 rows (16 x 136 bytes) of the step buffer (GLSL: glsl/ple_proj.comp;
// docs/MODEL.md 4.5). rndbf = 1 rounds the embedding to bf16 like llama.cpp does for a BF16 matmul.
// Real data: weights of block 1, rows of the n-gram table selected by the oracle's 16 row ids (leaf_1) at the position;
// expected = the oracle's two MUL_MAT outputs; the decoded embedding itself is checked bit-exactly against the oracle's ple_embd.
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t wk, wv, rows, key, value;
  uint32_t rows_stride, pad;
};
constexpr uint32_t kStride = 2304;   // bytes between the raw rows of two columns (2176 used)
}  // namespace

RUE_KERNEL(ple_proj) {
  k.doc = "n-gram projections: key = ple_key . emb (8192), value = ple_value . emb (2048), emb decoded from 16 raw Q8_0 rows";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 256);
  k.spec_axis("cols", 1, {1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("rndbf", 2, {0, 1}, 0);
  k.spec_axis("gc", 3, {2, 4}, 4);
  k.spec_axis("pre", 4, {0, 1}, 0);
  k.spec_axis("rr", 5, {1, 2, 4}, 1);   // rows per wave (the wave reads the embedding from LDS once for its rows)   // 1: the embeddings are given decoded (f32, from ple_emb) instead of as raw Q8_0 rows
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) return v.get("wg") == 256 && v.get("gc") == 4 && (v.get("cols") == 1 || v.get("cols") == 3);
    return v.get("gc") == 4 || v.get("cols") > 2;
  };
  k.parity_shapes = {Params{{"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int p = 0; p < 6; ++p) k.parity_shapes.push_back(Params{{"real", 1}, {"pidx", p}});
  }
  k.bench_shapes = {Params{{"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.variant.u32("cols"), RB = c.variant.u32("rndbf"), wg = c.variant.u32("wg"), PRE = c.variant.u32("pre"), RRV = c.variant.u32("rr");
    const bool adv = c.kind == "adversarial";
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<uint8_t> WK, WV, raw(static_cast<size_t>(COLS) * kStride, 0);
    std::vector<std::vector<float>> okey(COLS), oval(COLS);
    std::vector<std::vector<float>> emb(COLS, std::vector<float>(2048));
    if (real) {
      const gguf::Tensor& tk = model_file().get("blk.1.ple_key.weight");
      const gguf::Tensor& tv = model_file().get("blk.1.ple_value.weight");
      WK.assign(tk.data, tk.data + tk.nbytes);
      WV.assign(tv.data, tv.data + tv.nbytes);
      const gguf::Tensor& tn = ngram_file().get("per_layer_token_embd.weight");
      for (uint32_t col = 0; col < COLS; ++col) {
        const int pos = short24_pos(static_cast<int>(c.shape.get("pidx")) + static_cast<int>(col));
        const OracleSet& o = short24();
        const std::vector<int32_t> ids = o.load_i32(o.get(pos, "leaf_1"));
        for (int h = 0; h < 16; ++h) std::memcpy(raw.data() + static_cast<size_t>(col) * kStride + h * 136, tn.data + static_cast<size_t>(ids[h]) * 136, 136);
        for (int h = 0; h < 16; ++h) quant::dequantize(gguf::Type::Q8_0, raw.data() + static_cast<size_t>(col) * kStride + h * 136, emb[col].data() + h * 128, 128);
        const std::vector<float> oe = node_f32(o, pos, "ple_embd");
        if (std::memcmp(oe.data(), emb[col].data(), 2048 * 4) != 0) fail("ple_proj real: decoded n-gram rows differ from the oracle's ple_embd at position %d", pos);
        const OracleNode* mk = find_by_src(o, pos, "MUL_MAT", "blk.1.ple_key.weight");
        const OracleNode* mv = find_by_src(o, pos, "MUL_MAT", "blk.1.ple_value.weight");
        if (!mk || !mv) fail("oracle: no ple MUL_MAT nodes at position %d", pos);
        okey[col] = o.load_f32(*mk);
        oval[col] = o.load_f32(*mv);
      }
    } else {
      WK = random_bf16(wr, 8192u * 2048u, adv ? 3.0 : 0.03);
      WV = random_bf16(wr, 2048u * 2048u, adv ? 3.0 : 0.03);
      for (uint32_t col = 0; col < COLS; ++col) {
        Rng cr(mix64(base ^ (0x1000u + col)));
        std::vector<uint8_t> r = random_q8(cr, 16, 128, adv);
        std::memcpy(raw.data() + static_cast<size_t>(col) * kStride, r.data(), 2176);

        for (int h = 0; h < 16; ++h) quant::dequantize(gguf::Type::Q8_0, raw.data() + static_cast<size_t>(col) * kStride + h * 136, emb[col].data() + h * 128, 128);
        cr.fill(raw.data() + static_cast<size_t>(col) * kStride + 2176, kStride - 2176);   // junk behind the rows must not matter
      }
    }
    std::vector<std::vector<double>> wk(COLS, std::vector<double>(8192)), tk(COLS, std::vector<double>(8192)), wvv(COLS, std::vector<double>(2048)), tv(COLS, std::vector<double>(2048));
    for (uint32_t col = 0; col < COLS; ++col) {
      std::vector<float> e(emb[col]);
      if (RB)
        for (auto& v : e) v = round_bf16(v);
      auto dot = [&](const std::vector<uint8_t>& W, uint32_t r, double& y, double& t) {
        double s = 0, as = 0;
        for (int i = 0; i < 2048; ++i) {
          uint16_t h;
          std::memcpy(&h, W.data() + (static_cast<size_t>(r) * 2048 + i) * 2, 2);
          const double x = static_cast<double>(bf16_to_f(h)) * e[i];
          s += x;
          as += std::fabs(x);
        }
        y = s;
        t = 2e-5 * as + (real ? (RB ? 2e-5 : 6e-3) * as : 0.0) + 1e-30;
      };
      for (uint32_t r = 0; r < 8192; ++r) {
        dot(WK, r, wk[col][r], tk[col][r]);
        if (real) wk[col][r] = okey[col][r];
      }
      for (uint32_t r = 0; r < 2048; ++r) {
        dot(WV, r, wvv[col][r], tv[col][r]);
        if (real) wvv[col][r] = oval[col][r];
      }
    }
    if (PRE) {   // the decoded embeddings (rounded to bf16 when rndbf, as ple_emb does), column stride 8 KB
      raw.assign(static_cast<size_t>(COLS) * 8192, 0);
      for (uint32_t col = 0; col < COLS; ++col)
        for (int i = 0; i < 2048; ++i) {
          const float v = RB ? round_bf16(emb[col][i]) : emb[col][i];
          std::memcpy(raw.data() + static_cast<size_t>(col) * 8192 + i * 4, &v, 4);
        }
    }
    Problem p;
    BufferSpec b0, b1;
    b0.name = "wk"; b0.role = Role::Weights; b0.bytes = WK.size(); b0.init = WK;
    b1.name = "wv"; b1.role = Role::Weights; b1.bytes = WV.size(); b1.init = WV;
    p.bufs.push_back(std::move(b0));
    p.bufs.push_back(std::move(b1));
    p.bufs.push_back(BufferSpec{"rows", Role::Input, raw.size(), raw});
    p.bufs.push_back(BufferSpec{"key", Role::Output, static_cast<size_t>(COLS) * 8192 * 4, {}});
    p.bufs.push_back(BufferSpec{"value", Role::Output, static_cast<size_t>(COLS) * 2048 * 4, {}});
    p.checks = {Check{3, Elem::F32, 1e-30, 0.0}, Check{4, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = WK.size() + WV.size();
    p.note = strf("%s cols %u rndbf %u pre %u", real ? "real" : "synthetic", COLS, RB, PRE);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], PRE ? 8192u : kStride, 0}, 10240 / ((wg / 32) * RRV))};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[3].resize(static_cast<size_t>(COLS) * 8192 * 4);
      out.expected[4].resize(static_cast<size_t>(COLS) * 2048 * 4);
      out.tol[3].assign(static_cast<size_t>(COLS) * 8192, 0.0);
      out.tol[4].assign(static_cast<size_t>(COLS) * 2048, 0.0);
      for (uint32_t col = 0; col < COLS; ++col) {
        for (uint32_t r = 0; r < 8192; ++r) {
          put_f(out.expected[3], static_cast<size_t>(col) * 8192 + r, static_cast<float>(wk[col][r]));
          out.tol[3][static_cast<size_t>(col) * 8192 + r] = tk[col][r];
        }
        for (uint32_t r = 0; r < 2048; ++r) {
          put_f(out.expected[4], static_cast<size_t>(col) * 2048 + r, static_cast<float>(wvv[col][r]));
          out.tol[4][static_cast<size_t>(col) * 2048 + r] = tv[col][r];
        }
      }
    };
    const std::string key = strf("ple_proj %s %s rb%u wg%u pre%u", c.shape.str().c_str(), c.kind.c_str(), RB, wg, PRE);   // (rr does not enter the key: the columns of every rr are cross-checked against each other)
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0, mr = 0;
        for (uint32_t col = 0; col < COLS; ++col) {
          for (uint32_t r = 0; r < 8192; ++r) {
            const double g = get_f(got[3], static_cast<size_t>(col) * 8192 + r), e = wk[col][r];
            me = std::max(me, std::fabs(g - e)); mv = std::max(mv, std::fabs(e)); mr = std::max(mr, std::fabs(g - e) / tk[col][r] * 2e-5);
          }
          for (uint32_t r = 0; r < 2048; ++r) {
            const double g = get_f(got[4], static_cast<size_t>(col) * 2048 + r), e = wvv[col][r];
            me = std::max(me, std::fabs(g - e)); mv = std::max(mv, std::fabs(e));
          }
        }
        report_oracle("ple_proj", strf("rndbf%u %s", RB, c.shape.str().c_str()), me, mv, mr);
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) {
        cols[col].assign(got[3].begin() + static_cast<size_t>(col) * 8192 * 4, got[3].begin() + static_cast<size_t>(col + 1) * 8192 * 4);
        cols[col].insert(cols[col].end(), got[4].begin() + static_cast<size_t>(col) * 2048 * 4, got[4].begin() + static_cast<size_t>(col + 1) * 2048 * 4);
      }
      return cross_cols_check(key, cols);
    };
    return p;
  };
}
