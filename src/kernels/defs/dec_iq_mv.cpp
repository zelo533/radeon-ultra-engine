// dec_iq_mv: dense single-matrix mat-vec for i-quant weights (default IQ4_XS) in LTL, act32 activations, COLS columns, plain or
// ring-slot output (glsl/dec_iq_mv.comp). CPU reference: double precision from quant::dequantize and the dequantised act32
// columns, tolerance 2e-5 of the sum of |terms|. Real data (RUE_MODEL, RUE_ORACLE): the first rows of attn_qkv_gate of layer 0 and
// attn_q of layer 3 against the layer input hc_mixed of the oracle dump, also compared with llama.cpp's own projection node.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t w, xq, xd, xs, y, R, Rout, lo;   // R, Rout, lo: the residual write-back epilogue (spec EPI = 1) only
  uint32_t rows, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs, pad;
};
}  // namespace

namespace {
void define_mv(KernelDef& k, uint32_t kk) {   // kk = 2048 or 4096: the K of the shapes (the tiles-per-row spec constant is fixed per registration)
  k.shader = "dec_iq_mv";
  k.doc = "dense mat-vec for i-quant matrices in LTL (IQ4_XS attn_qkv_gate / attn_q / ssm_out / attn_output), COLS columns, plain or ring-slot output";
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.spec_axis("cols", 1, {1, 2, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("rw", 2, {1, 2, 4}, 1);
  k.spec_axis("tpr", 3, {kk / 1024}, kk / 1024);
  k.spec_axis("epi", 4, {0, 1}, 0);   // 1: residual write-back epilogue instead of the row store (rows = 2048, no ring); buffers rin / lo / rout
  k.shader_axis("t", {0, 1, 2, 3, 4, 5}, 1);
  k.shader_axis("tbl", {0, 1, 2, 3, 4, 5}, 1);   // 0 constant data, 1 shared-memory codebook, 2 CONTROL: no look-ups, 3/4: sign mask table (const / LDS codebook), 5 CONTROL: no decoding
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "rowexact", "rowmix"};   // rowexact: every column = column 0; rowmix: column 0 fixed, the others random
  k.valid = [](const Params& v, const Params& s) {
    if ((v.get("tbl") == 2 || v.get("tbl") == 5) && env_str("RUE_IQ_CONTROL") != "1") return false;   // the no-look-up control computes wrong numbers: bench only
    if (s.get("ring") != 0 && v.get("cols") > s.get("ring")) return false;   // columns would overwrite each other's ring slot
    if (s.get("k") / 1024 != v.get("tpr") || s.get("k") % 1024 != 0) return false;
    if (v.get("epi") == 1 && (s.get("rows") != 2048 || s.get("ring") != 0 || s.get("layer", -1) >= 0 || v.get("t") != 1)) return false;
    if (s.get("layer", -1) >= 0 && v.get("t") != 1) return false;
    return s.get("layer", -1) < 0 || v.get("cols") <= 6;
  };
  if (kk == 2048)
    k.parity_shapes = {Params{{"rows", 1}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", -1}},
                       Params{{"rows", 37}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", -1}},
                       Params{{"rows", 64}, {"k", 2048}, {"ring", 5}, {"pos", 3}, {"layer", -1}},
                       Params{{"rows", 2048}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", -1}}};
  else
    k.parity_shapes = {Params{{"rows", 100}, {"k", 4096}, {"ring", 0}, {"pos", 0}, {"layer", -1}},
                       Params{{"rows", 1024}, {"k", 4096}, {"ring", 0}, {"pos", 0}, {"layer", -1}},
                       Params{{"rows", 2048}, {"k", 4096}, {"ring", 0}, {"pos", 0}, {"layer", -1}}};
  if (kk == 2048 && have_model() && !oracle_root().empty()) {
    k.parity_shapes.push_back(Params{{"rows", 512}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", 0}});   // attn_qkv_gate of layer 0
    k.parity_shapes.push_back(Params{{"rows", 512}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", 3}});   // attn_q of layer 3
  }
  if (kk == 2048)
    k.bench_shapes = {Params{{"rows", 12288}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", -1}},
                      Params{{"rows", 8192}, {"k", 2048}, {"ring", 0}, {"pos", 0}, {"layer", -1}}};
  else
    k.bench_shapes = {Params{{"rows", 2048}, {"k", 4096}, {"ring", 0}, {"pos", 0}, {"layer", -1}}};
  k.generate = [](const GenCtx& c) {
    const int tid = static_cast<int>(c.variant.get("t"));
    const iq::TypeInfo& ti = iq::info(tid);
    const uint32_t rows = c.shape.u32("rows"), K = c.shape.u32("k"), cols = c.variant.u32("cols");
    const uint32_t ring = c.shape.u32("ring"), pos = c.shape.u32("pos");
    const int layer = static_cast<int>(c.shape.get("layer", -1));
    const uint32_t epi = c.variant.u32("epi");
    const bool adv = c.kind == "adversarial" && epi == 0;   // extreme data would overflow the residual update
    const size_t nblocks = size_t(rows) * K / 256;
    auto gguf = std::make_shared<std::vector<uint8_t>>(nblocks * ti.block_bytes);
    std::vector<float> x(size_t(cols) * K);
    std::vector<float> oracle;   // llama.cpp's projection of column 0 (rows floats), real data only
    std::string label = strf("synthetic %s %u x %u", ti.name, rows, K);
    if (nblocks % 4) fail("dec_iq_mv: %u rows of %u is not a whole number of tiles", rows, K);
    if (layer < 0) {
      iq::random_blocks(ti, c.rng, gguf->data(), nblocks, adv);
      for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(c.rng.normal() * (adv ? (i % 53 == 0 ? 20.0 : 0.03) : 1.0));
      if (c.kind == "rowexact" || c.kind == "rowmix") {
        Rng r0(9000 + tid);
        for (uint32_t i = 0; i < K; ++i) x[i] = static_cast<float>(r0.normal());
        for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) std::copy(x.begin(), x.begin() + K, x.begin() + size_t(cc) * K);
      }
    } else {
      OracleSet set(oracle_root() + "/acts/short24");
      const std::string name = layer == 0 ? "blk.0.attn_qkv_gate.weight" : "blk.3.attn_q.weight";
      if (model_file().get(name).type != ti.type) fail("dec_iq_mv: %s is not %s", name.c_str(), ti.name);
      *gguf = iq::real_rows(name, 0, rows);
      static const int kPos[6] = {0, 1, 2, 3, 7, 23};
      for (uint32_t cc = 0; cc < cols; ++cc) {
        std::vector<float> m = set.load_f32(set.get(kPos[cc % 6], strf("hc_mixed-%d", layer), 0));
        std::copy(m.begin(), m.end(), x.begin() + size_t(cc) * K);
      }
      std::vector<float> o = set.load_f32(set.get(kPos[0], layer == 0 ? "linear_attn_qkvz-0" : "Qcur_full-3"));
      oracle.assign(o.begin(), o.begin() + rows);
      label = strf("real %s first %u rows, %u columns", name.c_str(), rows, cols);
    }
    iq::ActCols act = iq::pack_cols(x, K, cols);
    Problem p;
    const std::vector<uint8_t> gpu = iq::to_gpu(ti, gguf->data(), nblocks);
    p.bufs.push_back(BufferSpec{"w", Role::Weights, gpu.size(), gpu});
    p.bufs.push_back(BufferSpec{"xq", Role::Input, act.q.size(), iq::bytes_of(act.q)});
    p.bufs.push_back(BufferSpec{"xd", Role::Input, act.d.size() * 4, iq::bytes_of(act.d)});
    p.bufs.push_back(BufferSpec{"xs", Role::Input, act.s.size() * 4, iq::bytes_of(act.s)});
    const uint32_t ystride = (rows * 4 + 15) / 16 * 16;
    const uint32_t slots = ring ? ring : cols;
    p.bufs.push_back(BufferSpec{"y", Role::Output, size_t(ystride) * slots, {}});
    p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
    // epi: y is not stored; rin [cols][4][2048], lo [cols][260], rout [cols][4][2048] are buffers 5, 6, 7 (the column that duplicates column 0 repeats rin and lo too)
    auto rin = std::make_shared<std::vector<float>>(), lo = std::make_shared<std::vector<float>>();
    if (epi) {
      p.bufs.back().bytes = 16;
      rin->resize(size_t(cols) * 8192);
      lo->resize(size_t(cols) * 260);
      Rng re(4242 + cols);
      for (float& f : *rin) f = static_cast<float>(re.normal() * 1.5);
      for (float& f : *lo) f = static_cast<float>(re.normal() * 4.0);
      if (c.kind == "rowexact")
        for (uint32_t cc = 1; cc < cols; ++cc) {
          std::copy(rin->begin(), rin->begin() + 8192, rin->begin() + size_t(cc) * 8192);
          std::copy(lo->begin(), lo->begin() + 260, lo->begin() + size_t(cc) * 260);
        }
      BufferSpec brin{"rin", Role::Input, rin->size() * 4, iq::bytes_of(*rin)}, blo{"lo", Role::Input, lo->size() * 4, iq::bytes_of(*lo)};
      p.bufs.push_back(std::move(brin));
      p.bufs.push_back(std::move(blo));
      p.bufs.push_back(BufferSpec{"rout", Role::Output, size_t(cols) * 8192 * 4, {}});
      p.checks = {Check{7, Elem::F32, 1e-30, 0.0}};
    }
    p.weight_bytes = gpu.size();
    p.note = label;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      const uint32_t rpg = c.variant.u32("wg") / 32 * c.variant.u32("rw");
      PC pc{a[0], a[1], a[2], a[3], a[4], 0, 0, 0, rows, pos, ring, ystride, K, K / 8, K / 4, 0};
      if (epi) { pc.R = a[5]; pc.lo = a[6]; pc.Rout = a[7]; pc.ystride = 260 * 4; }
      return std::vector<Launch>{Launch::make(pc, (rows + rpg - 1) / rpg)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<float> dq(size_t(rows) * K);
      quant::dequantize(ti.type, gguf->data(), dq.data(), dq.size());
      if (epi) {   // rout = rin + y * w, y the double dot product (tolerance 2e-5 of the sum of |terms|, times w) and w = 2 sigmoid(lo / 4)
        out.expected[7].assign(size_t(cols) * 8192 * 4, 0);
        out.tol[7].assign(size_t(cols) * 8192, 0.0);
        float* ro = reinterpret_cast<float*>(out.expected[7].data());
        for (uint32_t cc = 0; cc < cols; ++cc)
          for (uint32_t r = 0; r < rows; ++r) {
            double s = 0, ab = 0;
            for (uint32_t i = 0; i < K; ++i) {
              const double t = double(dq[size_t(r) * K + i]) * double(act.deq[size_t(cc) * K + i]);
              s += t;
              ab += std::fabs(t);
            }
            for (int st = 0; st < 4; ++st) {
              const double w = 2.0 / (1.0 + std::exp(-double((*lo)[cc * 260 + 256 + st]) * 0.25));
              const size_t e = (size_t(cc) * 4 + st) * 2048 + r;
              ro[e] = static_cast<float>(double((*rin)[e]) + s * w);
              out.tol[7][e] = 2e-5 * ab * w + 5e-6 * (std::fabs(double((*rin)[e])) + std::fabs(s) * w) + 1e-30;
            }
          }
        return;
      }
      out.expected[4].assign(size_t(ystride) * slots, 0);
      out.tol[4].assign(size_t(ystride) / 4 * slots, 0.0);
      std::vector<bool> written(slots, false);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        const uint32_t slot = ring ? (pos + cc) % ring : cc;
        float* y = reinterpret_cast<float*>(out.expected[4].data()) + size_t(slot) * (ystride / 4);
        for (uint32_t r = 0; r < rows; ++r) {
          double s = 0, ab = 0;
          for (uint32_t i = 0; i < K; ++i) {
            double t = double(dq[size_t(r) * K + i]) * double(act.deq[size_t(cc) * K + i]);
            s += t;
            ab += std::fabs(t);
          }
          y[r] = static_cast<float>(s);
          out.tol[4][size_t(slot) * (ystride / 4) + r] = 2e-5 * ab;
        }
        written[slot] = true;
      }
      // slots a column did not write stay poisoned: expected = poison pattern
      for (uint32_t s = 0; s < slots; ++s)
        if (!written[s]) std::memset(out.expected[4].data() + size_t(s) * ystride, 0xCD, ystride);
      for (uint32_t s = 0; s < slots; ++s)
        for (uint32_t r = rows; r < ystride / 4; ++r)
          std::memset(out.expected[4].data() + size_t(s) * ystride + size_t(r) * 4, 0xCD, 4);
    };
    if (epi && c.kind == "rowexact") {
      p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
        for (uint32_t cc = 1; cc < cols; ++cc)
          if (std::memcmp(got[7].data() + size_t(cc) * 8192 * 4, got[7].data(), 8192 * 4) != 0) return strf("row-exact: epilogue column %u differs from column 0 although the inputs are identical", cc);
        return "";
      };
    } else if (epi) {
    } else if (layer < 0 && (c.kind == "rowexact" || c.kind == "rowmix")) {
      p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
        // the words of the row outputs of column 0 (slot of column 0) must be the same in every variant of this process
        const uint32_t slot0 = ring ? pos % ring : 0;
        const uint8_t* y0 = got[4].data() + size_t(slot0) * ystride;
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc) {
            const uint32_t sl = ring ? (pos + cc) % ring : cc;
            if (std::memcmp(got[4].data() + size_t(sl) * ystride, y0, rows * 4) != 0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
          }
        std::string r = iq::golden_compare(strf("dec_iq_mv/%d/%s/%ux%u", tid, c.kind.c_str(), rows, K), std::vector<uint8_t>(y0, y0 + rows * 4));
        return r.empty() ? r : r + strf(" (cols %u)", cols);
      };
    }
    if (!oracle.empty()) {
      p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
        const float* y = reinterpret_cast<const float*>(got[4].data());
        const uint32_t slot = ring ? pos % ring : 0;
        double num = 0, den = 0;
        for (uint32_t r = 0; r < rows; ++r) {
          const double d = double(y[size_t(slot) * (ystride / 4) + r]) - double(oracle[r]);
          num += d * d;
          den += double(oracle[r]) * double(oracle[r]);
        }
        const double rel = std::sqrt(num / den);
        std::fprintf(stderr, "    [dec_iq_mv real data] relative RMS difference vs llama.cpp %s: %.3g\n", label.c_str(), rel);
        return rel > 6e-2 ? strf("differs from llama.cpp's projection by %.3g (relative RMS)", rel) : "";
      };
    }
    return p;
  };
}
}  // namespace

RUE_KERNEL(dec_iq_mv) { define_mv(k, 2048); }
static void def_mv4096(KernelDef& k) { define_mv(k, 4096); }
static Registrar r_mv4096("dec_iq_mv_k4096", def_mv4096);
