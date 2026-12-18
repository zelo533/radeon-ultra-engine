// moe_down: routed-expert down projection of the 8 selected experts, slot-ordered accumulation (glsl/moe_down.comp).
// CPU reference: y = sum_s w_s * (dequantised down row . dequantised hidden act32) in double, tolerance 2e-5 of the sum of the
// absolute terms; with dbg=1 every sub-block integer sum is compared bit-exactly. Real data (RUE_MODEL + RUE_ORACLE): the
// oracle's swiglu / topk / weights / ffn_moe_out nodes of a layer (positions of acts/short24) drive the kernel; its output is
// also compared with llama.cpp's ffn_moe_out (loose, llama.cpp uses Q8_K activations).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/moe_plan_ref.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t down, ids, wts, hq, hd, hs, y, sh, dbg_i, rin, rout, lo, ctr;
  uint32_t stride, lo_stride, gu_n, shd_n;
};
constexpr uint32_t kRows = 2048, kK = 512;
const int kOraclePos[6] = {0, 1, 2, 3, 7, 23};
}  // namespace

namespace {
void define_down(KernelDef& k, int ft) {   // ft < 0: synthetic shapes, every type; else the real layers of type ft
  k.doc = "routed experts down projection (8 experts of 2048 x 512, LTL i-quants), slot-ordered register accumulation, optional shared-expert add";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 64);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("dbg", 2, {0, 1}, 0);
  k.spec_axis("sh", 3, {0, 1}, 0);
  k.spec_axis("sync", 5, {0, 1}, 0);   // 1: wait for counters 0 (ids), 1 (moe_gu done), 2 (moe_shd done) before reading them; the test presets them past every target
  k.spec_axis("wr", 4, {0, 1}, 0);   // 1: residual write in the epilogue, R' = fma(y + sh, w_s, R) for the 4 streams (needs sh = 1)
  k.spec_axis("sps", 7, {8, 4, 2, 1}, 8);   // slots per wave: 8 = a wave takes all slots of its row pair; 4 / 2 / 1: workgroup of 8 / sps waves (wg = 64 / 128 / 256), one row pair per workgroup
  k.spec_axis("win", 8, {0, 1, 2, 3}, 0);   // 1: window form: every distinct expert decoded once (the plan of moe_gu in `ctr`), terms in shared memory, slot-ordered sums afterwards
  k.spec_axis("rpg", 13, {1, 2, 4}, 1);   // win = 3: row pairs per workgroup, one after the other (grid 1,024 / rpg)
  k.spec_axis("pro", 10, {0, 1}, 0);   // sps < 8, win 0, cols 1, wg 128: the codebook words are requested first and stored behind the weight loads
  k.spec_axis("ko", 15, {0, 1, 2, 3}, 0);   // PROFILING ONLY (wrong results, RUE_IQ_CONTROL=1): knock-outs, see moe_down.comp
  k.spec_axis("cb", 12, {1, 2, 4}, 1);   // sps < 8, win = 0, sync = 0: columns per barrier phase (the terms of cb columns, one barrier, the epilogues shared by the waves)
  k.spec_axis("g", 9, {2, 4, 8}, 4);   // win: distinct experts in flight per wave and group
  k.shader = "moe_down";
  if (ft < 0) k.shader_axis("t", {0, 1, 2, 3, 4, 5, 6, 7}, 1);
  else k.shader_axis("t", {ft}, ft);
  k.shader_axis("tbl", {0, 1, 2, 3, 4, 5}, 1);   // 0 constant data, 1 shared-memory codebook, 2 CONTROL: no look-ups, 3/4: sign mask table (const / LDS codebook), 5 CONTROL: no decoding
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "rowexact", "rowmix"};   // rowexact: every column = column 0; rowmix: column 0 fixed, the others random
  k.valid = [](const Params& v, const Params& s) {
    if (v.get("cb") != 1 && (v.get("win") != 0 || v.get("sps") == 8 || v.get("sync") != 0)) return false;
    if (v.get("win") != 0) {
      if (v.get("cols") > 8 && v.get("win") != 3) return false;   // the plan of moe_gu has room for 64 (column, slot) pairs: the window forms take up to 8 columns
      if (v.get("sync") != 0 || v.get("t") == 6 || v.get("t") == 7 || v.get("wg") < 64) return false;
    } else if (v.get("sps") != 8 && v.get("wg") != 32 * 8 / v.get("sps")) return false;
    if (v.get("win") == 3 && (v.get("cols") < 2 || (v.get("sps") != 8 && v.get("sps") != 2) || (v.get("cols") > 8 && v.get("wg") < 128))) return false;
    if (v.get("win") != 3 && v.get("rpg") != 1) return false;
    if (v.get("win") != 1 && v.get("g") != 4) return false;   // g is a win-only axis
    if (v.get("ko") != 0 && (env_str("RUE_IQ_CONTROL") != "1" || v.get("win") != 0 || v.get("sps") == 8 || v.get("cols") < 2)) return false;   // knock-outs compute wrong numbers: bench only
    if (v.get("pro") == 1 && (v.get("win") != 0 || v.get("sps") == 8 || v.get("cols") != 1 || v.get("wg") != 128 || (v.get("tbl") != 1 && v.get("tbl") != 4))) return false;   // the split copy needs 128 threads and a shared-memory codebook
    if (v.get("wr") == 1 && (v.get("sh") != 1 || s.get("layer", -1) >= 0)) return false;
    if ((v.get("tbl") == 2 || v.get("tbl") == 5) && env_str("RUE_IQ_CONTROL") != "1") return false;   // the no-look-up control computes wrong numbers: bench only
    if (s.get("layer", -1) < 0) return true;
    return iq::type_down(static_cast<int>(s.get("layer"))) == v.get("t") && v.get("cols") <= 6;
  };
  if (ft < 0) k.parity_shapes = {Params{{"nexp", 8}, {"layer", -1}}, Params{{"nexp", 16}, {"layer", -1}}, Params{{"nexp", 40}, {"layer", -1}}};
  else if (have_model() && !oracle_root().empty())
    for (int layer : {8, 20, 33, 5, 0, 2, 35})
      if (iq::type_down(layer) == ft) k.parity_shapes.push_back(Params{{"nexp", 0}, {"layer", layer}});
  if (k.parity_shapes.empty()) k.parity_shapes = {Params{{"nexp", 8}, {"layer", -1}}};
  k.bench_shapes = {Params{{"nexp", 16}, {"layer", -1}}};
  k.generate = [](const GenCtx& c) {
    const int tid = static_cast<int>(c.variant.get("t"));
    const iq::TypeInfo& ti = iq::info(tid);
    const uint32_t cols = c.variant.u32("cols");
    const bool dbg = c.variant.get("dbg") != 0, sh = c.variant.get("sh") != 0, wr = c.variant.get("wr") != 0;
    const int layer = static_cast<int>(c.shape.get("layer", -1));
    const bool adv = c.kind == "adversarial";
    const size_t blocks_per_expert = size_t(kRows) * kK / 256;
    const uint64_t expert_bytes = uint64_t(blocks_per_expert) * ti.block_bytes;
    uint32_t nexp;
    std::vector<uint8_t> gguf;
    std::vector<uint32_t> ids(size_t(cols) * 8);
    std::vector<float> w(size_t(cols) * 8), hidden(size_t(cols) * 8 * kK);
    std::vector<float> oracle_out;   // cols * 2048
    std::string label;
    if (layer < 0) {
      nexp = c.shape.u32("nexp");
      label = strf("synthetic %s, %u experts stored", ti.name, nexp);
      gguf.resize(blocks_per_expert * nexp * ti.block_bytes);
      iq::random_blocks(ti, c.rng, gguf.data(), blocks_per_expert * nexp, adv);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        std::vector<uint32_t> pool(nexp);
        for (uint32_t i = 0; i < nexp; ++i) pool[i] = i;
        for (uint32_t i = 0; i < 8; ++i) {   // 8 distinct experts per column (partial Fisher-Yates)
          uint32_t j = i + c.rng.below(nexp - i);
          std::swap(pool[i], pool[j]);
          ids[cc * 8 + i] = pool[i];
        }
        double sum = 0;
        for (int s = 0; s < 8; ++s) {
          w[cc * 8 + s] = static_cast<float>(c.rng.uniform(0.01, 1.0));
          sum += w[cc * 8 + s];
        }
        for (int s = 0; s < 8; ++s) w[cc * 8 + s] = static_cast<float>(w[cc * 8 + s] / sum);
      }
      for (size_t i = 0; i < hidden.size(); ++i) hidden[i] = static_cast<float>(c.rng.normal() * (adv ? (i % 61 == 0 ? 40.0 : 0.02) : 1.0));
      if (adv)
        for (size_t b = 0; b < hidden.size() / 32; b += 5) std::memset(&hidden[b * 32], 0, 32 * 4);
      if (c.kind == "rowexact" || c.kind == "rowmix") {   // column 0 is a function of the type only
        Rng r0(8000 + tid);
        std::vector<uint32_t> pool(nexp);
        for (uint32_t i = 0; i < nexp; ++i) pool[i] = i;
        double sum = 0;
        for (uint32_t i = 0; i < 8; ++i) {
          std::swap(pool[i], pool[i + r0.below(nexp - i)]);
          ids[i] = pool[i];
          w[i] = static_cast<float>(r0.uniform(0.01, 1.0));
          sum += w[i];
        }
        for (int s = 0; s < 8; ++s) w[s] = static_cast<float>(w[s] / sum);
        for (size_t i = 0; i < 8 * kK; ++i) hidden[i] = static_cast<float>(r0.normal());
        for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) {
          std::copy(ids.begin(), ids.begin() + 8, ids.begin() + cc * 8);
          std::copy(w.begin(), w.begin() + 8, w.begin() + cc * 8);
          std::copy(hidden.begin(), hidden.begin() + 8 * kK, hidden.begin() + size_t(cc) * 8 * kK);
        }
      }
    } else {
      if (!have_model() || oracle_root().empty()) fail("moe_down: real-data case needs RUE_MODEL and RUE_ORACLE");
      OracleSet set(oracle_root() + "/acts/short24");
      const std::string name = strf("blk.%d.ffn_down_exps.weight", layer);
      if (model_file().get(name).type != ti.type) fail("moe_down: %s is not %s", name.c_str(), ti.name);
      std::vector<int> uni;
      oracle_out.resize(size_t(cols) * kRows);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        const int pos = kOraclePos[cc % 6];
        std::vector<int32_t> top = set.load_i32(set.get(pos, strf("ffn_moe_topk-%d", layer)));
        std::vector<float> sw = set.load_f32(set.get(pos, strf("ffn_moe_swiglu-%d", layer)));
        std::vector<float> wn = set.load_f32(set.get(pos, strf("ffn_moe_weights_norm-%d", layer)));
        std::vector<float> mo = set.load_f32(set.get(pos, strf("ffn_moe_out-%d", layer)));
        std::copy(mo.begin(), mo.end(), oracle_out.begin() + size_t(cc) * kRows);
        for (int j = 0; j < 8; ++j) {
          auto it = std::find(uni.begin(), uni.end(), top[j]);
          size_t slot = it == uni.end() ? (uni.push_back(top[j]), uni.size() - 1) : size_t(it - uni.begin());
          ids[cc * 8 + j] = static_cast<uint32_t>(slot);
          w[cc * 8 + j] = wn[j];
        }
        std::copy(sw.begin(), sw.end(), hidden.begin() + size_t(cc) * 8 * kK);
      }
      nexp = static_cast<uint32_t>(uni.size());
      label = strf("real layer %d (%s), %u columns, %u distinct experts", layer, ti.name, cols, nexp);
      for (int u : uni) {
        auto g = iq::real_rows(name, uint64_t(u) * kRows, kRows);
        gguf.insert(gguf.end(), g.begin(), g.end());
      }
    }
    iq::ActCols act = iq::pack_cols(hidden, kK, size_t(cols) * 8);   // 8 * cols columns of 512
    std::vector<float> shv(size_t(cols) * kRows);
    for (auto& v : shv) v = static_cast<float>(c.rng.normal());
    if (layer < 0 && (c.kind == "rowexact" || c.kind == "rowmix")) {
      Rng r1(8500 + tid);
      for (uint32_t i = 0; i < kRows; ++i) shv[i] = static_cast<float>(r1.normal());
      for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) std::copy(shv.begin(), shv.begin() + kRows, shv.begin() + size_t(cc) * kRows);
    }

    Problem p;
    const std::vector<uint8_t> gpu = iq::to_gpu(ti, gguf.data(), gguf.size() / ti.block_bytes);
    p.bufs.push_back(BufferSpec{"down", Role::Weights, gpu.size(), gpu});
    p.bufs.push_back(BufferSpec{"ids", Role::Input, ids.size() * 4, iq::bytes_of(ids)});
    p.bufs.push_back(BufferSpec{"wts", Role::Input, w.size() * 4, iq::bytes_of(w)});
    p.bufs.push_back(BufferSpec{"hq", Role::Input, act.q.size(), iq::bytes_of(act.q)});
    p.bufs.push_back(BufferSpec{"hd", Role::Input, act.d.size() * 4, iq::bytes_of(act.d)});
    p.bufs.push_back(BufferSpec{"hs", Role::Input, act.s.size() * 4, iq::bytes_of(act.s)});
    p.bufs.push_back(BufferSpec{"y", Role::Output, size_t(cols) * kRows * 4, {}});
    p.bufs.push_back(BufferSpec{"sh", Role::Input, sh ? shv.size() * 4 : 16, sh ? iq::bytes_of(shv) : std::vector<uint8_t>{}});
    p.bufs.push_back(BufferSpec{"dbg_i", Role::Output, dbg ? size_t(cols) * 8 * kRows * 16 * 4 : 16, {}});
    // residual write (wr = 1): lo_raw rows (260 floats per column, only [256..259] are read), the streams in and out
    constexpr uint32_t kLoStride = 260;
    std::vector<float> lov(size_t(cols) * kLoStride), rinv(size_t(cols) * 4 * kRows);
    for (auto& v : lov) v = static_cast<float>(c.rng.normal() * 2.0);
    for (auto& v : rinv) v = static_cast<float>(c.rng.normal() * 3.0);
    if (layer < 0 && (c.kind == "rowexact" || c.kind == "rowmix")) {
      Rng r2(8700 + tid);
      for (uint32_t i = 0; i < kLoStride; ++i) lov[i] = static_cast<float>(r2.normal() * 2.0);
      for (uint32_t i = 0; i < 4 * kRows; ++i) rinv[i] = static_cast<float>(r2.normal() * 3.0);
      for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) {
        std::copy(lov.begin(), lov.begin() + kLoStride, lov.begin() + size_t(cc) * kLoStride);
        std::copy(rinv.begin(), rinv.begin() + 4 * kRows, rinv.begin() + size_t(cc) * 4 * kRows);
      }
    }
    p.bufs.push_back(BufferSpec{"lo", Role::Input, wr ? lov.size() * 4 : 16, wr ? iq::bytes_of(lov) : std::vector<uint8_t>{}});
    p.bufs.push_back(BufferSpec{"rin", Role::Input, wr ? rinv.size() * 4 : 16, wr ? iq::bytes_of(rinv) : std::vector<uint8_t>{}});
    p.bufs.push_back(BufferSpec{"rout", Role::Output, wr ? rinv.size() * 4 : 16, {}});
    std::vector<uint32_t> ctr0(256, 0u);   // sync = 1: counters, far beyond every target: the waits pass at once (the blocking path is exercised in the engine)
    if (c.variant.get("win") == 3) {
      const std::vector<uint32_t> pl = ref_window_plan(ids, cols);
      ctr0.assign(512, 0u);
      std::copy(pl.begin(), pl.end(), ctr0.begin());
    } else if (c.variant.get("win") != 0) {  // the window plan moe_gu writes: U, then per distinct expert (canonical order) its id and the masks of the pairs c * 8 + s that selected it
      uint32_t U = 0;
      for (uint32_t i = 0; i < ids.size(); ++i) {
        bool first = true;
        uint32_t m[2] = {0, 0};
        for (uint32_t j = 0; j < ids.size(); ++j) {
          if (ids[j] == ids[i]) m[j >> 5] |= 1u << (j & 31);
          if (j < i && ids[j] == ids[i]) first = false;
        }
        if (!first) continue;
        ctr0[1 + 3 * U] = ids[i];
        ctr0[2 + 3 * U] = m[0];
        ctr0[3 + 3 * U] = m[1];
        ++U;
      }
      ctr0[0] = U;
    } else {
      for (size_t i = 0; i < 16; ++i) ctr0[i] = 0x7FFFFFFFu;
    }
    p.bufs.push_back(BufferSpec{"ctr", Role::Input, ctr0.size() * 4, iq::bytes_of(ctr0)});
    const size_t ybuf = wr ? 11 : 6;   // the buffer that carries the kernel's result
    p.checks = {Check{ybuf, Elem::F32, 1e-30, 0.0}};
    std::vector<uint32_t> distinct;
    for (uint32_t i = 0; i < ids.size(); ++i)
      if (std::find(distinct.begin(), distinct.end(), ids[i]) == distinct.end()) distinct.push_back(ids[i]);
    p.weight_bytes = uint64_t(blocks_per_expert) / 4 * ti.tile_bytes * distinct.size();
    p.note = label + strf(", %zu distinct experts, %.2f MB", distinct.size(), p.weight_bytes / 1e6);
    const uint32_t wgs = c.variant.u32("wg"), sps = c.variant.u32("sps"), rpg = c.variant.u32("rpg");
    const bool win = c.variant.get("win") != 0;
    const uint32_t stride = static_cast<uint32_t>(uint64_t(blocks_per_expert) / 4 * ti.tile_bytes);   // GPU bytes of one expert
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[10], a[11], a[9], a[12], stride, kLoStride, 128u * cols, 128u}, (win ? 1024u / rpg : sps == 8 ? 1024 / (wgs / 32) : 1024u))};
    };
    auto dq = std::make_shared<std::map<uint32_t, std::vector<float>>>();
    auto ref_row = [=](const std::vector<float>& D, uint32_t cc, uint32_t row, double* abs_sum) {   // y[cc][row] in double
      double y = 0, ab = 0;
      for (int s = 0; s < 8; ++s) {
        const std::vector<float>& E = dq->at(ids[cc * 8 + s]);
        double d = 0, a = 0;
        for (uint32_t kk = 0; kk < kK; ++kk) {
          double t = double(E[size_t(row) * kK + kk]) * double(act.deq[(size_t(cc) * 8 + s) * kK + kk]);
          d += t;
          a += std::fabs(t);
        }
        y += double(w[cc * 8 + s]) * d;
        ab += double(w[cc * 8 + s]) * a;
      }
      (void)D;
      *abs_sum = ab;
      return y;
    };
    auto fill_dq = [=]() {
      for (uint32_t e : distinct)
        if (!dq->count(e)) {
          std::vector<float>& v = (*dq)[e];
          v.resize(size_t(kRows) * kK);
          quant::dequantize(ti.type, gguf.data() + size_t(e) * expert_bytes, v.data(), v.size());
        }
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      fill_dq();
      if (wr) {   // R'[c][s][row] = R + (y + sh) * w_s, w_s = 2 sigmoid(lo[256 + s] / 4)
        out.expected[11].resize(size_t(cols) * 4 * kRows * 4);
        out.tol[11].assign(size_t(cols) * 4 * kRows, 0.0);
        float* ro = reinterpret_cast<float*>(out.expected[11].data());
        for (uint32_t cc = 0; cc < cols; ++cc)
          for (uint32_t r = 0; r < kRows; ++r) {
            double ab;
            const double yv = ref_row({}, cc, r, &ab) + double(shv[size_t(cc) * kRows + r]);
            const double ytol = 2e-5 * ab + 1e-7 * std::fabs(shv[size_t(cc) * kRows + r]);
            for (int st = 0; st < 4; ++st) {
              const double wd = 2.0 / (1.0 + std::exp(-double(lov[size_t(cc) * kLoStride + 256 + st]) * 0.25));
              const size_t o = (size_t(cc) * 4 + st) * kRows + r;
              const double rv = double(rinv[o]) + yv * wd;
              ro[o] = static_cast<float>(rv);
              out.tol[11][o] = wd * ytol + 6e-7 * std::fabs(yv * wd) + 1e-6 * std::fabs(rv) * 0.0 + 3e-7 * std::fabs(double(rinv[o]));
            }
          }
        return;
      }
      out.expected[6].resize(size_t(cols) * kRows * 4);
      out.tol[6].assign(size_t(cols) * kRows, 0.0);
      float* y = reinterpret_cast<float*>(out.expected[6].data());
      for (uint32_t cc = 0; cc < cols; ++cc)
        for (uint32_t r = 0; r < kRows; ++r) {
          double ab;
          double v = ref_row({}, cc, r, &ab);
          if (sh) v += double(shv[size_t(cc) * kRows + r]);
          y[size_t(cc) * kRows + r] = static_cast<float>(v);
          out.tol[6][size_t(cc) * kRows + r] = 2e-5 * ab + (sh ? 1e-7 * std::fabs(shv[size_t(cc) * kRows + r]) : 0.0);
        }
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      fill_dq();
      if (dbg) {
        const int32_t* di = reinterpret_cast<const int32_t*>(got[8].data());
        const int8_t* hq = act.q.data() ? reinterpret_cast<const int8_t*>(act.q.data()) : nullptr;
        for (uint32_t cc = 0; cc < cols; ++cc)
          for (int s = 0; s < 8; ++s) {
            const std::vector<float>& E = dq->at(ids[cc * 8 + s]);
            for (uint32_t r = 0; r < kRows; ++r)
              for (uint32_t kb = 0; kb < 16; ++kb) {
                double P = 0;
                for (int i = 0; i < 32; ++i) P += double(E[size_t(r) * kK + kb * 32 + i]) * double(hq[(size_t(cc) * 8 + s) * kK + kb * 32 + i]);
                const double ds = iq::block_dscale(ti, gguf.data() + (size_t(ids[cc * 8 + s]) * blocks_per_expert + (size_t(r) * kK / 256 + kb / 8)) * ti.block_bytes);
                if (ds == 0.0 || !std::isfinite(ds)) continue;
                const long long want = std::llround(P / ds);
                const int32_t g = di[(((size_t(cc) * 8 + s) * kRows) + r) * 16 + kb];
                if (g != want) return strf("column %u slot %d row %u sub-block %u: isum %d, expected %lld", cc, s, r, kb, g, want);
              }
          }
      }
      if (!oracle_out.empty() && !wr) {
        const float* y = reinterpret_cast<const float*>(got[6].data());
        double num = 0, den = 0;
        for (size_t i = 0; i < oracle_out.size(); ++i) {
          num += (double(y[i]) - double(oracle_out[i]) + (sh ? -double(shv[i]) : 0.0)) * (double(y[i]) - double(oracle_out[i]) + (sh ? -double(shv[i]) : 0.0));
          den += double(oracle_out[i]) * double(oracle_out[i]);
        }
        const double rel = std::sqrt(num / den);
        std::fprintf(stderr, "    [moe_down real data] relative RMS difference of the kernel's y vs llama.cpp ffn_moe_out: %.3g\n", rel);
        if (rel > 6e-2) return strf("y differs from llama.cpp's ffn_moe_out by %.3g (relative RMS)", rel);
      }
      if (layer < 0 && (c.kind == "rowexact" || c.kind == "rowmix")) {
        const uint8_t* y = got[ybuf].data();
        const size_t colb = size_t(wr ? 4 : 1) * kRows * 4;   // bytes of one column of the result
        std::vector<uint8_t> w0(y, y + colb);
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc)
            if (std::memcmp(y + size_t(cc) * colb, y, colb) != 0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
        std::string r = iq::golden_compare(strf("moe_down/%d/%s/nexp%u/sh%d/wr%d", tid, c.kind.c_str(), nexp, int(sh), int(wr)), w0);
        if (!r.empty()) return r + strf(" (cols %u)", cols);
      }
      return "";
    };
    return p;
  };
}
}  // namespace

RUE_KERNEL(moe_down) { define_down(k, -1); }
template <int T>
void def_down_real(KernelDef& k) { define_down(k, T); }
static Registrar r_dn_0("moe_down_real_iq3s", def_down_real<0>), r_dn_1("moe_down_real_iq4xs", def_down_real<1>), r_dn_2("moe_down_real_iq3xxs", def_down_real<2>),
    r_dn_3("moe_down_real_iq2s", def_down_real<3>);
