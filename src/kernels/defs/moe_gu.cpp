// moe_gu: routed-expert gate/up + SwiGLU + act32 for the 8 selected experts of a layer, redundant top-8 in the prologue
// (glsl/moe_gu.comp). CPU reference: top-8 of the logits (ties to the lowest index), softmax weights, and in `validate` the
// hidden activations in double from the CPU decoder quant::dequantize and the dequantised act32 input; with dbg=1 also every
// sub-block integer sum (exact) and the float gate/up sums. Real data (RUE_MODEL + RUE_ORACLE): real expert tensors of the
// layer, the real router logits and FFN input of the oracle dump acts/short24, compared with the CPU reference (tight) and with
// llama.cpp's own ffn_moe_swiglu / topk / weights nodes (loose: llama.cpp quantises activations to Q8_K).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/moe_plan_ref.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t gate, up, xq, xd, xs, logits, ids, wts, hq, hd, hs, dbg_i, dbg_f, ctr;
  uint32_t stride, pad;
};

constexpr uint32_t kRows = 512, kK = 2048;
const int kOraclePos[6] = {0, 1, 2, 3, 7, 23};

// Everything the CPU side needs to know about one generated problem.
struct Case {
  const iq::TypeInfo* ti;
  uint32_t cols, nexp;
  bool dbg;
  std::vector<uint8_t> gate_gguf, up_gguf;        // nexp experts, GGUF layout
  std::vector<float> xdeq;                        // dequantised act32 of x, cols * 2048
  std::vector<float> logits;                      // cols * 256 (after remapping for real data)
  std::vector<int> oracle_ids;                    // real data: oracle top-8 (original ids), cols * 8
  std::vector<float> oracle_swiglu;               // real data: cols * 8 * 512 in the oracle's slot order
  std::vector<float> oracle_w;                    // real data: cols * 8
  std::string label;
};

// top-8 of 256 logits, ties to the lowest index; weights = softmax over the 8 selected
void ref_route(const float* lg, uint32_t ids[8], float w[8]) {
  std::vector<uint32_t> idx(256);
  std::iota(idx.begin(), idx.end(), 0u);
  std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
  double e[8], sum = 0;
  for (int j = 0; j < 8; ++j) {
    ids[j] = idx[j];
    e[j] = std::exp(static_cast<double>(lg[idx[j]]) - static_cast<double>(lg[idx[0]]));
    sum += e[j];
  }
  for (int j = 0; j < 8; ++j) w[j] = static_cast<float>(e[j] / sum);
}

double silu(double g) { return g / (1.0 + std::exp(-g)); }
}  // namespace

namespace {
void define_gu(KernelDef& k, int ft) {   // ft < 0: synthetic shapes, every type; else the real layers of type ft
  k.doc = "routed experts gate/up (8 experts of 512 x 2048, LTL i-quants) + SwiGLU + act32, with the redundant top-8 router prologue";
  k.spec_axis("wg", 0, {64, 128, 256, 512, 1024}, ft == 6 ? 256 : 128);   // 32 / (wg / 32) hidden rows per wave; needs wg / 32 >= cols
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("dbg", 2, {0, 1}, 0);
  k.spec_axis("sync", 5, {0, 1}, 0);   // 1: signal the published ids (counter 0) and the end of every workgroup (counter 1) to a consumer in the same stage
  k.spec_axis("dec1", 6, {0, 1}, 0);   // cols > 1: decode every tile once, dot it with every column that selected the expert (dec_iq.glsl iq_decode / iq_dotdec)
  k.spec_axis("actl", 4, {0, 1, 2}, 0);   // cols > 1, pipe = 1: the act32 of all (1) or of the matching (2) columns staged in shared memory once per workgroup
  k.spec_axis("plan", 9, {0, 1}, 0);   // cols > 1: the routing comes from a plan computed beforehand (moe_plan: the buffer ctr is an INPUT here, computed by the CPU reference), ids / wts are not written
  k.spec_axis("late", 7, {0, 1}, 0);   // cols > 1: codebook copy to shared memory after the plan, only in the workgroups that decode
  k.spec_axis("pro", 8, {0, 1}, 0);   // cols 1, pipe 1, wg 128, shared-memory codebook: the codebook words are requested first and stored behind the first weight loads
  k.spec_axis("ko", 15, {0, 1, 2, 4, 8, 16, 15, 31}, 0);   // PROFILING ONLY (wrong results, RUE_IQ_CONTROL=1): knock-outs of the per-column work, see moe_gu.comp
  k.spec_axis("pipe", 3, {0, 1}, ft == 6 ? 0 : 1);   // 1: software-pipelined loop over the hidden rows of a wave (fewer VGPRs, more waves resident)
  k.shader = "moe_gu";
  if (ft < 0) k.shader_axis("t", {0, 1, 2, 3, 4, 5, 6, 7}, 0);
  else k.shader_axis("t", {ft}, ft);
  if (ft == 6) k.shader_axis("tbl", {0, 1, 2, 3, 4, 5}, 0);
  else k.shader_axis("tbl", {0, 1, 2, 3, 4, 5, 6}, 4);   // 0 constant data, 1 shared-memory codebook, 2 CONTROL: no look-ups, 3/4: sign mask table (const / LDS codebook), 5 CONTROL: no decoding, 6: shared-memory codebook, signs of 8 weights at a time (dec1 = 1)
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "rowexact", "rowmix"};   // rowexact: every column = column 0; rowmix: column 0 fixed, the others random
  k.valid = [](const Params& v, const Params& s) {
    // constant-data codebooks inside the non-unrolled loop of pipe=1 are copied to scratch (200x slower): only shared-memory codebooks or the controls
    if (v.get("pipe") == 1 && v.get("tbl") != 1 && v.get("tbl") != 4 && v.get("tbl") != 2 && v.get("tbl") != 5 && v.get("tbl") != 6) return false;
    if (v.get("tbl") == 6 && (v.get("dec1") != 1 || v.get("t") == 1 || v.get("t") == 6 || v.get("t") == 7)) return false;
    if (v.get("pipe") == 1 && v.get("t") == 6) return false;
    if (v.get("late") == 1 && v.get("cols") == 1) return false;
    if (v.get("ko") != 0 && (env_str("RUE_IQ_CONTROL") != "1" || v.get("pipe") != 1 || v.get("cols") < 2)) return false;   // knock-outs compute wrong numbers: bench only
    if (v.get("pro") == 1 && (v.get("cols") != 1 || v.get("pipe") != 1 || v.get("wg") != 128 || (v.get("tbl") != 1 && v.get("tbl") != 4))) return false;   // the split copy needs 128 threads and a shared-memory codebook
    if (v.get("plan") == 1 && (v.get("cols") == 1 || v.get("sync") != 0)) return false;
    if (v.get("dec1") == 1 && (v.get("t") == 6 || v.get("t") == 7 || v.get("cols") == 1)) return false;   // no decode/dot split for IQ1_M and the control type
    if (v.get("actl") != 0 && (v.get("pipe") != 1 || v.get("cols") == 1)) return false;
    if (v.get("wg") / 32 < v.get("cols")) return false;           // one wave per column in the plan / epilogue (a violation would read an uninitialised plan: out-of-range addresses)
    if (v.get("pipe") == 0 && v.get("wg") < 256) return false;   // 16 hidden rows per wave fully unrolled: register explosion
    if ((v.get("tbl") == 2 || v.get("tbl") == 5) && env_str("RUE_IQ_CONTROL") != "1") return false;   // the no-look-up control computes wrong numbers: bench only
    if (s.get("layer", -1) < 0) return true;
    return iq::type_gate_up(static_cast<int>(s.get("layer"))) == v.get("t") && v.get("cols") <= 6;
  };
  if (ft < 0)
    k.parity_shapes = {Params{{"nexp", 8}, {"layer", -1}, {"pos", 0}}, Params{{"nexp", 16}, {"layer", -1}, {"pos", 0}},
                       Params{{"nexp", 40}, {"layer", -1}, {"pos", 0}}};
  else if (have_model() && !oracle_root().empty())
    for (int layer : {5, 6, 8, 11, 4, 22, 0, 2, 3, 1})
      if (iq::type_gate_up(layer) == ft) k.parity_shapes.push_back(Params{{"nexp", 0}, {"layer", layer}, {"pos", 23}});
  if (k.parity_shapes.empty()) k.parity_shapes = {Params{{"nexp", 8}, {"layer", -1}, {"pos", 0}}};
  k.bench_shapes = {Params{{"nexp", 16}, {"layer", -1}, {"pos", 0}}};
  k.generate = [](const GenCtx& c) {
    auto cs = std::make_shared<Case>();
    const int tid = static_cast<int>(c.variant.get("t"));
    const iq::TypeInfo& ti = iq::info(tid);
    cs->ti = &ti;
    const uint32_t cols = c.variant.u32("cols");
    cs->cols = cols;
    cs->dbg = c.variant.get("dbg") != 0;
    const int layer = static_cast<int>(c.shape.get("layer", -1));
    const bool adv = c.kind == "adversarial";
    const size_t blocks_per_expert = size_t(kRows) * kK / 256;
    std::vector<float> x(size_t(cols) * kK);

    if (layer < 0) {
      cs->nexp = c.shape.u32("nexp");
      cs->label = strf("synthetic %s, %u experts stored", ti.name, cs->nexp);
      cs->gate_gguf.resize(blocks_per_expert * cs->nexp * ti.block_bytes);
      cs->up_gguf.resize(cs->gate_gguf.size());
      iq::random_blocks(ti, c.rng, cs->gate_gguf.data(), blocks_per_expert * cs->nexp, adv);
      iq::random_blocks(ti, c.rng, cs->up_gguf.data(), blocks_per_expert * cs->nexp, adv);
      for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(c.rng.normal() * (adv ? (i % 97 == 0 ? 30.0 : 0.05) : 1.0));
      if (adv)
        for (uint32_t cc = 0; cc < cols; ++cc) std::memset(&x[size_t(cc) * kK + 64], 0, 32 * 4);   // a zero act32 block
      cs->logits.assign(size_t(cols) * 256, -100.0f);
      for (uint32_t cc = 0; cc < cols; ++cc)
        for (uint32_t e = 0; e < cs->nexp; ++e) {
          float v = static_cast<float>(c.rng.normal() * 2.0);
          if (adv) v = static_cast<float>(c.rng.below(4));   // ties everywhere: lowest index must win
          cs->logits[size_t(cc) * 256 + e] = v;
        }
      if (c.kind == "rowexact" || c.kind == "rowmix") {   // column 0 is a function of the type only (not of COLS, nexp, wg, ...)
        Rng r0(7000 + tid);
        for (uint32_t i = 0; i < kK; ++i) x[i] = static_cast<float>(r0.normal());
        for (uint32_t e = 0; e < cs->nexp; ++e) cs->logits[e] = static_cast<float>(r0.normal() * 2.0);
        for (uint32_t cc = 1; cc < cols && c.kind == "rowexact"; ++cc) {
          std::copy(x.begin(), x.begin() + kK, x.begin() + size_t(cc) * kK);
          std::copy(cs->logits.begin(), cs->logits.begin() + 256, cs->logits.begin() + size_t(cc) * 256);
        }
      }
    } else {
      if (!have_model() || oracle_root().empty()) fail("moe_gu: real-data case needs RUE_MODEL and RUE_ORACLE");
      OracleSet set(oracle_root() + "/acts/short24");
      const std::string gname = strf("blk.%d.ffn_gate_exps.weight", layer), uname = strf("blk.%d.ffn_up_exps.weight", layer);
      const gguf::Tensor& tg = model_file().get(gname);
      if (tg.type != ti.type) fail("moe_gu: %s has type %s, the variant is %s", gname.c_str(), gguf::type_name(tg.type), ti.name);
      // the experts the columns select: store only those (slots 0..U-1) and remap the logits so that the kernel's own routing picks them
      std::vector<int> uni;
      cs->logits.assign(size_t(cols) * 256, -1000.0f);
      cs->oracle_ids.resize(size_t(cols) * 8);
      cs->oracle_swiglu.resize(size_t(cols) * 8 * 512);
      cs->oracle_w.resize(size_t(cols) * 8);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        const int pos = kOraclePos[cc % 6];
        std::vector<float> m = set.load_f32(set.get(pos, strf("hc_mixed-%d", layer), 1));
        std::copy(m.begin(), m.end(), x.begin() + size_t(cc) * kK);
        std::vector<float> lg = set.load_f32(set.get(pos, strf("ffn_moe_logits-%d", layer)));
        std::vector<int32_t> top = set.load_i32(set.get(pos, strf("ffn_moe_topk-%d", layer)));
        std::vector<float> sw = set.load_f32(set.get(pos, strf("ffn_moe_swiglu-%d", layer)));
        std::vector<float> wn = set.load_f32(set.get(pos, strf("ffn_moe_weights_norm-%d", layer)));
        for (int j = 0; j < 8; ++j) {
          int e = top[j];
          auto it = std::find(uni.begin(), uni.end(), e);
          size_t slot = it == uni.end() ? (uni.push_back(e), uni.size() - 1) : size_t(it - uni.begin());
          cs->logits[size_t(cc) * 256 + slot] = lg[e];
          cs->oracle_ids[cc * 8 + j] = e;
          cs->oracle_w[cc * 8 + j] = wn[j];
        }
        std::copy(sw.begin(), sw.end(), cs->oracle_swiglu.begin() + size_t(cc) * 8 * 512);
      }
      cs->nexp = static_cast<uint32_t>(uni.size());
      cs->label = strf("real layer %d (%s), %u columns, %u distinct experts", layer, ti.name, cols, cs->nexp);
      const uint64_t eb = uint64_t(kRows) * tg.row_bytes();
      for (int u : uni) {
        auto g = iq::real_rows(gname, uint64_t(u) * kRows, kRows), up = iq::real_rows(uname, uint64_t(u) * kRows, kRows);
        cs->gate_gguf.insert(cs->gate_gguf.end(), g.begin(), g.end());
        cs->up_gguf.insert(cs->up_gguf.end(), up.begin(), up.end());
        (void)eb;
      }
    }
    iq::ActCols act = iq::pack_cols(x, kK, cols);
    cs->xdeq = act.deq;

    Problem p;
    const std::vector<uint8_t> gate_gpu = iq::to_gpu(ti, cs->gate_gguf.data(), cs->gate_gguf.size() / ti.block_bytes);
    const std::vector<uint8_t> up_gpu = iq::to_gpu(ti, cs->up_gguf.data(), cs->up_gguf.size() / ti.block_bytes);
    p.bufs.push_back(BufferSpec{"gate", Role::Weights, gate_gpu.size(), gate_gpu});
    p.bufs.push_back(BufferSpec{"up", Role::Weights, up_gpu.size(), up_gpu});
    p.bufs.push_back(BufferSpec{"xq", Role::Input, act.q.size(), iq::bytes_of(act.q)});
    p.bufs.push_back(BufferSpec{"xd", Role::Input, act.d.size() * 4, iq::bytes_of(act.d)});
    p.bufs.push_back(BufferSpec{"xs", Role::Input, act.s.size() * 4, iq::bytes_of(act.s)});
    p.bufs.push_back(BufferSpec{"logits", Role::Input, cs->logits.size() * 4, iq::bytes_of(cs->logits)});
    p.bufs.push_back(BufferSpec{"ids", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"wts", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"hq", Role::Output, size_t(cols) * 8 * 512, {}});
    p.bufs.push_back(BufferSpec{"hd", Role::Output, size_t(cols) * 8 * 16 * 4, {}});
    p.bufs.push_back(BufferSpec{"hs", Role::Output, size_t(cols) * 8 * 32 * 4, {}});
    p.bufs.push_back(BufferSpec{"dbg_i", Role::Output, cs->dbg ? size_t(cols) * 8 * 2 * 512 * 64 * 4 : 16, {}});
    p.bufs.push_back(BufferSpec{"dbg_f", Role::Output, cs->dbg ? size_t(cols) * 8 * 512 * 2 * 4 : 16, {}});
    const bool planned = c.variant.get("plan") != 0;
    if (planned) {   // the plan of include/moe_plan.glsl
      std::vector<uint32_t> idv(size_t(cols) * 8);
      for (uint32_t cc = 0; cc < cols; ++cc) {
        float wv[8];
        ref_route(&cs->logits[size_t(cc) * 256], &idv[size_t(cc) * 8], wv);
      }
      const std::vector<uint32_t> pl = ref_window_plan(idv, cols);
      p.bufs.push_back(BufferSpec{"ctr", Role::Input, pl.size() * 4, iq::bytes_of(pl)});
      p.checks = {};
    } else {
      p.bufs.push_back(BufferSpec{"ctr", Role::Output, 1024, {}});   // poisoned (0xCDCDCDCD) before the run: the counters must have advanced by the signal counts
      p.checks = {Check{6, Elem::U32, 0, 0}, Check{7, Elem::F32, 1e-30, 5e-6}};
    }

    // bytes one call streams: the distinct experts the columns select (gate + up)
    std::vector<uint32_t> distinct;
    for (uint32_t cc = 0; cc < cols; ++cc) {
      uint32_t ids[8];
      float w[8];
      ref_route(&cs->logits[size_t(cc) * 256], ids, w);
      for (int j = 0; j < 8; ++j)
        if (std::find(distinct.begin(), distinct.end(), ids[j]) == distinct.end()) distinct.push_back(ids[j]);
    }
    const uint64_t expert_bytes = uint64_t(kRows) * kK / 256 * ti.block_bytes;
    p.weight_bytes = 2 * uint64_t(blocks_per_expert) / 4 * ti.tile_bytes * distinct.size();
    p.note = cs->label + strf(", %zu distinct experts, %.2f MB", distinct.size(), p.weight_bytes / 1e6);
    const uint32_t wg = c.variant.u32("wg");
    const uint32_t stride = static_cast<uint32_t>(uint64_t(blocks_per_expert) / 4 * ti.tile_bytes);   // GPU bytes of one expert
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], stride, 0}, 16, 8 * cols)};
    };
    (void)wg;
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      for (int b : {6, 7}) out.expected[b].resize(size_t(cols) * 32);
      uint32_t* ids = reinterpret_cast<uint32_t*>(out.expected[6].data());
      float* w = reinterpret_cast<float*>(out.expected[7].data());
      for (uint32_t cc = 0; cc < cols; ++cc) ref_route(&cs->logits[size_t(cc) * 256], ids + cc * 8, w + cc * 8);
    };
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      const uint32_t nexp = cs->nexp;
      if (c.variant.get("sync") != 0) {   // ids published once per column (counter 0), one completion per workgroup (counter 1)
        const uint32_t* ct = reinterpret_cast<const uint32_t*>(got[13].data());
        if (ct[0] != 0xCDCDCDCDu + cols) return strf("sync: counter 0 (ids published) advanced by %u, expected %u", ct[0] - 0xCDCDCDCDu, cols);
        if (ct[1] != 0xCDCDCDCDu + 128u * cols) return strf("sync: counter 1 (workgroups done) advanced by %u, expected %u", ct[1] - 0xCDCDCDCDu, 128u * cols);
      }
      if (c.variant.get("sync") == 0 && !planned && cols > 1 && cols <= 8) {   // the window plan (windows up to 8 columns: the plan has room for 64 pairs) for moe_down (word 0: U; per rank: expert id, masks of the pairs c * 8 + s that selected it)
        const uint32_t* pl = reinterpret_cast<const uint32_t*>(got[13].data());
        std::vector<uint32_t> idv(size_t(cols) * 8);
        for (uint32_t cc = 0; cc < cols; ++cc) {
          float wv[8];
          ref_route(&cs->logits[size_t(cc) * 256], &idv[size_t(cc) * 8], wv);
        }
        uint32_t U = 0;
        for (uint32_t i = 0; i < idv.size(); ++i) {
          bool first = true;
          uint32_t m[2] = {0, 0};
          for (uint32_t j = 0; j < idv.size(); ++j) {
            if (idv[j] == idv[i]) m[j >> 5] |= 1u << (j & 31);
            if (j < i && idv[j] == idv[i]) first = false;
          }
          if (!first) continue;
          if (pl[1 + 3 * U] != idv[i] || pl[2 + 3 * U] != m[0] || pl[3 + 3 * U] != m[1])
            return strf("plan rank %u: expert %u masks %08x %08x, expected %u %08x %08x", U, pl[1 + 3 * U], pl[2 + 3 * U], pl[3 + 3 * U], idv[i], m[0], m[1]);
          ++U;
        }
        if (pl[0] != U) return strf("plan: %u distinct experts, expected %u", pl[0], U);
      }
      std::map<uint32_t, std::vector<float>> dqg, dqu;   // expert -> 512 x 2048 floats
      auto dq_of = [&](std::map<uint32_t, std::vector<float>>& m, const std::vector<uint8_t>& gg, uint32_t e) -> const std::vector<float>& {
        auto it = m.find(e);
        if (it != m.end()) return it->second;
        std::vector<float>& v = m[e];
        v.resize(size_t(kRows) * kK);
        quant::dequantize(ti.type, gg.data() + size_t(e) * expert_bytes, v.data(), v.size());
        return v;
      };
      (void)nexp;
      const int8_t* hq = reinterpret_cast<const int8_t*>(got[8].data());
      const float* hd = reinterpret_cast<const float*>(got[9].data());
      const int32_t* hs = reinterpret_cast<const int32_t*>(got[10].data());
      const int32_t* dbg_i = reinterpret_cast<const int32_t*>(got[11].data());
      const float* dbg_f = reinterpret_cast<const float*>(got[12].data());
      const int8_t* xq = reinterpret_cast<const int8_t*>(host[2].data());
      double oracle_err_num = 0, oracle_err_den = 0;
      for (uint32_t cc = 0; cc < cols; ++cc) {
        uint32_t ids[8];
        float w[8];
        ref_route(&cs->logits[size_t(cc) * 256], ids, w);
        for (int s = 0; s < 8; ++s) {
          const std::vector<float>& G = dq_of(dqg, cs->gate_gguf, ids[s]);
          const std::vector<float>& U = dq_of(dqu, cs->up_gguf, ids[s]);
          std::vector<double> h(kRows), tol(kRows);
          for (uint32_t r = 0; r < kRows; ++r) {
            double gs = 0, us = 0, ga = 0, ua = 0;
            for (uint32_t sb = 0; sb < kK / 32; ++sb) {
              double pg = 0, pu = 0;
              const float* gp = &G[size_t(r) * kK + sb * 32];
              const float* up = &U[size_t(r) * kK + sb * 32];
              const float* xp = &cs->xdeq[size_t(cc) * kK + sb * 32];
              const int8_t* qp = xq + size_t(cc) * kK + sb * 32;
              double qg = 0, qu = 0;
              for (int i = 0; i < 32; ++i) {
                pg += double(gp[i]) * double(xp[i]);
                pu += double(up[i]) * double(xp[i]);
                ga += std::fabs(double(gp[i]) * double(xp[i]));
                ua += std::fabs(double(up[i]) * double(xp[i]));
                qg += double(gp[i]) * double(qp[i]);
                qu += double(up[i]) * double(qp[i]);
              }
              gs += pg;
              us += pu;
              if (cs->dbg) {   // exact integer sums: sum(dq * q) / dscale
                const double dsg = iq::block_dscale(ti, cs->gate_gguf.data() + (size_t(ids[s]) * kRows * kK / 256 + (size_t(r) * kK / 256 + sb / 8)) * ti.block_bytes);
                const double dsu = iq::block_dscale(ti, cs->up_gguf.data() + (size_t(ids[s]) * kRows * kK / 256 + (size_t(r) * kK / 256 + sb / 8)) * ti.block_bytes);
                const size_t base = ((size_t(cc * 8 + s) * 2) * kRows + r) * 64 + sb;
                if (dsg != 0.0 && std::isfinite(dsg) && dbg_i[base] != std::llround(qg / dsg))
                  return strf("column %u slot %d gate row %u sub-block %u: isum %d expected %lld", cc, s, r, sb, dbg_i[base], std::llround(qg / dsg));
                if (dsu != 0.0 && std::isfinite(dsu) && dbg_i[base + size_t(kRows) * 64] != std::llround(qu / dsu))
                  return strf("column %u slot %d up row %u sub-block %u: isum %d expected %lld", cc, s, r, sb, dbg_i[base + size_t(kRows) * 64], std::llround(qu / dsu));
              }
            }
            if (cs->dbg) {
              const size_t o = (size_t(cc * 8 + s) * kRows + r) * 2;
              if (std::fabs(double(dbg_f[o]) - gs) > 2e-5 * ga + 1e-30) return strf("column %u slot %d row %u: gate sum %.9g expected %.9g (tol %.3g)", cc, s, r, double(dbg_f[o]), gs, 2e-5 * ga);
              if (std::fabs(double(dbg_f[o + 1]) - us) > 2e-5 * ua + 1e-30) return strf("column %u slot %d row %u: up sum %.9g expected %.9g (tol %.3g)", cc, s, r, double(dbg_f[o + 1]), us, 2e-5 * ua);
            }
            h[r] = silu(gs) * us;
            tol[r] = 1.1 * std::fabs(us) * 2e-5 * ga + std::fabs(silu(gs)) * 2e-5 * ua + 1e-30;
          }
          // act32 validity of the kernel's hidden block against h (tolerant: the GPU float sums differ from double by ~1e-7 relative)
          for (uint32_t b = 0; b < 16; ++b) {
            const size_t fb = size_t(cc * 8 + s) * 16 + b;
            double M = 0, tmax = 0;
            for (int i = 0; i < 32; ++i) {
              M = std::max(M, std::fabs(h[b * 32 + i]));
              tmax = std::max(tmax, tol[b * 32 + i]);
            }
            const double d = hd[fb];
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += hq[fb * 32 + i];
            if (hs[2 * fb] != s0 || hs[2 * fb + 1] != s1) return strf("column %u slot %d block %u: half sums do not match q", cc, s, b);
            if (M < 1e-30) {
              if (d != 0.0 && std::fabs(d) > tmax / 127 + 1e-30) return strf("column %u slot %d block %u: reference block is zero but d = %.9g", cc, s, b, d);
              continue;
            }
            if (std::fabs(d - M / 127.0) > tmax / 127.0 + 3e-7 * M) return strf("column %u slot %d block %u: d = %.9g, expected %.9g (tol %.3g)", cc, s, b, d, M / 127.0, tmax / 127.0);
            for (int i = 0; i < 32; ++i) {
              const double v = double(hq[fb * 32 + i]) * d;
              if (std::fabs(v - h[b * 32 + i]) > 0.5 * d + tol[b * 32 + i] + 1e-6 * std::fabs(h[b * 32 + i]) + 1e-30)
                return strf("column %u slot %d hidden row %u: dequantised %.9g, reference %.9g (d %.6g, tol %.3g)", cc, s, b * 32 + i, v, h[b * 32 + i], d, tol[b * 32 + i]);
            }
          }
          if (!cs->oracle_swiglu.empty()) {   // llama.cpp's own SwiGLU of the same slot (original expert id order = oracle order)
            for (uint32_t r = 0; r < kRows; ++r) {
              const double ov = cs->oracle_swiglu[(size_t(cc) * 8 + s) * 512 + r];
              oracle_err_num += (h[r] - ov) * (h[r] - ov);
              oracle_err_den += ov * ov;
            }
          }
        }
        // weights of the real router vs llama.cpp's normalised weights
        if (!cs->oracle_w.empty()) {
          for (int s = 0; s < 8; ++s)
            if (std::fabs(w[s] - cs->oracle_w[cc * 8 + s]) > 1e-4 * cs->oracle_w[cc * 8 + s] + 1e-7)
              return strf("column %u slot %d: weight %.9g, llama.cpp %.9g", cc, s, double(w[s]), double(cs->oracle_w[cc * 8 + s]));
        }
      }
      if (oracle_err_den > 0) {
        const double rel = std::sqrt(oracle_err_num / oracle_err_den);
        std::fprintf(stderr, "    [moe_gu real data] relative RMS difference of the CPU reference vs llama.cpp ffn_moe_swiglu: %.3g\n", rel);
        if (rel > 6e-2) return strf("hidden activations differ from llama.cpp's by %.3g (relative RMS)", rel);
      }
      // row-exactness: column 0 of every variant (COLS, workgroup size, codebook placement) of one process must have identical words;
      // in kind rowexact all columns are equal
      if (layer < 0 && (c.kind == "rowexact" || c.kind == "rowmix")) {
        auto col_words = [&](uint32_t cc) {
          std::vector<uint8_t> v;
          auto add = [&](const uint8_t* p0, size_t n) { v.insert(v.end(), p0, p0 + n); };
          add(got[8].data() + size_t(cc) * 8 * 512, 8 * 512);
          add(got[9].data() + size_t(cc) * 8 * 64, 8 * 64);
          add(got[10].data() + size_t(cc) * 8 * 128, 8 * 128);
          return v;
        };
        const std::vector<uint8_t> w0 = col_words(0);
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc)
            if (col_words(cc) != w0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
        std::string r = iq::golden_compare(strf("moe_gu/%d/%s/nexp%u", tid, c.kind.c_str(), cs->nexp), w0);
        if (r.empty() && !planned) {   // the routing words (with a plan they are the plan kernel's)
          std::vector<uint8_t> route(got[6].data(), got[6].data() + 32);
          route.insert(route.end(), got[7].data(), got[7].data() + 32);
          r = iq::golden_compare(strf("moe_gu.route/%d/%s/nexp%u", tid, c.kind.c_str(), cs->nexp), route);
        }
        if (!r.empty()) return r + strf(" (cols %u)", cols);
      }
      return "";
    };
    return p;
  };
}
}  // namespace

RUE_KERNEL(moe_gu) { define_gu(k, -1); }
template <int T>
void def_gu_real(KernelDef& k) { define_gu(k, T); }
static Registrar r_gu_0("moe_gu_real_iq3s", def_gu_real<0>), r_gu_2("moe_gu_real_iq3xxs", def_gu_real<2>), r_gu_3("moe_gu_real_iq2s", def_gu_real<3>),
    r_gu_4("moe_gu_real_iq2xs", def_gu_real<4>), r_gu_5("moe_gu_real_iq2xxs", def_gu_real<5>), r_gu_6("moe_gu_real_iq1m", def_gu_real<6>);
