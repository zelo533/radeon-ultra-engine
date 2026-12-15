// hc_down: hyper-connection read, first half (GLSL: glsl/hc_down.comp; docs/DESIGN.md 5.1 H1, M3).
//   lo_raw[c][r] = Wdi[r] . xn[c],  xn = per-stream RMS-normalised residual times gamma, Wdi = Q8_0 260 x 8192 (GGUF layout),
//   activations quantised to act32 in the prologue of every workgroup (act = 0) or read from buffers (act = 1, "unfused").
// Real-data kind "real": layer / side / pidx select a hyper-connection module of the model and positions of acts/short24;
// column c uses position index (pidx + c) % 6. Expected values are the oracle's MUL_MAT output (llama.cpp quantises the
// activation its own way: Q8_0 with an fp16 scale; the allowed difference is stated below).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t w, R, gamma, lo, rinv, xq, xd;
  uint32_t rows, pad;
};
const double kOracleRel = env_str("HC_ORACLE_REL").empty() ? 5e-4 : std::atof(env_str("HC_ORACLE_REL").c_str());   // fp16 scale of the oracle's Q8_0 activation blocks: 2^-11 per block, bound on the sum
}  // namespace

RUE_KERNEL(hc_down) {
  k.doc = "hyper-connection down (+inject) projection: Q8_0 260 x 8192, RMS prologue + act32 in LDS (act=0) or act32 from buffers (act=1)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 128);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 8}, 1);
  k.spec_axis("act", 2, {0, 1, 2}, 0);
  k.spec_axis("rpw", 3, {1, 2}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (v.get("wg") == 512 && v.get("rpw") == 2) return false;   // gives WRONG results for cols >= 3 (spilled registers?), cause not found
    if (v.get("act") == 2 && v.get("cols") != 1 && v.get("cols") != 2 && v.get("cols") != 4) return false;   // float activations: LDS holds 8 KB per stream
    if (shape.get("real", 0) != 0) {   // real-data shapes: a few variants only (the 98 shapes x every variant would be thousands of runs)
      if (shape.get("rows") != 260 || v.get("wg") != 128 || v.get("rpw") != 1) return false;
      const int64_t cols = v.get("cols");
      return cols == 1 || cols == 3 || cols == 8;
    }
    return true;
  };
  k.parity_shapes = {Params{{"rows", 260}, {"real", 0}}, Params{{"rows", 7}, {"real", 0}}, Params{{"rows", 1}, {"real", 0}}, Params{{"rows", 33}, {"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    for (int layer = 0; layer < 40; ++layer)
      for (int side = 0; side < 2; ++side)
        k.parity_shapes.push_back(Params{{"rows", 260}, {"real", 1}, {"layer", layer}, {"side", side}, {"pidx", (layer + side) % 6}});
    for (int p = 0; p < 6; ++p)
      for (int layer : {0, 1, 3}) k.parity_shapes.push_back(Params{{"rows", 260}, {"real", 1}, {"layer", layer}, {"side", 0}, {"pidx", p}});
  }
  k.bench_shapes = {Params{{"rows", 260}, {"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), COLS = c.variant.u32("cols"), ACT = c.variant.u32("act");
    const bool adv = c.kind == "adversarial";
    const bool real = c.kind == "real" && c.shape.get("real", 0) != 0;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<uint8_t> W;
    std::vector<float> R(static_cast<size_t>(COLS) * 8192), gamma(8192);
    std::vector<std::vector<float>> oracle(COLS);
    if (real) {
      const int layer = static_cast<int>(c.shape.get("layer")), side = static_cast<int>(c.shape.get("side")), pidx = static_cast<int>(c.shape.get("pidx"));
      const gguf::Tensor& t = hc_tensor(layer, side, "down_inject");
      W.assign(t.data, t.data + t.nbytes);
      for (uint32_t col = 0; col < COLS; ++col) {
        RealHc h = real_hc(layer, side, short24_pos(pidx + static_cast<int>(col)));
        std::copy(h.R.begin(), h.R.end(), R.begin() + static_cast<size_t>(col) * 8192);
        gamma = h.gamma;
        oracle[col] = h.lo_raw;
      }
    } else {
      W = random_q8(wr, rows, 8192, adv);
      for (auto& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
      for (uint32_t col = 0; col < COLS; ++col) {   // the data of column col does not depend on COLS (row-exact test)
        Rng cr(mix64(base ^ (0x1000u + col)));
        for (int s = 0; s < 4; ++s) {
          double scale = adv ? (s == 0 ? 1e-25 : s == 1 ? 0.0 : s == 2 ? 1e12 : 1.0) : 1.0;
          for (int i = 0; i < 2048; ++i) R[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * scale * (adv ? (1.0 + (i % 7)) : 1.0));
        }
      }
    }
    // CPU: xn, act32, dot
    std::vector<std::vector<double>> want(COLS), tol(COLS), absr(COLS);
    std::vector<float> rinv(static_cast<size_t>(COLS) * 4);
    std::vector<uint8_t> xq(ACT == 1 ? static_cast<size_t>(COLS) * 8192 : 256), xd(ACT == 1 ? static_cast<size_t>(COLS) * 1024 : 256);
    for (uint32_t col = 0; col < COLS; ++col) {
      std::vector<float> xn(8192);
      for (int s = 0; s < 4; ++s) rinv[col * 4 + s] = norm_stream(&R[static_cast<size_t>(col) * 8192 + s * 2048], &gamma[s * 2048], &xn[s * 2048]);
      Act32 a = act32_quantize(xn.data(), 8192);
      std::vector<uint32_t> amb;
      if (ACT == 0) amb = ambiguous(xn.data(), 8192);
      if (ACT == 1) {
        std::memcpy(xq.data() + static_cast<size_t>(col) * 8192, a.q.data(), 8192);
        std::memcpy(xd.data() + static_cast<size_t>(col) * 1024, a.d.data(), 1024);
      }
      DotOut d = q8_dot(W.data(), rows, 8192, a, amb);
      if (ACT == 2) {   // float activations: the exact real-number dot of the int8 weights with xn (no quantisation of xn)
        for (uint32_t r = 0; r < rows; ++r) {
          double s = 0, as = 0;
          for (uint32_t b = 0; b < 256; ++b) {
            const uint8_t* blk = W.data() + (static_cast<size_t>(r) * 256 + b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            double bs = 0, ba = 0;
            for (int i = 0; i < 32; ++i) {
              const double t = static_cast<double>(static_cast<int8_t>(blk[2 + i])) * xn[32 * b + i];
              bs += t;
              ba += std::fabs(t);
            }
            s += static_cast<double>(f16_to_f32(dh)) * bs;
            as += std::fabs(static_cast<double>(f16_to_f32(dh))) * ba;
          }
          d.y[r] = s;
          d.abs[r] = as;
          d.tol[r] = 2e-5 * as + 1e-30;
        }
      }
      want[col] = d.y;
      tol[col] = d.tol;
      absr[col] = d.abs;
      if (real) {
        for (uint32_t r = 0; r < rows; ++r) {
          want[col][r] = oracle[col][r];
          tol[col][r] += (ACT == 2 ? 8.0 : 1.0) * kOracleRel * d.abs[r];   // act 2 is more exact than the oracle, whose own quantisation noise is the difference (measured 2.2e-3)
        }
      }
    }
    Problem p;
    BufferSpec w;
    w.name = "w"; w.role = Role::Weights; w.bytes = W.size(); w.init = W;
    p.bufs.push_back(std::move(w));
    p.bufs.push_back(BufferSpec{"R", Role::Input, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, 8192 * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"lo", Role::Output, static_cast<size_t>(COLS) * rows * 4, {}});
    p.bufs.push_back(BufferSpec{"rinv", Role::Output, static_cast<size_t>(COLS) * 16, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Input, xq.size(), xq});
    p.bufs.push_back(BufferSpec{"xd", Role::Input, xd.size(), xd});
    p.checks = {Check{3, Elem::F32, 1e-30, 0.0}};
    if (ACT != 1) p.checks.push_back(Check{4, Elem::F32, 0.0, 2e-6});
    p.weight_bytes = W.size();
    p.note = strf("%s rows %u cols %u act %u", real ? "real" : "synthetic", rows, COLS, ACT);
    const uint32_t wg = c.variant.u32("wg"), rpw = c.variant.u32("rpw");
    const uint32_t groups = (rows + (wg / 32) * rpw - 1) / ((wg / 32) * rpw);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], rows, 0}, groups)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[3].resize(static_cast<size_t>(COLS) * rows * 4);
      out.tol[3].assign(static_cast<size_t>(COLS) * rows, 0.0);
      for (uint32_t col = 0; col < COLS; ++col)
        for (uint32_t r = 0; r < rows; ++r) {
          put_f(out.expected[3], static_cast<size_t>(col) * rows + r, static_cast<float>(want[col][r]));
          out.tol[3][static_cast<size_t>(col) * rows + r] = tol[col][r];
        }
      if (ACT != 1) {
        out.expected[4].resize(static_cast<size_t>(COLS) * 16);
        for (size_t i = 0; i < static_cast<size_t>(COLS) * 4; ++i) put_f(out.expected[4], i, rinv[i]);
      }
    };
    const std::string key = strf("hc_down %s %s act%u", c.shape.str().c_str(), c.kind.c_str(), ACT);
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0, mr = 0;
        for (uint32_t col = 0; col < COLS; ++col)
          for (uint32_t r = 0; r < rows; ++r) {
            const double g = get_f(got[3], static_cast<size_t>(col) * rows + r), e = want[col][r];
            me = std::max(me, std::fabs(g - e));
            mv = std::max(mv, std::fabs(e));
            mr = std::max(mr, std::fabs(g - e) / std::max(absr[col][r], 1e-30));
          }
        report_oracle("hc_down", strf("act%u %s", ACT, c.shape.str().c_str()), me, mv, mr);
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) cols[col].assign(got[3].begin() + static_cast<size_t>(col) * rows * 4, got[3].begin() + static_cast<size_t>(col + 1) * rows * 4);
      return cross_cols_check(key, cols);
    };
    return p;
  };
}
