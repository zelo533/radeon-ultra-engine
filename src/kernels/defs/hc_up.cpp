// hc_up: hyper-connection read, second half (GLSL: glsl/hc_up.comp; docs/DESIGN.md 5.1 H2).
//   lo = silu(lo_raw[0..255] / 4);  G = Wup . lo (8192 rows);  x[i] = 1/4 sum_s sigmoid(G[s][i]) xn[s][i];  x also as act32.
// wbf = 0: Q8_0 weights (the 80 module reads of the trunk), wbf = 1: BF16 weights + float lo (the final mixer, rndbf = 1 rounds lo
// to bf16 like llama.cpp). Real data: real = 1 trunk module (layer, side, pidx), real = 2 the final mixer (pidx).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t w, lo, R, rinv, gamma, x, xq, xd, xs;
  uint32_t lo_stride, pad;
};
const double kOracleRelQ8 = env_str("HC_ORACLE_REL").empty() ? 5e-4 : std::atof(env_str("HC_ORACLE_REL").c_str());     // fp16 scale of the oracle's Q8_0 activation blocks
}  // namespace

// Two registrations of one shader: hc_up (Q8_0 trunk modules, lo_stride 260) and hc_head_up (BF16 final mixer, lo_stride 256).
static void define_hc_up(KernelDef& k, bool head) {
  k.shader = "hc_up";
  k.spec_axis("wg", 0, {128, 256, 512}, 512);
  k.spec_axis("cols", 1, {1, 2, 3, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  if (head) k.spec_axis("wbf", 2, {1}, 1);
  else k.spec_axis("wbf", 2, {0}, 0);
  if (head) k.spec_axis("rndbf", 3, {0, 1}, 1);   // 1 = round lo to bf16 like llama.cpp (needed to match the oracle at 1e-5)
  else k.spec_axis("rndbf", 3, {0}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    if (shape.get("real", 0) != 0) {
      if (v.get("wg") != 512) return false;
      const int64_t cols = v.get("cols");
      if (cols != 1 && cols != 3 && cols != 8) return false;
    }
    return true;
  };
  const int stride = head ? 256 : 260;
  k.parity_shapes = {Params{{"stride", stride}, {"real", 0}}};
  if (have_oracle()) {
    k.kinds.push_back("real");
    if (!head) {
      for (int layer = 0; layer < 40; ++layer)
        for (int side = 0; side < 2; ++side)
          k.parity_shapes.push_back(Params{{"stride", 260}, {"real", 1}, {"layer", layer}, {"side", side}, {"pidx", (layer + side) % 6}});
      for (int p = 0; p < 6; ++p)
        for (int layer : {0, 1, 3}) k.parity_shapes.push_back(Params{{"stride", 260}, {"real", 1}, {"layer", layer}, {"side", 0}, {"pidx", p}});
    } else {
      for (int p = 0; p < 6; ++p) k.parity_shapes.push_back(Params{{"stride", 256}, {"real", 2}, {"pidx", p}});
    }
  }
  k.bench_shapes = {Params{{"stride", stride}, {"real", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t stride = c.shape.u32("stride"), COLS = c.variant.u32("cols"), WBF = c.variant.u32("wbf"), RB = c.variant.u32("rndbf");
    const bool adv = c.kind == "adversarial";
    const int real = c.kind == "real" ? static_cast<int>(c.shape.get("real", 0)) : 0;
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<uint8_t> W;
    std::vector<float> gamma(8192), R(static_cast<size_t>(COLS) * 8192), lo_raw(static_cast<size_t>(COLS) * stride, 0.0f);
    std::vector<std::vector<float>> oracle_x(COLS);
    if (real == 1) {
      const gguf::Tensor& t = hc_tensor(static_cast<int>(c.shape.get("layer")), static_cast<int>(c.shape.get("side")), "up");
      W.assign(t.data, t.data + t.nbytes);
    } else if (real == 2) {
      const gguf::Tensor& t = model_file().get("output_hc_up.weight");
      W.assign(t.data, t.data + t.nbytes);
    } else if (WBF) {
      W = random_bf16(wr, 8192u * 256u, 0.12);
    } else {
      W = random_q8(wr, 8192, 256, adv, 0.3);
    }
    if (!real) {
      for (auto& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
    }
    for (uint32_t col = 0; col < COLS; ++col) {
      if (real) {
        const int pos = short24_pos(static_cast<int>(c.shape.get("pidx")) + static_cast<int>(col));
        if (real == 1) {
          RealHc h = real_hc(static_cast<int>(c.shape.get("layer")), static_cast<int>(c.shape.get("side")), pos);
          std::copy(h.R.begin(), h.R.end(), R.begin() + static_cast<size_t>(col) * 8192);
          std::copy(h.lo_raw.begin(), h.lo_raw.end(), lo_raw.begin() + static_cast<size_t>(col) * stride);
          gamma = h.gamma;
          oracle_x[col] = h.mixed;
        } else {
          RealHead h = real_head(pos);
          std::copy(h.R.begin(), h.R.end(), R.begin() + static_cast<size_t>(col) * 8192);
          std::copy(h.lo_raw.begin(), h.lo_raw.end(), lo_raw.begin() + static_cast<size_t>(col) * stride);
          gamma = h.gamma;
          oracle_x[col] = h.result;
        }
      } else {
        Rng cr(mix64(base ^ (0x1000u + col)));
        for (int s = 0; s < 4; ++s) {
          double scale = adv ? (s == 0 ? 1e-25 : s == 1 ? 0.0 : s == 2 ? 1e6 : 1.0) : 1.0;
          for (int i = 0; i < 2048; ++i) R[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * scale * (adv ? (1.0 + (i % 7)) : 1.0));
        }
        for (uint32_t i = 0; i < 256; ++i) lo_raw[static_cast<size_t>(col) * stride + i] = static_cast<float>(cr.normal() * (adv ? 40.0 : 6.0));
        for (uint32_t i = 256; i < stride; ++i) lo_raw[static_cast<size_t>(col) * stride + i] = static_cast<float>(cr.normal());
      }
    }
    // CPU reference
    std::vector<float> rinv(static_cast<size_t>(COLS) * 4);
    std::vector<std::vector<double>> want(COLS), tol(COLS);
    for (uint32_t col = 0; col < COLS; ++col) {
      std::vector<float> xn(8192), lo(256);
      for (int s = 0; s < 4; ++s) rinv[col * 4 + s] = norm_stream(&R[static_cast<size_t>(col) * 8192 + s * 2048], &gamma[s * 2048], &xn[s * 2048]);
      for (int i = 0; i < 256; ++i) lo[i] = static_cast<float>(silu(static_cast<double>(lo_raw[static_cast<size_t>(col) * stride + i]) * 0.25));
      std::vector<double> G(8192), tg(8192);
      if (!WBF) {
        Act32 a = act32_quantize(lo.data(), 256);
        DotOut d = q8_dot(W.data(), 8192, 256, a, ambiguous(lo.data(), 256));
        for (int r = 0; r < 8192; ++r) {
          G[r] = d.y[r];
          tg[r] = d.tol[r] + (real ? kOracleRelQ8 * d.abs[r] : 0.0);
        }
      } else {
        std::vector<float> lx(lo);
        std::vector<bool> tie(256, false);
        if (RB)
          for (int i = 0; i < 256; ++i) {
            uint32_t u;
            std::memcpy(&u, &lo[i], 4);
            const uint32_t low = u & 0xFFFFu;
            tie[i] = low > 0x8000u - 96u && low < 0x8000u + 96u;
            lx[i] = round_bf16(lo[i]);
          }
        for (int r = 0; r < 8192; ++r) {
          double s = 0, as = 0, slack = 0;
          for (int i = 0; i < 256; ++i) {
            uint16_t h;
            std::memcpy(&h, W.data() + (static_cast<size_t>(r) * 256 + i) * 2, 2);
            const double t = static_cast<double>(bf16_to_f(h)) * lx[i];
            s += t;
            as += std::fabs(t);
            if (tie[i]) slack += std::fabs(t) * 0.0079;
          }
          G[r] = s;
          tg[r] = 2e-5 * as + slack + (real ? (RB ? 2e-5 : 3e-2) * as : 0.0);   // without bf16 rounding of lo the oracle is NOT matched closely
        }
      }
      want[col].resize(2048);
      tol[col].resize(2048);
      for (int i = 0; i < 2048; ++i) {
        double sum = 0, tl = 0;
        for (int s = 0; s < 4; ++s) {
          const double xv = xn[s * 2048 + i];
          sum += sigmoid(G[s * 2048 + i]) * xv;
          tl += std::fabs(xv) * (0.25 * tg[s * 2048 + i] + 2e-6);
        }
        want[col][i] = real ? static_cast<double>(oracle_x[col][i]) : 0.25 * sum;
        tol[col][i] = 0.25 * tl + 1e-12;
      }
    }
    Problem p;
    BufferSpec w;
    w.name = "w"; w.role = Role::Weights; w.bytes = W.size(); w.init = W;
    p.bufs.push_back(std::move(w));
    p.bufs.push_back(BufferSpec{"lo", Role::Input, lo_raw.size() * 4, bytes_of(lo_raw)});
    p.bufs.push_back(BufferSpec{"R", Role::Input, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"rinv", Role::Input, rinv.size() * 4, bytes_of(rinv)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, 8192 * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"x", Role::Output, static_cast<size_t>(COLS) * 2048 * 4, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, static_cast<size_t>(COLS) * 2048, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, static_cast<size_t>(COLS) * 64 * 4, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, static_cast<size_t>(COLS) * 128 * 4, {}});
    p.checks = {Check{5, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = W.size();
    p.note = strf("%s stride %u cols %u wbf %u rndbf %u", real ? "real" : "synthetic", stride, COLS, WBF, RB);
    const uint32_t wg = c.variant.u32("wg");
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], stride, 0}, 64)};
    };
    (void)wg;
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[5].resize(static_cast<size_t>(COLS) * 2048 * 4);
      out.tol[5].assign(static_cast<size_t>(COLS) * 2048, 0.0);
      for (uint32_t col = 0; col < COLS; ++col)
        for (int i = 0; i < 2048; ++i) {
          put_f(out.expected[5], static_cast<size_t>(col) * 2048 + i, static_cast<float>(want[col][i]));
          out.tol[5][static_cast<size_t>(col) * 2048 + i] = tol[col][i];
        }
    };
    const std::string key = strf("hc_up %s %s wbf%u rb%u wg%u", c.shape.str().c_str(), c.kind.c_str(), WBF, RB, wg);
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (real) {
        double me = 0, mv = 0, mr = 0;
        for (uint32_t col = 0; col < COLS; ++col)
          for (int i = 0; i < 2048; ++i) {
            const double g = get_f(got[5], static_cast<size_t>(col) * 2048 + i), e = want[col][i];
            me = std::max(me, std::fabs(g - e));
            mv = std::max(mv, std::fabs(e));
            mr = std::max(mr, std::fabs(g - e) / tol[col][i]);
          }
        report_oracle(WBF ? "hc_head_up" : "hc_up", strf("rndbf%u %s", RB, c.shape.str().c_str()), me, mv, mr);   // last column = err / tolerance used
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) {
        const float* x = reinterpret_cast<const float*>(got[5].data()) + static_cast<size_t>(col) * 2048;
        const int8_t* q = reinterpret_cast<const int8_t*>(got[6].data()) + static_cast<size_t>(col) * 2048;
        const float* d = reinterpret_cast<const float*>(got[7].data()) + static_cast<size_t>(col) * 64;
        const int32_t* s = reinterpret_cast<const int32_t*>(got[8].data()) + static_cast<size_t>(col) * 128;
        std::string why;
        if (!act32_valid(x, 2048, q, d, s, &why)) return strf("column %u: act32 of x invalid: %s", col, why.c_str());
        // exact producer: q and d must equal the CPU quantiser applied to the GPU's own x
        Act32 a = act32_quantize(x, 2048);
        for (int i = 0; i < 2048; ++i)
          if (a.q[i] != q[i]) return strf("column %u: q[%d] = %d, act32_quantize(x) gives %d (x = %.9g, block max %.9g)", col, i, q[i], a.q[i], static_cast<double>(x[i]), static_cast<double>(a.d[i / 32]) * 127.0);
        for (int i = 0; i < 64; ++i)
          if (std::memcmp(&a.d[i], &d[i], 4) != 0) {
            float mx = 0;
            for (int e = 0; e < 32; ++e) mx = std::fmax(mx, std::fabs(x[32 * i + e]));
            uint32_t mb, db, cb;
            std::memcpy(&mb, &mx, 4); std::memcpy(&db, &d[i], 4); std::memcpy(&cb, &a.d[i], 4);
            return strf("column %u: d[%d] = %.9g (0x%08x), act32_quantize(x) gives %.9g (0x%08x), block max of the GPU's x = %.9g (0x%08x), max/127 = %.9g", col, i, static_cast<double>(d[i]), db, static_cast<double>(a.d[i]), cb, static_cast<double>(mx), mb, static_cast<double>(mx / 127.0f));
          }
        for (int i = 0; i < 128; ++i)
          if (a.s[i] != s[i]) return strf("column %u: s[%d] = %d, act32_quantize(x) gives %d", col, i, s[i], a.s[i]);
        std::vector<uint8_t> blob(2048 * 4 + 2048 + 64 * 4 + 128 * 4);
        std::memcpy(blob.data(), x, 2048 * 4);
        std::memcpy(blob.data() + 8192, q, 2048);
        std::memcpy(blob.data() + 8192 + 2048, d, 256);
        std::memcpy(blob.data() + 8192 + 2048 + 256, s, 512);
        cols[col] = std::move(blob);
      }
      return cross_cols_check(key, cols);
    };
    return p;
  };

}

RUE_KERNEL(hc_up) {
  k.doc = "hyper-connection up projection (Q8_0 8192 x 256), stream mix, x and act32 of x";
  define_hc_up(k, false);
}
RUE_KERNEL(hc_head_up) {
  k.doc = "final-mixer up projection (BF16 8192 x 256, float lo), stream mix, x and act32 of x";
  define_hc_up(k, true);
}
