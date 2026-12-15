// hc_read: the whole hyper-connection read (hc_norm + hc_down + hc_up) in one dispatch (GLSL: glsl/hc_read.comp).
// Same values as the three-kernel chain (same code and summation order inside the roles); the CPU reference is the composition of the
// references of hc_norm, hc_down (act 1) and hc_up with the tolerances propagated through silu and the second act32 quantisation.
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t wd, wu, R, gamma, lo, scr, x, xq, xd, xs;
};
constexpr uint32_t kNdg = 65, kNug = 64;
uint32_t scr_bytes(uint32_t cols) { return 256 + cols * 1024 + cols * 8192 + cols * 4160; }

// elements of v whose act32 quantisation can differ because v itself is uncertain by +-unc[i] (plus the usual few-ulp window)
std::vector<uint32_t> ambiguous_unc(const float* v, size_t n, const std::vector<double>& unc, double win = 3e-4) {
  std::vector<uint32_t> out;
  for (size_t b = 0; b < n / 32; ++b) {
    float m = 0;
    for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(v[32 * b + i]));
    if (!(m > 0) || !std::isfinite(m)) continue;
    const double inv = 127.0 / m;
    for (int i = 0; i < 32; ++i) {
      const double t = static_cast<double>(v[32 * b + i]) * inv;
      const double f = std::fabs(t) - std::floor(std::fabs(t));
      if (std::fabs(f - 0.5) < win + unc[32 * b + i] * inv + 1e-6 * std::fabs(t)) out.push_back(static_cast<uint32_t>(32 * b + i));
    }
  }
  return out;
}
}  // namespace

RUE_KERNEL(hc_read) {
  k.doc = "whole hyper-connection read in one dispatch: RMS norm + act32, Q8_0 260 x 8192 down, silu + act32, Q8_0 8192 x 256 up, stream mix, x + act32 of x";
  k.spec_axis("wg", 0, {160, 192, 224, 256, 288, 384}, 160);   // 32 * (4 + control waves): the control waves are one per column, except in split 2 where 1 .. cols of them share the columns
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 8}, 1);
  k.spec_axis("split", 3, {0, 1, 2}, 0);   // 1: no norm workgroup, the down projection is split by stream and the norm of a stream is computed inside each wave; 2: as 1 but the norm + act32 of every column in its own workgroup (role N), the down waves only load the codes
  k.spec_axis("la", 4, {2, 4, 8}, 8);   // split 2: columns whose act32 codes the down waves request ahead (only the default is swept for the other forms)
  k.spec_axis("mode", 2, {0, 1, 2, 3, 6, 11, 13, 14}, 0);   // timing studies (shape dbg = 1 only): which roles run and whether they wait; see the shader
  k.spec_axis("coh", 5, {1, 0}, 1);   // split 2: the down waves load the codes `coherent` (1) or with plain loads after the control wave's acquire (0)
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& shape) { return (v.get("split") == 2 ? (v.get("wg") % 32 == 0 && v.get("wg") >= 160 && v.get("wg") <= 32 * (4 + v.get("cols"))) : v.get("wg") == 32 * (4 + v.get("cols"))) && (v.get("mode") == 0 || shape.get("dbg", 0) == 1) && (v.get("split") == 2 || (v.get("la") == 8 && v.get("coh") == 1)); };
  k.parity_shapes = {Params{{"x", 0}}};
  k.bench_shapes = {Params{{"x", 0}}, Params{{"x", 0}, {"dbg", 1}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t COLS = c.variant.u32("cols"), SPLIT = c.variant.u32("split");
    const bool adv = c.kind == "adversarial";
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<uint8_t> Wd = random_q8(wr, 260, 8192, adv), Wu = random_q8(wr, 8192, 256, adv, 0.3);
    std::vector<float> gamma(8192);
    for (auto& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
    // two data sets (alternating calls): a consumer that read the scratch of the previous call instead of waiting for the producers of its own call fails
    struct Set {
      std::vector<float> R, rinv;
      std::vector<std::vector<double>> lo_want, lo_tol, want, tol;
    };
    Set sets[2];
    for (int si = 0; si < 2; ++si) {
      Set& S = sets[si];
      S.R.resize(static_cast<size_t>(COLS) * 8192);
      for (uint32_t col = 0; col < COLS; ++col) {   // the data of column col does not depend on COLS (row-exact test)
        Rng cr(mix64(base ^ (0x1000u + col) ^ (si ? 0x5555000000ull : 0ull)));
        for (int s = 0; s < 4; ++s) {
          double scale = adv ? (s == 0 ? 1e-25 : s == 1 ? 1e-3 : s == 2 ? 1e6 : 1.0) : 1.0;
          for (int i = 0; i < 2048; ++i) S.R[static_cast<size_t>(col) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * scale * (adv ? (1.0 + (i % 7)) : 1.0));
        }
      }
      S.rinv.resize(static_cast<size_t>(COLS) * 4);
      S.lo_want.resize(COLS); S.lo_tol.resize(COLS); S.want.resize(COLS); S.tol.resize(COLS);
      for (uint32_t col = 0; col < COLS; ++col) {
        std::vector<float> xn(8192), lo(256);
        for (int s = 0; s < 4; ++s) S.rinv[col * 4 + s] = norm_stream(&S.R[static_cast<size_t>(col) * 8192 + s * 2048], &gamma[s * 2048], &xn[s * 2048]);
        Act32 a = act32_quantize(xn.data(), 8192);
        DotOut dn = q8_dot(Wd.data(), 260, 8192, a, ambiguous(xn.data(), 8192));
        S.lo_want[col] = dn.y;
        S.lo_tol[col] = dn.tol;
        std::vector<double> unc(256);
        for (int i = 0; i < 256; ++i) {
          lo[i] = static_cast<float>(silu(dn.y[i] * 0.25));
          unc[i] = dn.tol[i] * 0.25 * 1.1;   // |silu'| <= 1.1
        }
        Act32 a2 = act32_quantize(lo.data(), 256);
        DotOut up = q8_dot(Wu.data(), 8192, 256, a2, ambiguous_unc(lo.data(), 256, unc));
        S.want[col].resize(2048);
        S.tol[col].resize(2048);
        for (int i = 0; i < 2048; ++i) {
          double sum = 0, tl = 0;
          for (int s = 0; s < 4; ++s) {
            const double xv = xn[s * 2048 + i];
            const double G = up.y[s * 2048 + i];
            sum += sigmoid(G) * xv;
            tl += std::fabs(xv) * (0.25 * (up.tol[s * 2048 + i] + 1e-4 * up.abs[s * 2048 + i]) + 2e-6);
          }
          S.want[col][i] = 0.25 * sum;
          S.tol[col][i] = 0.25 * tl + 1e-12;
        }
      }
    }
    Problem p;
    BufferSpec wd;
    wd.name = "wd"; wd.role = Role::Weights; wd.bytes = Wd.size(); wd.init = Wd;
    p.bufs.push_back(std::move(wd));
    BufferSpec wu;
    wu.name = "wu"; wu.role = Role::Weights; wu.bytes = Wu.size(); wu.init = Wu;
    p.bufs.push_back(std::move(wu));
    p.bufs.push_back(BufferSpec{"R", Role::Input, sets[0].R.size() * 4, bytes_of(sets[0].R)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, 8192 * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"lo", Role::Output, static_cast<size_t>(COLS) * 260 * 4, {}});
    BufferSpec scr;
    scr.name = "scr"; scr.role = Role::Output; scr.bytes = scr_bytes(COLS); scr.init.assign(scr_bytes(COLS), 0);
    p.bufs.push_back(std::move(scr));
    p.bufs.push_back(BufferSpec{"x", Role::Output, static_cast<size_t>(COLS) * 2048 * 4, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, static_cast<size_t>(COLS) * 2048, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, static_cast<size_t>(COLS) * 64 * 4, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, static_cast<size_t>(COLS) * 128 * 4, {}});
    p.bufs.push_back(BufferSpec{"R2", Role::Input, sets[1].R.size() * 4, bytes_of(sets[1].R)});
    p.checks = {Check{4, Elem::F32, 1e-30, 0.0}, Check{6, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = Wd.size() + Wu.size();
    p.parity_calls = 3;   // the counters must be left at zero by every call
    p.note = strf("%s cols %u split %u", c.kind.c_str(), COLS, SPLIT);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned call) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], (call & 1) ? a[10] : a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9]}, (SPLIT == 1 ? 0u : SPLIT == 2 ? COLS : 2 * COLS) + kNdg + kNug)};
    };
    p.reference = [=](const Blobs&, unsigned calls, Reference& out) {
      const Set& S = sets[(calls - 1) & 1];   // the data set of the LAST call
      const auto& lo_want = S.lo_want; const auto& lo_tol = S.lo_tol; const auto& want = S.want; const auto& tol = S.tol;
      out.expected[4].resize(static_cast<size_t>(COLS) * 260 * 4);
      out.tol[4].assign(static_cast<size_t>(COLS) * 260, 0.0);
      out.expected[6].resize(static_cast<size_t>(COLS) * 2048 * 4);
      out.tol[6].assign(static_cast<size_t>(COLS) * 2048, 0.0);
      for (uint32_t col = 0; col < COLS; ++col) {
        for (uint32_t r = 0; r < 260; ++r) {
          put_f(out.expected[4], static_cast<size_t>(col) * 260 + r, static_cast<float>(lo_want[col][r]));
          out.tol[4][static_cast<size_t>(col) * 260 + r] = lo_tol[col][r];
        }
        for (int i = 0; i < 2048; ++i) {
          put_f(out.expected[6], static_cast<size_t>(col) * 2048 + i, static_cast<float>(want[col][i]));
          out.tol[6][static_cast<size_t>(col) * 2048 + i] = tol[col][i];
        }
      }
    };
    const std::string key = strf("hc_read %s order%u %s", c.kind.c_str(), SPLIT ? 1u : 0u, c.shape.str().c_str());   // split 1 and 2 share the float order: their columns must be equal bit for bit
    p.validate = [=](const Blobs&, const Blobs& got, unsigned calls) -> std::string {
      const Set& S = sets[(calls - 1) & 1];
      const auto& lo_want = S.lo_want; const auto& lo_tol = S.lo_tol; const auto& want = S.want; const auto& tol = S.tol;
      std::string cnt_err;
      {
        uint32_t w[4];
        std::memcpy(w, got[5].data(), 16);
        if (w[0] | w[1] | w[2] | w[3]) cnt_err = strf("the sync counters were not left at zero or a wait timed out: A %u B %u C %u timeout flag %u", w[0], w[1], w[2], w[3]);
      }
      {
        double rl = 0, rx = 0;
        for (uint32_t col = 0; col < COLS; ++col) {
          for (uint32_t r = 0; r < 260; ++r) rl = std::max(rl, std::fabs(get_f(got[4], static_cast<size_t>(col) * 260 + r) - lo_want[col][r]) / lo_tol[col][r]);
          for (int i = 0; i < 2048; ++i) rx = std::max(rx, std::fabs(get_f(got[6], static_cast<size_t>(col) * 2048 + i) - want[col][i]) / tol[col][i]);
        }
        std::fprintf(stderr, "hc_read numeric: max |err| / tolerance: lo %.3g, x %.3g (%s)\n", rl, rx, cnt_err.empty() ? "counters ok" : cnt_err.c_str());
      }
      std::vector<std::vector<uint8_t>> cols(COLS);
      for (uint32_t col = 0; col < COLS; ++col) {
        const float* x = reinterpret_cast<const float*>(got[6].data()) + static_cast<size_t>(col) * 2048;
        const int8_t* q = reinterpret_cast<const int8_t*>(got[7].data()) + static_cast<size_t>(col) * 2048;
        const float* d = reinterpret_cast<const float*>(got[8].data()) + static_cast<size_t>(col) * 64;
        const int32_t* s = reinterpret_cast<const int32_t*>(got[9].data()) + static_cast<size_t>(col) * 128;
        std::string why;
        if (!act32_valid(x, 2048, q, d, s, &why)) return strf("column %u: act32 of x invalid: %s", col, why.c_str());
        Act32 a = act32_quantize(x, 2048);   // exact producer: q, d, s equal the CPU quantiser applied to the GPU's own x
        for (int i = 0; i < 2048; ++i)
          if (a.q[i] != q[i]) return strf("column %u: q[%d] = %d, act32_quantize(x) gives %d", col, i, q[i], a.q[i]);
        for (int i = 0; i < 64; ++i)
          if (std::memcmp(&a.d[i], &d[i], 4) != 0) return strf("column %u: d[%d] differs from act32_quantize(x)", col, i);
        for (int i = 0; i < 128; ++i)
          if (a.s[i] != s[i]) return strf("column %u: s[%d] = %d, act32_quantize(x) gives %d", col, i, s[i], a.s[i]);
        std::vector<uint8_t> blob(2048 * 4 + 2048 + 64 * 4 + 128 * 4 + 260 * 4);
        std::memcpy(blob.data(), x, 2048 * 4);
        std::memcpy(blob.data() + 8192, q, 2048);
        std::memcpy(blob.data() + 8192 + 2048, d, 256);
        std::memcpy(blob.data() + 8192 + 2048 + 256, s, 512);
        std::memcpy(blob.data() + 8192 + 2048 + 256 + 512, got[4].data() + static_cast<size_t>(col) * 260 * 4, 260 * 4);
        cols[col] = std::move(blob);
      }
      const std::string cc = cross_cols_check(key, cols);
      return cc.empty() ? cnt_err : cc;
    };
    return p;
  };
}
