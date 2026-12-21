// attn_prep: q/k RMS norms + RoPE, K/V cell append (f16, position-indexed), raw index key ring (f16, 37 slots by absolute position) and the
// pooled key of every block the window completes (GLSL: glsl/attn_prep.comp; maths: docs/MODEL.md 4.7; design: DESIGN.md 5.3, review F6.1/F6.2).
// CPU reference in double with the exact RoPE angle (long double) for synthetic data; real data: the oracle's Qcur_normed / Qcur /
// Kcur_normed / Kcur / Vcur at the six positions of acts/short24 and the two of acts/long2100 (positions 2098, 2099: the RoPE accuracy
// at long positions), and the pooled key of block 0 (window of the four first positions).
// kvq8 = 1 (spec constant 16): the K / V cells are written in the 8-bit layout of kernels/support/kv_q8.hpp (int8 values + an f16 scale per 32 dims, blocks of 4 cells), quantised
// from the f32 values the kernel computes. The reference is exact where the input is exact (V: the stored words must equal the CPU twin quantisation of the f32 input bit for bit) and
// within the quantisation step elsewhere (K: the dequantised cell is within half a step of the double-precision RoPE result, plus the rounding of the f32 chain; the scale within an
// f16 ulp of amax / 127); cells the dispatch does not own must keep the poison. The row-exactness hash covers the raw words.
// Shape keys: ncols (must equal the cols variant), pos, off (logical column 0 is position pos+off), real (+ layer, src 0 short24 / 1 long2100).
#include <cmath>
#include <cstring>

#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/attn_real.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/kv_q8.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t qraw, kraw, vraw, ikraw, qnw, knw, iknw, qn, kc, vc, ikring, pooled, qdbg, kdbg, pdbg;
  uint32_t pos0, pad0;
};
enum { B_QRAW, B_KRAW, B_VRAW, B_IKRAW, B_W, B_RING, B_QN, B_KC, B_VC, B_POOL, B_QDBG, B_KDBG, B_PDBG };
constexpr size_t kOffK = 1024, kOffIk = 2048, kWBytes = 2048 + 512;

struct Data {
  std::vector<float> q, k, v, ik;     // per logical column
  std::vector<float> qn, kn, ikn;
  std::vector<uint16_t> ring;         // [37][128] initial
};

void make_cols(uint64_t seed, int64_t p, bool adv, float* q, float* k, float* v, float* ik) {
  Rng r(mix(mix(seed, 0x71), static_cast<uint64_t>(p + 7)));
  const double qs = adv ? 40.0 : 1.5;
  for (int i = 0; i < 8192; ++i) q[i] = static_cast<float>(r.normal() * qs);
  for (int i = 0; i < 512; ++i) { k[i] = static_cast<float>(r.normal() * qs); v[i] = static_cast<float>(r.normal() * (adv ? 3000.0 : 1.0)); }
  for (int i = 0; i < 128; ++i) ik[i] = static_cast<float>(r.normal() * qs);
  if (adv && (p % 3) == 1) { std::fill(q, q + 256, 0.f); std::fill(k, k + 256, 0.f); }   // an all-zero head: rms = 0, x * rsqrt(1e-6) = 0
}
}  // namespace

RUE_KERNEL(attn_prep) {
  k.doc = "attention layer prep: q/k RMS norm + RoPE (exact angle), f16 K/V cell append, index-key ring and pooled keys of completed blocks";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("kvq8", 16, {0, 1}, 0);   // 1: the 8-bit attention cache
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) { return v.get("cols") == s.get("ncols", 1) || v.get("cols") == 1; };   // cols = 1 = default variant must be valid for every shape
  auto shp = [](int64_t ncols, int64_t pos, int64_t off) { return Params{{"ncols", ncols}, {"pos", pos}, {"off", off}}; };
  for (int n : {1, 2, 3, 4, 8, 12, 16}) k.parity_shapes.push_back(shp(n, 40, 0));
  for (int n : {4, 8, 16}) k.parity_shapes.push_back(shp(n, 0, 0));
  k.parity_shapes.push_back(shp(8, 2096, 0));        // a long position window, aligned to blocks
  k.parity_shapes.push_back(shp(16, 2096, 0));       // a wide window: four blocks complete inside it
  k.parity_shapes.push_back(shp(16, 2099, 0));       // the first column completes a block, the 37-slot ring wraps
  k.parity_shapes.push_back(shp(5, 2099, 0));        // crosses a block boundary at the first column
  k.parity_shapes.push_back(shp(4, 34, 0));          // the 37-slot index ring wraps (slots 36, 0, 1, 2 for block 9)
  for (int off : {1, 2, 3, 5}) k.parity_shapes.push_back(shp(1, 40, off));
  k.parity_shapes.push_back(shp(1, 100000, 3));      // a very long position
  if (have_real()) {
    k.parity_shapes.push_back(Params{{"ncols", 4}, {"pos", 0}, {"off", 0}, {"real", 1}, {"layer", 3}, {"src", 0}});
    for (int layer : {3, 7, 19, 39}) {
      for (int pos : {7, 23}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", pos}, {"off", 0}, {"real", 1}, {"layer", layer}, {"src", 0}});
      for (int pos : {2098, 2099}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", pos}, {"off", 0}, {"real", 1}, {"layer", layer}, {"src", 1}});
    }
  }
  k.bench_shapes = {shp(1, 100, 0), shp(1, 2099, 0), shp(4, 2096, 0)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    const uint32_t ncols = c.variant.u32("cols"), pos = c.shape.u32("pos"), off = c.shape.u32("off");
    const bool real = c.shape.get("real", 0) != 0;
    const bool q8 = c.variant.get("kvq8") != 0;
    const uint32_t layer = static_cast<uint32_t>(c.shape.get("layer", 3));
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0x5151;
    const uint32_t p0 = pos + off;
    std::vector<float> qraw(static_cast<size_t>(ncols) * 8192), kraw(static_cast<size_t>(ncols) * 512), vraw(static_cast<size_t>(ncols) * 512), ikraw(static_cast<size_t>(ncols) * 128);
    std::vector<float> qnw(256), knw(256), iknw(128);
    std::vector<AttnOracle> orc;
    if (!real) {
      Rng rw(mix(seed, 0x99));
      for (auto& x : qnw) x = static_cast<float>(std::fabs(1.0 + 0.4 * rw.normal()));
      for (auto& x : knw) x = static_cast<float>(std::fabs(1.0 + 0.4 * rw.normal()));
      for (auto& x : iknw) x = static_cast<float>(std::fabs(1.0 + 0.4 * rw.normal()));
      for (uint32_t i = 0; i < ncols; ++i) make_cols(seed, p0 + i, adv, &qraw[static_cast<size_t>(i) * 8192], &kraw[static_cast<size_t>(i) * 512], &vraw[static_cast<size_t>(i) * 512], &ikraw[static_cast<size_t>(i) * 128]);
    } else {
      const AttnWeights w = load_attn_weights(layer);
      qnw = w.qn; knw = w.kn; iknw = w.ikn;
      const std::string set = c.shape.get("src", 0) ? "long2100" : "short24";
      for (uint32_t i = 0; i < ncols; ++i) {
        orc.push_back(load_attn_oracle(set, static_cast<int>(p0 + i), layer));
        std::copy(orc.back().qfull.begin(), orc.back().qfull.end(), qraw.begin() + static_cast<size_t>(i) * 8192);
        std::copy(orc.back().kraw.begin(), orc.back().kraw.end(), kraw.begin() + static_cast<size_t>(i) * 512);
        std::copy(orc.back().vraw.begin(), orc.back().vraw.end(), vraw.begin() + static_cast<size_t>(i) * 512);
        std::copy(orc.back().ikraw.begin(), orc.back().ikraw.end(), ikraw.begin() + static_cast<size_t>(i) * 128);
      }
    }
    // initial ring: random f16 raw keys for the positions before the window (the history a block may need), garbage elsewhere
    std::vector<uint16_t> ring(kIdxRing * 128);
    {
      Rng rr(mix(seed, 0xAB));
      for (auto& x : ring) x = f32_to_f16(static_cast<float>(rr.normal()));
      for (uint32_t q = (p0 >= 3 ? p0 - 3 : 0); q < p0; ++q) {
        // the raw index key of position q: the same numbers make_cols gives a window column at that position (row-exactness across windows)
        std::vector<float> tq(8192), tk(512), tv(512), tik(128);
        if (!real) make_cols(seed, q, adv, tq.data(), tk.data(), tv.data(), tik.data());
        else { Rng rk(mix(seed, 0x72 + q)); for (auto& x : tik) x = static_cast<float>(rk.normal()); }
        for (int d = 0; d < 128; ++d) ring[(q % kIdxRing) * 128 + d] = f32_to_f16(tik[d]);
      }
    }
    const uint32_t nrows = p0 + ncols;
    const uint32_t nblk = (nrows + 3) / 4;

    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("qraw", Role::Input, qraw.size() * 4, bytes_of(qraw));
    add("kraw", Role::Input, kraw.size() * 4, bytes_of(kraw));
    add("vraw", Role::Input, vraw.size() * 4, bytes_of(vraw));
    add("ikraw", Role::Input, ikraw.size() * 4, bytes_of(ikraw));
    {
      std::vector<uint8_t> wb(kWBytes, 0);
      put(wb, 0, qnw.data(), 256); put(wb, kOffK, knw.data(), 256); put(wb, kOffIk, iknw.data(), 128);
      add("wts", Role::Input, kWBytes, wb);
    }
    {
      std::vector<uint8_t> rb(ring.size() * 2);
      std::memcpy(rb.data(), ring.data(), rb.size());
      add("ring", Role::Input, rb.size(), rb);
    }
    add("qn", Role::Output, static_cast<size_t>(ncols) * 4096 * 4);
    add("kc", Role::Output, q8 ? static_cast<size_t>(kv8::layer_bytes(static_cast<uint64_t>(nblk) * 4)) : static_cast<size_t>(nrows) * 1024);
    add("vc", Role::Output, q8 ? static_cast<size_t>(kv8::layer_bytes(static_cast<uint64_t>(nblk) * 4)) : static_cast<size_t>(nrows) * 1024);
    add("pooled", Role::Output, static_cast<size_t>(nblk) * 256);
    add("qdbg", Role::Output, static_cast<size_t>(ncols) * 4096 * 4);
    add("kdbg", Role::Output, static_cast<size_t>(ncols) * 512 * 4);
    add("pdbg", Role::Output, static_cast<size_t>(ncols) * 128 * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.qraw = a[B_QRAW]; pc.kraw = a[B_KRAW]; pc.vraw = a[B_VRAW]; pc.ikraw = a[B_IKRAW];
      pc.qnw = a[B_W]; pc.knw = a[B_W] + kOffK; pc.iknw = a[B_W] + kOffIk;
      pc.qn = a[B_QN]; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.ikring = a[B_RING]; pc.pooled = a[B_POOL];
      pc.qdbg = a[B_QDBG]; pc.kdbg = a[B_KDBG]; pc.pdbg = a[B_PDBG];
      pc.pos0 = p0;
      return std::vector<Launch>{Launch::make(pc, 19, ncols)};
    };
    // ---- reference ----
    struct Ref {
      std::vector<float> qn, qdbg, kdbg, pdbg;
      std::vector<uint16_t> kc, vc, pooled;
      std::vector<double> qtol, ktol, ptol;
      std::vector<double> kexact, kqtol;   // the K values (double RoPE result) and the tolerance of the f32 chain, [col][2][256]
    };
    auto compute = [=](const std::vector<float>& qr, const std::vector<float>& kr, const std::vector<float>& vr, const std::vector<float>& ikr, const std::vector<uint16_t>& ring0) {
      Ref r;
      r.qn.assign(static_cast<size_t>(ncols) * 4096, 0.f);
      r.qdbg = r.qn;
      r.qtol.assign(r.qn.size(), 0.0);
      r.kdbg.assign(static_cast<size_t>(ncols) * 512, 0.f);
      r.ktol.assign(r.kdbg.size(), 0.0);
      r.pdbg.assign(static_cast<size_t>(ncols) * 128, 0.f);
      r.ptol.assign(r.pdbg.size(), 0.0);
      r.kexact.assign(static_cast<size_t>(ncols) * 512, 0.0);
      r.kqtol = r.kexact;
      r.kc.assign(static_cast<size_t>(nrows) * 512, 0xCDCD);
      r.vc = r.kc;
      r.pooled.assign(static_cast<size_t>(nblk) * 128, 0xCDCD);
      for (uint32_t i = 0; i < ncols; ++i) {
        const uint32_t pp = p0 + i;
        for (uint32_t h = 0; h < 16; ++h) {
          std::vector<double> y = rms_gamma(&qr[static_cast<size_t>(i) * 8192 + h * 512], qnw.data(), 256);
          std::vector<double> yr = y;
          rope_apply(yr, 0, pp);
          for (int d = 0; d < 256; ++d) {
            const size_t ix = (static_cast<size_t>(i) * 16 + h) * 256 + d;
            r.qdbg[ix] = static_cast<float>(y[d]);
            r.qn[ix] = static_cast<float>(yr[d]);
            const double pair = d < 64 ? std::fabs(y[d & 31]) + std::fabs(y[(d & 31) + 32]) : std::fabs(y[d]);
            r.qtol[ix] = 8e-6 * pair + 1e-9;
          }
        }
        for (uint32_t g = 0; g < 2; ++g) {
          std::vector<double> y = rms_gamma(&kr[static_cast<size_t>(i) * 512 + g * 256], knw.data(), 256);
          std::vector<double> yr = y;
          rope_apply(yr, 0, pp);
          for (int d = 0; d < 256; ++d) {
            r.kdbg[(static_cast<size_t>(i) * 2 + g) * 256 + d] = static_cast<float>(y[d]);
            r.ktol[(static_cast<size_t>(i) * 2 + g) * 256 + d] = 3e-6 * std::fabs(y[d]) + 1e-9;
            r.kexact[(static_cast<size_t>(i) * 2 + g) * 256 + d] = yr[d];
            r.kqtol[(static_cast<size_t>(i) * 2 + g) * 256 + d] = (d < 64 ? 8e-6 * (std::fabs(y[d & 31]) + std::fabs(y[(d & 31) + 32])) : 3e-6 * std::fabs(y[d])) + 1e-9;
            r.kc[static_cast<size_t>(pp) * 512 + g * 256 + d] = f32_to_f16(static_cast<float>(yr[d]));
            r.vc[static_cast<size_t>(pp) * 512 + g * 256 + d] = f32_to_f16(vr[static_cast<size_t>(i) * 512 + g * 256 + d]);
          }
        }
      }
      // pooled keys: ring state after the window's writes
      std::vector<uint16_t> ring = ring0;
      for (uint32_t i = 0; i < ncols; ++i)
        for (int d = 0; d < 128; ++d) ring[((p0 + i) % kIdxRing) * 128 + d] = f32_to_f16(ikr[static_cast<size_t>(i) * 128 + d]);
      for (uint32_t i = 0; i < ncols; ++i) {
        const uint32_t pp = p0 + i;
        if ((pp & 3) != 3) continue;
        const uint32_t b = pp >> 2;
        std::vector<float> mean(128);
        for (int d = 0; d < 128; ++d) {
          float s = 0;
          for (int j = 0; j < 4; ++j) s += f16_to_f32(ring[((4 * b + j) % kIdxRing) * 128 + d]);
          mean[d] = s * 0.25f;
        }
        std::vector<double> y = rms_gamma(mean.data(), iknw.data(), 128);
        std::vector<double> yr = y;
        rope_apply(yr, 0, 4 * b);
        for (int d = 0; d < 128; ++d) {
          r.pdbg[static_cast<size_t>(i) * 128 + d] = static_cast<float>(yr[d]);
          r.ptol[static_cast<size_t>(i) * 128 + d] = 8e-6 * (d < 64 ? std::fabs(y[d & 31]) + std::fabs(y[(d & 31) + 32]) : std::fabs(y[d])) + 1e-9;
          r.pooled[static_cast<size_t>(b) * 128 + d] = f32_to_f16(static_cast<float>(yr[d]));
        }
      }
      return r;
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      std::vector<uint16_t> ring0(kIdxRing * 128);
      std::memcpy(ring0.data(), host[B_RING].data(), ring0.size() * 2);
      Ref r = compute(floats_of(host[B_QRAW]), floats_of(host[B_KRAW]), floats_of(host[B_VRAW]), floats_of(host[B_IKRAW]), ring0);
      out.expected[B_QN] = bytes_of(r.qn);
      out.tol[B_QN] = r.qtol;
      out.expected[B_QDBG] = bytes_of(r.qdbg);
      out.tol[B_QDBG] = r.qtol;
      out.expected[B_KDBG] = bytes_of(r.kdbg);
      out.tol[B_KDBG] = r.ktol;
      out.expected[B_PDBG].assign(r.pdbg.size() * 4, 0xCD);
      out.tol[B_PDBG].assign(r.pdbg.size(), 0.0);
      for (uint32_t i = 0; i < ncols; ++i)
        if (((p0 + i) & 3) == 3) {
          std::memcpy(out.expected[B_PDBG].data() + static_cast<size_t>(i) * 512, &r.pdbg[static_cast<size_t>(i) * 128], 512);
          for (int d = 0; d < 128; ++d) out.tol[B_PDBG][static_cast<size_t>(i) * 128 + d] = r.ptol[static_cast<size_t>(i) * 128 + d];
        }
      auto f16_out = [&](size_t buf, const std::vector<uint16_t>& v) {
        out.expected[buf].resize(v.size() * 2);
        std::memcpy(out.expected[buf].data(), v.data(), v.size() * 2);
        out.tol[buf].assign(v.size(), 0.0);
        for (size_t i = 0; i < v.size(); ++i) if (v[i] != 0xCDCD) out.tol[buf][i] = 1.2e-3 * std::fabs(f16_to_f32(v[i])) + 1e-6;
      };
      if (!q8) {
        f16_out(B_KC, r.kc);
        f16_out(B_VC, r.vc);
      }
      f16_out(B_POOL, r.pooled);
    };
    p.checks = {Check{B_QN, Elem::F32, 1e-9, 0.0}, Check{B_QDBG, Elem::F32, 1e-9, 0.0}, Check{B_KDBG, Elem::F32, 1e-9, 0.0}, Check{B_PDBG, Elem::F32, 1e-9, 0.0},
                Check{B_POOL, Elem::F16, 1e-9, 0.0}};
    if (!q8) { p.checks.push_back(Check{B_KC, Elem::F16, 1e-9, 0.0}); p.checks.push_back(Check{B_VC, Elem::F16, 1e-9, 0.0}); }
    auto orcs = std::make_shared<std::vector<AttnOracle>>(orc);
    const std::string kind = c.kind;
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      if (q8) {
        // the 8-bit cells: every cell of the window against the exact values, every other cell of the array untouched
        std::vector<uint16_t> ring0(kIdxRing * 128);
        std::memcpy(ring0.data(), host[B_RING].data(), ring0.size() * 2);
        const std::vector<float> vr = floats_of(host[B_VRAW]);
        const Ref r = compute(floats_of(host[B_QRAW]), floats_of(host[B_KRAW]), vr, floats_of(host[B_IKRAW]), ring0);
        const uint8_t* kcb = got[B_KC].data();
        const uint8_t* vcb = got[B_VC].data();
        for (uint32_t cell = 0; cell < nblk * 4; ++cell)
          for (uint32_t g = 0; g < 2; ++g) {
            if (cell < p0 || cell >= p0 + ncols) {
              if (!kv8_head_is_poison(kcb, cell, g) || !kv8_head_is_poison(vcb, cell, g)) return strf("8-bit cache: cell %u (head %u) is outside the dispatch's window but was written", cell, g);
              continue;
            }
            const uint32_t i = cell - p0;
            if (const std::string m = kv8_check_head(kcb, cell, g, &r.kexact[(static_cast<size_t>(i) * 2 + g) * 256], &r.kqtol[(static_cast<size_t>(i) * 2 + g) * 256], "K"); !m.empty()) return m;
            // V is the f32 input itself: the stored words must be exactly what the CPU twin makes of it
            if (const std::string m = kv8_check_twin(vcb, cell, g, &vr[static_cast<size_t>(i) * 512 + g * 256], "V"); !m.empty()) return m;
          }
      }
      // row-exactness: the words of a logical position's outputs are the same in every variant of the process
      for (uint32_t i = 0; i < ncols; ++i) {
        uint64_t h = fnv(&got[B_QN][static_cast<size_t>(i) * 16384], 16384);
        h = fnv(&got[B_KDBG][static_cast<size_t>(i) * 2048], 2048, h);
        if (q8) {
          h = kv8_cell_hash(got[B_KC].data(), p0 + i, h);
          h = kv8_cell_hash(got[B_VC].data(), p0 + i, h);
        } else {
          h = fnv(&got[B_KC][static_cast<size_t>(p0 + i) * 1024], 1024, h);
          h = fnv(&got[B_VC][static_cast<size_t>(p0 + i) * 1024], 1024, h);
        }
        if (((p0 + i) & 3) == 3) h = fnv(&got[B_PDBG][static_cast<size_t>(i) * 512], 512, h);
        if (!orcs->empty()) continue;   // real data: same words in every variant too, but the history of the ring is the same too
        const std::string m = xcheck(strf("attn_prep %s%s position %u", kind.c_str(), q8 ? " q8" : "", p0 + i), h);
        if (!m.empty()) return m;
      }
      if (orcs->empty()) return {};
      double worst = 0;
      auto cmp = [&](const char* nm, const float* a, const float* b, size_t n, double rel) -> std::string {
        double mx = 0;
        for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(static_cast<double>(b[i])));
        for (size_t i = 0; i < n; ++i) {
          const double err = std::fabs(static_cast<double>(a[i]) - b[i]);
          worst = std::max(worst, err / mx);
          if (err > rel * mx) return strf("oracle %s[%zu]: got %.9g oracle %.9g (max |oracle| %.4g, tolerance %.2g of max)", nm, i, static_cast<double>(a[i]), static_cast<double>(b[i]), mx, rel);
        }
        return {};
      };
      for (uint32_t i = 0; i < ncols; ++i) {
        const AttnOracle& o = (*orcs)[i];
        const float* qn = reinterpret_cast<const float*>(got[B_QN].data()) + static_cast<size_t>(i) * 4096;
        const float* qd = reinterpret_cast<const float*>(got[B_QDBG].data()) + static_cast<size_t>(i) * 4096;
        const float* kd = reinterpret_cast<const float*>(got[B_KDBG].data()) + static_cast<size_t>(i) * 512;
        // tolerance 1e-5 of the largest value: float rounding of the norm (1e-7) and, for RoPE, the angle error (3e-7 rad at any position);
        // the oracle's own angle error at position 2099 is up to p * 6e-8 = 1.3e-4 rad (MODEL.md 11.12), so the long positions get 3e-4.
        const double rope_tol = (p0 + i) > 1000 ? 3e-4 : 1e-5;
        if (auto m = cmp("Qcur_normed", qd, o.qnormed.data(), 4096, 1e-5); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        if (auto m = cmp("Qcur", qn, o.qrope.data(), 4096, rope_tol); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        if (auto m = cmp("Kcur_normed", kd, o.knormed.data(), 512, 1e-5); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        std::vector<float> kc(512), vc(512);
        for (int d = 0; d < 512; ++d) {
          uint16_t kb, vb;
          if (q8) {
            uint16_t kk[256], vv[256];
            kv8::load_cell_head_f16(got[B_KC].data(), p0 + i, d / 256, kk);
            kv8::load_cell_head_f16(got[B_VC].data(), p0 + i, d / 256, vv);
            kb = kk[d % 256];
            vb = vv[d % 256];
          } else {
            std::memcpy(&kb, &got[B_KC][(static_cast<size_t>(p0 + i) * 512 + d) * 2], 2);
            std::memcpy(&vb, &got[B_VC][(static_cast<size_t>(p0 + i) * 512 + d) * 2], 2);
          }
          kc[d] = f16_to_f32(kb);
          vc[d] = f16_to_f32(vb);
        }
        // the 8-bit cache is coarser than f16 (half a step of 1/127 of the group's largest value, up to 1/254 = 3.9e-3 of it): the oracle comparison is a quarter-percent of the largest value looser
        const double qslack = q8 ? 6e-3 : 0.0;
        if (auto m = cmp(q8 ? "Kcur (8-bit cache)" : "Kcur (f16 cache)", kc.data(), o.krope.data(), 512, rope_tol + 1.2e-3 + qslack); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        if (auto m = cmp(q8 ? "Vcur (8-bit cache)" : "Vcur (f16 cache)", vc.data(), o.vcur.data(), 512, 1.2e-3 + qslack); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        if (!o.pool_new.empty() && p0 == 0 && ((p0 + i) & 3) == 3) {
          const float* pd = reinterpret_cast<const float*>(got[B_PDBG].data()) + static_cast<size_t>(i) * 128;
          if (auto m = cmp("indexer_pool_k_new", pd, o.pool_new.data(), 128, 2e-3); !m.empty()) return strf("position %u: %s", p0 + i, m.c_str());
        }
      }
      std::fprintf(stderr, "attn_prep real layer %lld positions %u..%u: worst oracle difference %.3g of the largest value\n", static_cast<long long>(c.shape.get("layer", 0)), p0, p0 + ncols - 1, worst);
      return {};
    };
    p.weight_bytes = 0;
    p.note = strf("%u column(s) from position %u", ncols, p0);
    return p;
  };
}
