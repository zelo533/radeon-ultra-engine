// mtp_kernels: registrations (variants, shapes, generators, CPU references) of the kernels the MTP drafter needs beyond the trunk's:
//   mtp_in        RMS norms of h and of the token embedding, the four eh_proj inputs [e_n ; h_n[s]] as act32           (glsl/mtp_in.comp)
//   mtp_hc_up     hyper-connection read / head mixer, second half, Q4_K up projection + stream mix + act32 of x          (glsl/mtp_hc_up.comp)
//   mtp_moe_gu    routed-expert gate/up of blk.40 (Q4_K experts) + SwiGLU + act32, top-8 router prologue                (glsl/mtp_moe_gu.comp)
//   mtp_moe_down  routed-expert down projection of blk.40 (Q4_K), slot-ordered accumulation                              (glsl/mtp_moe_down.comp)
//   mtp_pick      merge of the head's per-workgroup top-2 lists, slot -> token id, margin                                (glsl/mtp_pick.comp)
// References: double precision from the CPU decoders (src/quant) and the dequantised act32 inputs; the moe_down / hc_up accumulation
// orders are NOT replayed (tolerance 2e-5 of the sum of |terms|, the contract of mv_k's T1), but "rowexact" / "rowmix" check that the words of column 0 do
// not depend on COLS or on what the other columns hold. Real blk.40 tensors and the reference's taps are checked by rue-mtpparity (src/engine/mtp_parity.cpp).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/head_gumbel.hpp"
#include "kernels/kernel.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;

namespace {

double silu_d(double g) { return g / (1.0 + std::exp(-g)); }

// top-8 of 256 logits, ties to the lowest index, weights = softmax over the 8 selected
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

// Validity of one produced act32 block (32 values) against the reference float values h (double) with per-value tolerance tol: d within
// 3e-7 relative + tolerance / 127, every q within half a step + tolerance, sums equal to the sums of q. "" = fine.
std::string check_block(const double* h, const double* tol, const int8_t* q, float d, int32_t s0, int32_t s1, const std::string& what) {
  int a = 0, b = 0;
  for (int i = 0; i < 32; ++i) (i < 16 ? a : b) += q[i];
  if (a != s0 || b != s1) return what + ": half sums do not match q";
  double M = 0, tmax = 0;
  for (int i = 0; i < 32; ++i) {
    M = std::max(M, std::fabs(h[i]));
    tmax = std::max(tmax, tol[i]);
  }
  if (M < 1e-30) {
    if (d != 0.0f && std::fabs(d) > tmax / 127 + 1e-30) return what + strf(": reference block is zero but d = %.9g", double(d));
    return "";
  }
  if (std::fabs(double(d) - M / 127.0) > tmax / 127.0 + 3e-7 * M) return what + strf(": d = %.9g, expected %.9g (tol %.3g)", double(d), M / 127.0, tmax / 127.0);
  for (int i = 0; i < 32; ++i) {
    const double v = double(q[i]) * double(d);
    if (std::fabs(v - h[i]) > 0.5 * double(d) + tol[i] + 1e-6 * std::fabs(h[i]) + 1e-30)
      return what + strf(" value %d: dequantised %.9g, reference %.9g (d %.6g, tol %.3g)", i, v, h[i], double(d), tol[i]);
  }
  return "";
}

std::vector<uint8_t> raw(const void* p, size_t n) { return iq::bytes_of(p, n); }

// ======================================================================================================================================
// mtp_in
// ======================================================================================================================================
struct PcIn {
  uint64_t h, emb, idx, hnorm, enorm, xq, xd, xs;
  uint32_t h_stride, emb_stride;
};
static_assert(sizeof(PcIn) == 72, "mtp_in push block");

uint16_t bf16_of(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float bf16_val(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void define_in(KernelDef& k) {
  k.doc = "MTP input stage: RMS(h) * hnorm, RMS(emb) * enorm, the four eh_proj inputs [e ; h_s] of each row as act32 (ROWS rows, embedding by pointer or gathered by slot)";
  k.spec_axis("rows", 1, {1, 2, 3, 4, 8}, 1);
  k.spec_axis("gather", 2, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "rowexact", "rowmix"};
  k.valid = [](const Params& v, const Params&) { return v.get("gather") == 0 || v.get("rows") == 1; };
  k.parity_shapes = {Params{{"table", 64}}, Params{{"table", 5}}};
  k.bench_shapes = {Params{{"table", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.variant.u32("rows"), gather = c.variant.u32("gather"), table = c.shape.u32("table");
    const bool adv = c.kind == "adversarial";
    const uint32_t h_stride = 8192 * 4 + (c.rng.below(2) ? 256 : 0), emb_stride = 4096 + (c.rng.below(2) ? 512 : 0);
    Rng gr(9100 + c.shape.u32("table"));   // the weights and the row-0 data of rowexact / rowmix do not depend on the variant
    std::vector<float> hnorm(8192), enorm(2048);
    for (auto& g : hnorm) g = static_cast<float>(gr.uniform(0.1, 3.0));
    for (auto& g : enorm) g = static_cast<float>(gr.uniform(0.1, 3.0));
    std::vector<float> h(size_t(rows) * h_stride / 4, 0.0f);
    std::vector<uint16_t> embt(size_t(gather ? table : rows) * (gather ? 2048 : emb_stride / 2), 0);
    auto fill_row = [&](Rng& r, float* hp, uint16_t* ep) {
      for (int i = 0; i < 8192; ++i) hp[i] = static_cast<float>(r.normal() * (adv ? (i % 977 == 0 ? 400.0 : 0.02) : 1.0) + (adv ? 0.0 : 0.3));
      for (int i = 0; i < 2048; ++i) ep[i] = bf16_of(static_cast<float>(r.normal() * (adv ? (i % 311 == 0 ? 30.0 : 0.01) : 0.05)));
    };
    uint32_t slot = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      const bool fixed0 = r == 0 && (c.kind == "rowexact" || c.kind == "rowmix");
      Rng rr(fixed0 ? 4242 : c.rng.u64());
      Rng r0(4242);
      std::vector<float> hp(8192);
      std::vector<uint16_t> ep(2048);
      fill_row(fixed0 || c.kind == "rowexact" ? r0 : rr, hp.data(), ep.data());
      std::copy(hp.begin(), hp.end(), h.begin() + size_t(r) * h_stride / 4);
      if (!gather) std::copy(ep.begin(), ep.end(), embt.begin() + size_t(r) * emb_stride / 2);
      else {
        for (uint32_t t = 0; t < table; ++t) {
          Rng tr(7000 + t);
          std::vector<float> dummy(8192);
          std::vector<uint16_t> te(2048);
          fill_row(tr, dummy.data(), te.data());
          std::copy(te.begin(), te.end(), embt.begin() + size_t(t) * 2048);
        }
        slot = (c.kind == "random" || c.kind == "adversarial") ? table - 1 - (c.rng.below(std::max(1u, table / 2))) : table - 1;
      }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"h", Role::Input, h.size() * 4, raw(h.data(), h.size() * 4)});
    p.bufs.push_back(BufferSpec{"emb", Role::Input, embt.size() * 2, raw(embt.data(), embt.size() * 2)});
    p.bufs.push_back(BufferSpec{"idx", Role::Input, 16, raw(&slot, 4)});
    p.bufs.push_back(BufferSpec{"hnorm", Role::Input, 8192 * 4, raw(hnorm.data(), 8192 * 4)});
    p.bufs.push_back(BufferSpec{"enorm", Role::Input, 2048 * 4, raw(enorm.data(), 2048 * 4)});
    const uint32_t cols = rows * 4;
    p.bufs.push_back(BufferSpec{"xq", Role::Output, size_t(cols) * 4096, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, size_t(cols) * 512, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, size_t(cols) * 1024, {}});
    p.weight_bytes = size_t(rows) * (8192 * 4 + 4096);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcIn{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], h_stride, emb_stride}, cols)};
    };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    auto hn = std::make_shared<std::vector<float>>(hnorm), en = std::make_shared<std::vector<float>>(enorm);
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      const float* hh = reinterpret_cast<const float*>(host[0].data());
      const uint16_t* ee = reinterpret_cast<const uint16_t*>(host[1].data());
      const int8_t* q = reinterpret_cast<const int8_t*>(got[5].data());
      const float* d = reinterpret_cast<const float*>(got[6].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[7].data());
      for (uint32_t r = 0; r < rows; ++r) {
        const float* hp = hh + size_t(r) * h_stride / 4;
        const uint16_t* ep = gather ? ee + size_t(slot) * 2048 : ee + size_t(r) * emb_stride / 2;
        double sh = 0, se = 0;
        for (int i = 0; i < 8192; ++i) sh += double(hp[i]) * hp[i];
        for (int i = 0; i < 2048; ++i) se += double(bf16_val(ep[i])) * bf16_val(ep[i]);
        const float hs = 1.0f / std::sqrt(static_cast<float>(sh / 8192.0) + 9.999999974752427e-07f), es = 1.0f / std::sqrt(static_cast<float>(se / 2048.0) + 9.999999974752427e-07f);
        for (uint32_t st = 0; st < 4; ++st) {
          std::vector<double> v(4096), tol(4096);
          for (int i = 0; i < 2048; ++i) { v[i] = double((bf16_val(ep[i]) * es) * (*en)[i]); }
          for (int i = 0; i < 2048; ++i) { v[2048 + i] = double((hp[st * 2048 + i] * hs) * (*hn)[st * 2048 + i]); }
          for (int i = 0; i < 4096; ++i) tol[i] = 3e-6 * std::fabs(v[i]);
          const size_t col = size_t(r) * 4 + st;
          for (uint32_t b = 0; b < 128; ++b) {
            const size_t fb = col * 128 + b;
            std::string m = check_block(&v[b * 32], &tol[b * 32], q + fb * 32, d[fb], s[2 * fb], s[2 * fb + 1], strf("row %u stream %u block %u", r, st, b));
            if (!m.empty()) return m;
          }
        }
      }
      if (c.kind == "rowexact" || c.kind == "rowmix") {   // column 0 (row 0, stream 0) is a function of the data only
        std::vector<uint8_t> w;
        w.insert(w.end(), got[5].data(), got[5].data() + 4096);
        w.insert(w.end(), got[6].data(), got[6].data() + 512);
        w.insert(w.end(), got[7].data(), got[7].data() + 1024);
        std::string res = iq::golden_compare(strf("mtp_in/%s/%u/%u", c.kind.c_str(), c.shape.u32("table"), gather), w);
        if (!res.empty()) return res + strf(" (rows %u gather %u)", rows, gather);
        if (c.kind == "rowexact")
          for (uint32_t col = 4; col < cols; ++col)   // every row equals row 0: stream s of row r == stream s of row 0
            if (std::memcmp(got[5].data() + size_t(col) * 4096, got[5].data() + size_t(col & 3) * 4096, 4096) != 0 ||
                std::memcmp(got[6].data() + size_t(col) * 512, got[6].data() + size_t(col & 3) * 512, 512) != 0)
              return strf("row-exact: column %u differs from column %u", col, col & 3);
      }
      return "";
    };
    return p;
  };
}

// ======================================================================================================================================
// mtp_hc_up
// ======================================================================================================================================
struct PcHcUp {
  uint64_t w, lo, R, rinv, gamma, x, xq, xd, xs;
  uint32_t lo_stride, pad;
};
static_assert(sizeof(PcHcUp) == 80, "mtp_hc_up push block");

void define_hc_up(KernelDef& k) {
  k.doc = "MTP hyper-connection / head-mixer second half with a Q4_K up projection: silu(lo/4) -> act32 -> G, x = 1/4 sum_s sigmoid(G) xn, act32 of x";
  k.spec_axis("cols", 1, {1, 2, 3, 4, 8}, 1);
  k.spec_axis("layout", 5, {0}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "rowexact", "rowmix"};
  k.parity_shapes = {Params{{"stride", 260}}, Params{{"stride", 256}}};
  k.bench_shapes = {Params{{"stride", 260}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols"), stride = c.shape.u32("stride");
    Rng wr(555 + stride);
    std::vector<uint8_t> W = gen_blocks(kQ4K, "random", 8192, 256, wr);
    std::vector<float> gamma(8192);
    for (auto& g : gamma) g = static_cast<float>(wr.uniform(0.2, 3.0));
    std::vector<float> R(size_t(cols) * 8192), lo(size_t(cols) * stride, 0.0f);
    for (uint32_t col = 0; col < cols; ++col) {
      const bool fixed = col == 0 && (c.kind != "random");
      Rng cr(fixed || c.kind == "rowexact" ? 77 : c.rng.u64());
      for (int i = 0; i < 8192; ++i) R[size_t(col) * 8192 + i] = static_cast<float>(cr.normal());
      for (uint32_t i = 0; i < 256; ++i) lo[size_t(col) * stride + i] = static_cast<float>(cr.normal() * 6.0);
      for (uint32_t i = 256; i < stride; ++i) lo[size_t(col) * stride + i] = static_cast<float>(cr.normal());
    }
    // rinv as hc_down publishes it: 1 / sqrt(mean(R_s^2) + eps)
    std::vector<float> rinv(size_t(cols) * 4);
    for (uint32_t col = 0; col < cols; ++col)
      for (int s = 0; s < 4; ++s) {
        double ss = 0;
        for (int i = 0; i < 2048; ++i) ss += double(R[size_t(col) * 8192 + s * 2048 + i]) * R[size_t(col) * 8192 + s * 2048 + i];
        rinv[col * 4 + s] = 1.0f / std::sqrt(static_cast<float>(ss / 2048.0) + 9.999999974752427e-07f);
      }
    Problem p;
    p.bufs.push_back(BufferSpec{"w", Role::Weights, W.size(), W});
    p.bufs.push_back(BufferSpec{"lo", Role::Input, lo.size() * 4, raw(lo.data(), lo.size() * 4)});
    p.bufs.push_back(BufferSpec{"R", Role::Input, R.size() * 4, raw(R.data(), R.size() * 4)});
    p.bufs.push_back(BufferSpec{"rinv", Role::Input, rinv.size() * 4, raw(rinv.data(), rinv.size() * 4)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, gamma.size() * 4, raw(gamma.data(), gamma.size() * 4)});
    p.bufs.push_back(BufferSpec{"x", Role::Output, size_t(cols) * 2048 * 4, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, size_t(cols) * 2048, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, size_t(cols) * 64 * 4, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, size_t(cols) * 128 * 4, {}});
    p.weight_bytes = 8192ull * 144;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcHcUp{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], stride, 0}, 64)};
    };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    auto Wk = std::make_shared<std::vector<uint8_t>>(std::move(W));
    auto gm = std::make_shared<std::vector<float>>(gamma);
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      const float* lop = reinterpret_cast<const float*>(host[1].data());
      const float* Rp = reinterpret_cast<const float*>(host[2].data());
      const float* rv = reinterpret_cast<const float*>(host[3].data());
      const float* xg = reinterpret_cast<const float*>(got[5].data());
      const int8_t* q = reinterpret_cast<const int8_t*>(got[6].data());
      const float* d = reinterpret_cast<const float*>(got[7].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[8].data());
      for (uint32_t col = 0; col < cols; ++col) {
        std::vector<float> l(256);
        for (int i = 0; i < 256; ++i) l[i] = static_cast<float>(silu_d(double(lop[size_t(col) * stride + i]) * 0.25));
        Act32 a = act32_quantize(l.data(), 256);
        std::vector<float> ldq(256);
        act32_dequantize(a, ldq.data());
        std::vector<double> xr(2048), tol(2048, 0.0);
        std::vector<double> G(8192), GA(8192);
        for (int r = 0; r < 8192; ++r) {
          double ab = 0;
          G[r] = ref_row(kQ4K, Wk->data() + size_t(r) * 144, 256, ldq, ab);
          GA[r] = ab;
        }
        for (int i = 0; i < 2048; ++i) {
          double sum = 0, t = 0;
          for (int st = 0; st < 4; ++st) {
            const double xn = double((Rp[size_t(col) * 8192 + st * 2048 + i] * rv[col * 4 + st]) * (*gm)[st * 2048 + i]);
            const double sg = 1.0 / (1.0 + std::exp(-G[st * 2048 + i]));
            sum += xn * sg;
            t += std::fabs(xn) * sg * (1.0 - sg) * 2e-5 * GA[st * 2048 + i] + std::fabs(xn) * 1e-6;
          }
          xr[i] = 0.25 * sum;
          tol[i] = 0.25 * t + 1e-7;
          if (std::fabs(double(xg[size_t(col) * 2048 + i]) - xr[i]) > tol[i] + 1e-6 * std::fabs(xr[i]))
            return strf("column %u x[%d] = %.9g, reference %.9g (tol %.3g)", col, i, double(xg[size_t(col) * 2048 + i]), xr[i], tol[i]);
        }
        for (uint32_t b = 0; b < 64; ++b) {
          const size_t fb = size_t(col) * 64 + b;
          std::vector<double> hv(32), tv(32);
          for (int i = 0; i < 32; ++i) { hv[i] = double(xg[size_t(col) * 2048 + b * 32 + i]); tv[i] = 1e-7; }   // act32 of the kernel's own float x
          std::string m = check_block(hv.data(), tv.data(), q + fb * 32, d[fb], s[2 * fb], s[2 * fb + 1], strf("column %u act32 block %u", col, b));
          if (!m.empty()) return m;
        }
      }
      if (c.kind == "rowexact" || c.kind == "rowmix") {
        std::vector<uint8_t> w;
        w.insert(w.end(), got[5].data(), got[5].data() + 2048 * 4);
        w.insert(w.end(), got[6].data(), got[6].data() + 2048);
        w.insert(w.end(), got[7].data(), got[7].data() + 256);
        w.insert(w.end(), got[8].data(), got[8].data() + 512);
        std::string res = iq::golden_compare(strf("mtp_hc_up/%s/%u", c.kind.c_str(), stride), w);
        if (!res.empty()) return res + strf(" (cols %u)", cols);
        if (c.kind == "rowexact")
          for (uint32_t col = 1; col < cols; ++col)
            if (std::memcmp(got[5].data() + size_t(col) * 8192, got[5].data(), 8192) != 0) return strf("row-exact: column %u differs from column 0", col);
      }
      return "";
    };
    return p;
  };
}

// ======================================================================================================================================
// mtp_moe_gu
// ======================================================================================================================================
struct PcGu {
  uint64_t gate, up, xq, xd, xs, logits, ids, wts, hq, hd, hs;
  uint32_t stride, pad;
};
static_assert(sizeof(PcGu) == 96, "mtp_moe_gu push block");
constexpr uint32_t kRows = 512, kK = 2048;

void define_gu(KernelDef& k) {
  k.doc = "blk.40 routed experts gate/up (8 of 256 Q4_K experts of 512 x 2048) + SwiGLU + act32 with the redundant top-8 router prologue";
  k.spec_axis("layout", 5, {0}, 0);
  k.info_axis("cols", {1, 2, 4, 8}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "rowexact", "rowmix"};
  k.parity_shapes = {Params{{"nexp", 8}}, Params{{"nexp", 16}}};
  k.bench_shapes = {Params{{"nexp", 24}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols"), nexp = c.shape.u32("nexp");
    Rng wr(31337 + nexp);
    std::vector<uint8_t> gate = gen_blocks(kQ4K, "random", uint64_t(nexp) * kRows, kK, wr), up = gen_blocks(kQ4K, "random", uint64_t(nexp) * kRows, kK, wr);
    std::vector<float> x(size_t(cols) * kK), logits(size_t(cols) * 256, -100.0f);
    for (uint32_t col = 0; col < cols; ++col) {
      const bool fixed = col == 0 && c.kind != "random";
      Rng cr(fixed || c.kind == "rowexact" ? 99 : c.rng.u64());
      for (uint32_t i = 0; i < kK; ++i) x[size_t(col) * kK + i] = static_cast<float>(cr.normal());
      for (uint32_t e = 0; e < nexp; ++e) logits[size_t(col) * 256 + e] = static_cast<float>(cr.normal() * 2.0);
    }
    iq::ActCols act = iq::pack_cols(x, kK, cols);
    Problem p;
    p.bufs.push_back(BufferSpec{"gate", Role::Weights, gate.size(), gate});
    p.bufs.push_back(BufferSpec{"up", Role::Weights, up.size(), up});
    p.bufs.push_back(BufferSpec{"xq", Role::Input, act.q.size(), iq::bytes_of(act.q)});
    p.bufs.push_back(BufferSpec{"xd", Role::Input, act.d.size() * 4, iq::bytes_of(act.d)});
    p.bufs.push_back(BufferSpec{"xs", Role::Input, act.s.size() * 4, iq::bytes_of(act.s)});
    p.bufs.push_back(BufferSpec{"logits", Role::Input, logits.size() * 4, iq::bytes_of(logits)});
    p.bufs.push_back(BufferSpec{"ids", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"wts", Role::Output, size_t(cols) * 32, {}});
    p.bufs.push_back(BufferSpec{"hq", Role::Output, size_t(cols) * 8 * 512, {}});
    p.bufs.push_back(BufferSpec{"hd", Role::Output, size_t(cols) * 8 * 16 * 4, {}});
    p.bufs.push_back(BufferSpec{"hs", Role::Output, size_t(cols) * 8 * 32 * 4, {}});
    p.checks = {Check{6, Elem::U32, 0, 0}, Check{7, Elem::F32, 1e-30, 5e-6}};
    p.weight_bytes = 2ull * 8 * kRows * 1152 * cols;
    const uint32_t stride = kRows * 1152;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcGu{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], stride, 0}, 16, 8 * cols)};
    };
    auto lg = std::make_shared<std::vector<float>>(logits);
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      for (int b : {6, 7}) out.expected[b].resize(size_t(cols) * 32);
      uint32_t* ids = reinterpret_cast<uint32_t*>(out.expected[6].data());
      float* w = reinterpret_cast<float*>(out.expected[7].data());
      for (uint32_t cc = 0; cc < cols; ++cc) ref_route(&(*lg)[size_t(cc) * 256], ids + cc * 8, w + cc * 8);
    };
    auto G = std::make_shared<std::vector<uint8_t>>(std::move(gate)), U = std::make_shared<std::vector<uint8_t>>(std::move(up));
    auto xdeq = std::make_shared<std::vector<float>>(act.deq);
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const int8_t* hq = reinterpret_cast<const int8_t*>(got[8].data());
      const float* hd = reinterpret_cast<const float*>(got[9].data());
      const int32_t* hs = reinterpret_cast<const int32_t*>(got[10].data());
      for (uint32_t cc = 0; cc < cols; ++cc) {
        uint32_t ids[8];
        float w[8];
        ref_route(&(*lg)[size_t(cc) * 256], ids, w);
        std::vector<float> xd(xdeq->begin() + size_t(cc) * kK, xdeq->begin() + size_t(cc + 1) * kK);
        for (int sl = 0; sl < 8; ++sl) {
          std::vector<double> h(kRows), tol(kRows);
          for (uint32_t r = 0; r < kRows; ++r) {
            double ga, ua;
            const size_t ro = (size_t(ids[sl]) * kRows + r) * 1152;
            const double g = ref_row(kQ4K, G->data() + ro, kK, xd, ga), u = ref_row(kQ4K, U->data() + ro, kK, xd, ua);
            h[r] = silu_d(g) * u;
            tol[r] = 1.1 * std::fabs(u) * 2e-5 * ga + std::fabs(silu_d(g)) * 2e-5 * ua + 1e-30;
          }
          for (uint32_t b = 0; b < 16; ++b) {
            const size_t fb = size_t(cc * 8 + sl) * 16 + b;
            std::string m = check_block(&h[b * 32], &tol[b * 32], hq + fb * 32, hd[fb], hs[2 * fb], hs[2 * fb + 1], strf("column %u slot %d block %u", cc, sl, b));
            if (!m.empty()) return m;
          }
        }
      }
      if (c.kind == "rowexact" || c.kind == "rowmix") {
        auto col_words = [&](uint32_t cc) {
          std::vector<uint8_t> v;
          auto add = [&](const uint8_t* p0, size_t n) { v.insert(v.end(), p0, p0 + n); };
          add(got[6].data() + cc * 32, 32);
          add(got[7].data() + cc * 32, 32);
          add(got[8].data() + size_t(cc) * 8 * 512, 8 * 512);
          add(got[9].data() + size_t(cc) * 8 * 64, 8 * 64);
          add(got[10].data() + size_t(cc) * 8 * 128, 8 * 128);
          return v;
        };
        const std::vector<uint8_t> w0 = col_words(0);
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc)
            if (col_words(cc) != w0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
        std::string r = iq::golden_compare(strf("mtp_moe_gu/%s/%u", c.kind.c_str(), nexp), w0);
        if (!r.empty()) return r + strf(" (cols %u)", cols);
      }
      return "";
    };
    return p;
  };
}

// ======================================================================================================================================
// mtp_moe_down
// ======================================================================================================================================
struct PcDown {
  uint64_t down, ids, wts, hq, hd, hs, y;
  uint32_t stride, pad;
};
static_assert(sizeof(PcDown) == 64, "mtp_moe_down push block");

void define_down(KernelDef& k) {
  k.doc = "blk.40 routed experts down projection (8 of 256 Q4_K experts of 2048 x 512), slot-ordered accumulation of w_s * (W_s . hid_s)";
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.spec_axis("layout", 5, {0}, 0);
  k.info_axis("cols", {1, 2, 4, 8}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "rowexact", "rowmix"};
  k.parity_shapes = {Params{{"nexp", 16}}};
  k.bench_shapes = {Params{{"nexp", 24}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.variant.u32("cols"), nexp = c.shape.u32("nexp"), wg = c.variant.u32("wg");
    Rng wr(777 + nexp);
    std::vector<uint8_t> down = gen_blocks(kQ4K, "random", uint64_t(nexp) * 2048, 512, wr);
    std::vector<uint32_t> ids(size_t(cols) * 8);
    std::vector<float> wts(size_t(cols) * 8);
    std::vector<float> hid(size_t(cols) * 8 * 512);
    for (uint32_t col = 0; col < cols; ++col) {
      const bool fixed = col == 0 && c.kind != "random";
      Rng cr(fixed || c.kind == "rowexact" ? 5150 : c.rng.u64());
      std::vector<uint32_t> perm(nexp);
      std::iota(perm.begin(), perm.end(), 0u);
      for (uint32_t i = nexp - 1; i > 0; --i) std::swap(perm[i], perm[cr.below(i + 1)]);
      double sum = 0;
      for (int s = 0; s < 8; ++s) { ids[col * 8 + s] = perm[s]; wts[col * 8 + s] = static_cast<float>(std::exp(-0.4 * s) * cr.uniform(0.5, 1.0)); sum += wts[col * 8 + s]; }
      for (int s = 0; s < 8; ++s) wts[col * 8 + s] = static_cast<float>(wts[col * 8 + s] / sum);
      for (int i = 0; i < 8 * 512; ++i) hid[size_t(col) * 8 * 512 + i] = static_cast<float>(cr.normal() * 1.5);
    }
    // act32 of the (cols * 8) hidden columns of 512
    iq::ActCols act = iq::pack_cols(hid, 512, size_t(cols) * 8);
    Problem p;
    p.bufs.push_back(BufferSpec{"down", Role::Weights, down.size(), down});
    p.bufs.push_back(BufferSpec{"ids", Role::Input, ids.size() * 4, iq::bytes_of(ids)});
    p.bufs.push_back(BufferSpec{"wts", Role::Input, wts.size() * 4, iq::bytes_of(wts)});
    p.bufs.push_back(BufferSpec{"hq", Role::Input, act.q.size(), iq::bytes_of(act.q)});
    p.bufs.push_back(BufferSpec{"hd", Role::Input, act.d.size() * 4, iq::bytes_of(act.d)});
    p.bufs.push_back(BufferSpec{"hs", Role::Input, act.s.size() * 4, iq::bytes_of(act.s)});
    p.bufs.push_back(BufferSpec{"y", Role::Output, size_t(cols) * 2048 * 4, {}});
    p.weight_bytes = 8ull * 2048 * 288 * cols;
    const uint32_t stride = 2048 * 288;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcDown{a[0], a[1], a[2], a[3], a[4], a[5], a[6], stride, 0}, 2048 / (wg / 8), cols)};
    };
    auto D = std::make_shared<std::vector<uint8_t>>(std::move(down));
    auto xdeq = std::make_shared<std::vector<float>>(act.deq);
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[6].assign(size_t(cols) * 2048 * 4, 0);
      out.tol[6].assign(size_t(cols) * 2048, 0.0);
      float* y = reinterpret_cast<float*>(out.expected[6].data());
      for (uint32_t cc = 0; cc < cols; ++cc)
        for (uint32_t r = 0; r < 2048; ++r) {
          double acc = 0, ab = 0;
          for (int s = 0; s < 8; ++s) {
            std::vector<float> xd((*xdeq).begin() + (size_t(cc) * 8 + s) * 512, (*xdeq).begin() + (size_t(cc) * 8 + s + 1) * 512);
            double a1;
            const double v = ref_row(kQ4K, D->data() + (size_t(ids[cc * 8 + s]) * 2048 + r) * 288, 512, xd, a1);
            acc += double(wts[cc * 8 + s]) * v;
            ab += std::fabs(double(wts[cc * 8 + s])) * a1;
          }
          y[size_t(cc) * 2048 + r] = static_cast<float>(acc);
          out.tol[6][size_t(cc) * 2048 + r] = 2e-5 * ab + 1e-30;
        }
    };
    p.checks = {Check{6, Elem::F32, 1e-30, 0.0}};
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (c.kind == "rowexact" || c.kind == "rowmix") {
        auto col_words = [&](uint32_t cc) { return std::vector<uint8_t>(got[6].data() + size_t(cc) * 8192, got[6].data() + size_t(cc + 1) * 8192); };
        const std::vector<uint8_t> w0 = col_words(0);
        if (c.kind == "rowexact")
          for (uint32_t cc = 1; cc < cols; ++cc)
            if (col_words(cc) != w0) return strf("row-exact: column %u differs from column 0 although the inputs are identical", cc);
        std::string r = iq::golden_compare(strf("mtp_moe_down/%s/%u", c.kind.c_str(), nexp), w0);
        if (!r.empty()) return r + strf(" (cols %u wg %u)", cols, wg);
      }
      return "";
    };
    return p;
  };
}

// ======================================================================================================================================
// mtp_pick
// ======================================================================================================================================
struct PcPick {
  uint64_t lst_id, lst_val, ids, out;
  uint32_t nwg, step;
  uint64_t samp;
};
static_assert(sizeof(PcPick) == 48, "mtp_pick push block");

void define_pick(KernelDef& k) {
  k.doc = "merge of the head's per-workgroup top-2 lists: best row, margin, slot -> token id (ties: lower token id)";
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "noise"};
  k.parity_shapes = {Params{{"nwg", 1}}, Params{{"nwg", 40}}, Params{{"nwg", 48}}, Params{{"nwg", 64}}, Params{{"nwg", 7}}};
  k.bench_shapes = {Params{{"nwg", 48}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t nwg = c.shape.u32("nwg"), rows = 1024 * nwg, step = c.rng.below(4);
    const bool adv = c.kind == "adversarial";
    std::vector<uint32_t> tokid(rows);
    std::iota(tokid.begin(), tokid.end(), 100u);
    for (uint32_t i = rows - 1; i > 0; --i) std::swap(tokid[i], tokid[c.rng.below(i + 1)]);
    std::vector<uint32_t> lid(size_t(nwg) * 20, 0xFFFFFFFFu);
    std::vector<float> lval(size_t(nwg) * 20, -INFINITY);
    for (uint32_t wg = 0; wg < nwg; ++wg) {
      float v0 = adv ? float(c.rng.below(3)) : static_cast<float>(c.rng.normal() * 3), v1 = adv ? float(c.rng.below(3)) : static_cast<float>(c.rng.normal() * 3);
      if (v1 > v0) std::swap(v0, v1);
      const uint32_t s0 = wg * 1024 + c.rng.below(512), s1 = wg * 1024 + 512 + c.rng.below(512);
      lid[wg * 20] = s0; lval[wg * 20] = v0;
      if (!(wg == 3 && adv)) { lid[wg * 20 + 1] = s1; lval[wg * 20 + 1] = v1; }
    }
    Problem p;
    p.bufs.push_back(BufferSpec{"lst_id", Role::Input, lid.size() * 4, iq::bytes_of(lid)});
    p.bufs.push_back(BufferSpec{"lst_val", Role::Input, lval.size() * 4, iq::bytes_of(lval)});
    p.bufs.push_back(BufferSpec{"ids", Role::Input, tokid.size() * 4, iq::bytes_of(tokid)});
    p.bufs.push_back(BufferSpec{"out", Role::Output, 5 * 32, {}});
    const bool noisy = c.kind == "noise";
    const float na = 0.8f;
    const uint32_t npos = 1000 + step;
    const uint64_t nseed = 0x123456789ABCDEF0ull + c.rng.below(1000);
    std::vector<uint32_t> srec(5 * 8, 0u);
    if (noisy) {
      uint32_t abits;
      std::memcpy(&abits, &na, 4);
      srec[step * 8 + 0] = 1u; srec[step * 8 + 1] = abits; srec[step * 8 + 2] = npos;
      srec[step * 8 + 3] = uint32_t(nseed); srec[step * 8 + 4] = uint32_t(nseed >> 32);
      p.bufs.push_back(BufferSpec{"samp", Role::Input, srec.size() * 4, iq::bytes_of(srec)});
    }
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcPick{a[0], a[1], a[2], a[3], nwg, step, noisy ? a[4] : 0ull}, 1)}; };
    std::vector<uint32_t> expw(6);
    {
      struct Cand { float v; uint32_t slot, tok; };
      std::vector<Cand> cs;
      for (uint32_t wg = 0; wg < nwg; ++wg)
        for (int e = 0; e < 2; ++e)
          if (lid[wg * 20 + e] != 0xFFFFFFFFu) {
            const uint32_t tk = tokid[lid[wg * 20 + e]];
            const float x = lval[wg * 20 + e];
            cs.push_back({noisy ? std::fmaf(x, na, rue::gumbel::gumbel(nseed, npos, tk)) : x, lid[wg * 20 + e], tk});
          }
      std::sort(cs.begin(), cs.end(), [](const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.tok < b.tok); });
      auto fb = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
      expw = {cs[0].tok, fb(cs[0].v - cs[1].v), fb(cs[0].v), cs[0].slot, cs[1].tok, fb(cs[1].v)};
    }
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const uint32_t* o = reinterpret_cast<const uint32_t*>(got[3].data()) + step * 8;
      for (int i = 0; i < 6; ++i)
        if (o[i] != expw[i]) return strf("record word %d: %08x, expected %08x (step %u, nwg %u)", i, o[i], expw[i], step, nwg);
      return "";
    };
    return p;
  };
}

}  // namespace

RUE_KERNEL(mtp_in) { define_in(k); }
RUE_KERNEL(mtp_hc_up) { define_hc_up(k); }
RUE_KERNEL(mtp_moe_gu) { define_gu(k); }
RUE_KERNEL(mtp_moe_down) { define_down(k); }
RUE_KERNEL(mtp_pick) { define_pick(k); }
