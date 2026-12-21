// nc_idx_score: Mistral 5 Nano MQA layer, the cache write of this token (K, V, LayerNorm'd indexer key) and the lightning
// indexer scores (GLSL glsl/nc_idx_score.comp). BIT-EXACT against nc::layer_norm (key, eps 1e-6, gamma, beta) -> f16 and
// nc::indexer_scores (4 heads x 128, w = indexer_proj x * 1/sqrtf(512), no mask) over the f16 cache keys; the K / V rows are
// f32 -> f16 round to nearest even. The whole cache buffers are compared (the old cells must stay untouched).
// Data kinds: random; ties (90 % of the cells share one of 6 keys, one of which every query head sees with a negative dot:
// many exactly equal scores and many exact zeros, the case the top-k tie handling is for); adversarial (raw keys from 1e-20
// to 1e12 and near-constant ones, large indexer weights of both signs).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/nc_attn_common.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::ncattn;

namespace {
struct PC {
  uint64_t iq, iw, ikraw, kraw, vraw, lnw, ikc, kc, vc, score;
  uint32_t pos0, score_stride, ik_row_bytes, kv_row_bytes, cols, cells_per_wg, do_score, pad0;
  float wscale, eps, one, zero;
};
enum { B_IQ, B_IW, B_IKRAW, B_KRAW, B_VRAW, B_LNW, B_IKC, B_KC, B_VC, B_SCORE };
constexpr uint32_t kIdxDim = 128, kIdxHeads = 4, kCellsPerWg = 128;
constexpr float kEps = 1e-6f;

// lane-interleaved position of key element e (see the shader)
inline uint32_t ik_pos(uint32_t e) { return (e & 15u) * 8u + (e >> 6) * 4u + ((e >> 4) & 3u); }

struct IdxData {
  uint32_t n = 0, ncols = 1, rows = 0, stride = 0;
  bool score = true;
  std::vector<float> iq, iw, ikraw, kraw, vraw, lnw;
  std::vector<uint16_t> keys;    // [rows][128] natural order, f16 bits: old cells from the generator, new cells as the reference writes them
  std::vector<uint8_t> ikc0, kc0, vc0;   // initial cache bytes (old cells)
};

std::vector<float> ln_f16(const IdxData& d, const float* raw) {
  std::vector<float> y(kIdxDim);
  rue::ref::nc::layer_norm(raw, y.data(), kIdxDim, kEps, d.lnw.data(), d.lnw.data() + kIdxDim);
  for (auto& x : y) x = f16r(x);
  return y;
}
}  // namespace

RUE_KERNEL(nc_idx_score) {
  k.doc = "Mistral 5 Nano lightning indexer: cache write (K, V, LayerNorm'd key) + scores sum_h relu(q_h.k) w_h over every cell, bit-exact with nc_ops";
  k.subgroup_axis("wave", {32}, 32);
  auto s = [](int64_t n, int64_t ncols, int64_t score) { return Params{{"n", n}, {"ncols", ncols}, {"score", score}}; };
  k.parity_shapes = {s(1, 1, 1), s(100, 1, 1), s(100, 1, 0), s(100, 3, 1), s(2048, 1, 0), s(2048, 1, 1), s(2049, 1, 1), s(2049, 2, 1),
                     s(40000, 1, 1), s(40000, 4, 1), s(131072, 1, 1), s(131072, 1, 0)};
  k.bench_shapes = {s(2048, 1, 0), s(4096, 1, 1), s(40000, 1, 1), s(131072, 1, 1)};
  k.kinds = {"random", "ties", "adversarial"};

  k.generate = [](const GenCtx& c) {
    auto d = std::make_shared<IdxData>();
    d->n = c.shape.u32("n");
    d->ncols = c.shape.u32("ncols");
    d->score = c.shape.get("score") != 0;
    d->rows = d->n + d->ncols - 1;
    d->stride = (d->rows + 63) / 64 * 64;
    const uint32_t pos0 = d->n - 1;
    const bool ties = c.kind == "ties", adv = c.kind == "adversarial";
    Rng r(hash_str(c.kind) ^ 0x1d5c ^ (static_cast<uint64_t>(d->rows) << 24));
    d->lnw.resize(2 * kIdxDim);
    for (uint32_t i = 0; i < kIdxDim; ++i) {
      d->lnw[i] = static_cast<float>(1.0 + 0.3 * r.normal());
      d->lnw[kIdxDim + i] = static_cast<float>(0.3 * r.normal());
    }
    FastNormal fn(r);
    auto raw_key = [&](float* x) {
      if (adv) {
        const uint32_t m = r.below(4);
        const double mag = m == 0 ? 1e-20 : m == 1 ? 1e12 : 1.0;
        const double base = r.normal() * 5.0;
        for (uint32_t e = 0; e < kIdxDim; ++e) x[e] = static_cast<float>(m == 3 ? base + 1e-6 * fn(r) : mag * fn(r));
      } else {
        for (uint32_t e = 0; e < kIdxDim; ++e) x[e] = static_cast<float>(2.0 * fn(r) + 0.5);
      }
    };
    // ties: a pool of 6 keys; the first one is seen with a negative dot by every query head
    std::vector<std::vector<float>> pool(6, std::vector<float>(kIdxDim));
    for (auto& pk : pool) raw_key(pk.data());
    std::vector<float> k0 = ln_f16(*d, pool[0].data());
    d->iq.resize(static_cast<size_t>(d->ncols) * kIdxHeads * kIdxDim);
    for (uint32_t cc = 0; cc < d->ncols; ++cc)
      for (uint32_t h = 0; h < kIdxHeads; ++h) {
        float* q = &d->iq[(static_cast<size_t>(cc) * kIdxHeads + h) * kIdxDim];
        for (uint32_t e = 0; e < kIdxDim; ++e) q[e] = static_cast<float>(r.normal() * (adv ? 4.0 : 1.0));
        if (ties) {   // q = noise orthogonal to k0 - 0.5 k0 / |k0|
          double kk = 0, qk = 0;
          for (uint32_t e = 0; e < kIdxDim; ++e) { kk += static_cast<double>(k0[e]) * k0[e]; qk += static_cast<double>(q[e]) * k0[e]; }
          for (uint32_t e = 0; e < kIdxDim; ++e) q[e] = static_cast<float>(q[e] - (qk / kk) * k0[e] - 0.5 * k0[e] / std::sqrt(kk));
        }
      }
    d->iw.resize(static_cast<size_t>(d->ncols) * kIdxHeads);
    for (auto& x : d->iw) x = static_cast<float>(r.normal() * (adv ? 1000.0 : 8.0));
    d->ikraw.resize(static_cast<size_t>(d->ncols) * kIdxDim);
    d->kraw.resize(static_cast<size_t>(d->ncols) * kDim);
    d->vraw.resize(d->kraw.size());
    for (uint32_t cc = 0; cc < d->ncols; ++cc) {
      if (ties && r.below(10) != 0) std::memcpy(&d->ikraw[static_cast<size_t>(cc) * kIdxDim], pool[r.below(6)].data(), kIdxDim * 4);
      else raw_key(&d->ikraw[static_cast<size_t>(cc) * kIdxDim]);
    }
    for (auto& x : d->kraw) x = static_cast<float>(r.normal() * (adv ? 3e4 : 1.0));
    for (auto& x : d->vraw) x = static_cast<float>(r.normal() * (adv ? 1e-6 : 1.0));   // adversarial: f16 denormals
    // old cells: keys LayerNorm'd on the CPU (as the kernel wrote them at their own step), K / V random f16
    d->keys.resize(static_cast<size_t>(d->rows) * kIdxDim);
    d->ikc0.assign(static_cast<size_t>(pos0) * 256, 0);
    d->kc0.resize(static_cast<size_t>(pos0) * 512);
    d->vc0.resize(d->kc0.size());
    std::vector<float> raws(static_cast<size_t>(pos0) * kIdxDim);   // drawn in order, normalized on several threads
    for (uint32_t i = 0; i < pos0; ++i) {
      float* raw = &raws[static_cast<size_t>(i) * kIdxDim];
      if (ties && r.below(10) != 0) std::memcpy(raw, pool[r.below(6)].data(), kIdxDim * 4);
      else raw_key(raw);
    }
    par_for((pos0 + 4095) / 4096, [&](uint32_t blk) {
      for (uint32_t i = blk * 4096; i < std::min(pos0, blk * 4096 + 4096); ++i) {
        const std::vector<float> y = ln_f16(*d, &raws[static_cast<size_t>(i) * kIdxDim]);
        for (uint32_t e = 0; e < kIdxDim; ++e) {
          const uint16_t hb = f32_to_f16(y[e]);
          d->keys[static_cast<size_t>(i) * kIdxDim + e] = hb;
          std::memcpy(&d->ikc0[static_cast<size_t>(i) * 256 + ik_pos(e) * 2], &hb, 2);
        }
      }
    });
    std::vector<float>().swap(raws);
    {
      std::vector<uint16_t> kv(static_cast<size_t>(pos0) * kDim);
      for (auto& x : kv) x = f32_to_f16(fn(r));
      std::memcpy(d->kc0.data(), kv.data(), d->kc0.size());
      for (auto& x : kv) x = f32_to_f16(fn(r));
      std::memcpy(d->vc0.data(), kv.data(), d->vc0.size());
    }
    // the new cells, as the kernel must write them
    for (uint32_t cc = 0; cc < d->ncols; ++cc) {
      const std::vector<float> y = ln_f16(*d, &d->ikraw[static_cast<size_t>(cc) * kIdxDim]);
      for (uint32_t e = 0; e < kIdxDim; ++e) d->keys[static_cast<size_t>(pos0 + cc) * kIdxDim + e] = f32_to_f16(y[e]);
    }

    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("iq", Role::Input, d->iq.size() * 4, bytes_of(d->iq));
    add("iw", Role::Input, d->iw.size() * 4, bytes_of(d->iw));
    add("ikraw", Role::Input, d->ikraw.size() * 4, bytes_of(d->ikraw));
    add("kraw", Role::Input, d->kraw.size() * 4, bytes_of(d->kraw));
    add("vraw", Role::Input, d->vraw.size() * 4, bytes_of(d->vraw));
    add("lnw", Role::Input, d->lnw.size() * 4, bytes_of(d->lnw));
    add("ikc", Role::Output, static_cast<size_t>(d->rows) * 256, d->ikc0);
    add("kc", Role::Output, static_cast<size_t>(d->rows) * 512, d->kc0);
    add("vc", Role::Output, static_cast<size_t>(d->rows) * 512, d->vc0);
    add("score", Role::Output, static_cast<size_t>(d->ncols) * d->stride * 4, {});
    const float wscale = 1.0f / std::sqrt(static_cast<float>(kIdxDim * kIdxHeads));
    p.launches = [d, wscale](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.iq = a[B_IQ]; pc.iw = a[B_IW]; pc.ikraw = a[B_IKRAW]; pc.kraw = a[B_KRAW]; pc.vraw = a[B_VRAW]; pc.lnw = a[B_LNW];
      pc.ikc = a[B_IKC]; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.score = a[B_SCORE];
      pc.pos0 = d->n - 1;
      pc.score_stride = d->stride;
      pc.ik_row_bytes = 256;
      pc.kv_row_bytes = 512;
      pc.cols = d->ncols;
      pc.cells_per_wg = kCellsPerWg;
      pc.do_score = d->score ? 1 : 0;
      pc.wscale = wscale;
      pc.eps = kEps;
      pc.one = 1.0f;
      pc.zero = 0.0f;
      const uint32_t gx = d->score ? (d->rows + kCellsPerWg - 1) / kCellsPerWg : 1;
      return std::vector<Launch>{Launch::make(pc, gx, d->ncols)};
    };
    auto ref = std::make_shared<std::vector<float>>();
    p.reference = [d, wscale, ref](const Blobs& host, unsigned, Reference& out) {
      const uint32_t pos0 = d->n - 1;
      std::vector<uint8_t> ikc = host[B_IKC], kc = host[B_KC], vc = host[B_VC];
      for (uint32_t cc = 0; cc < d->ncols; ++cc) {
        const uint32_t cell = pos0 + cc;
        for (uint32_t e = 0; e < kIdxDim; ++e) std::memcpy(&ikc[static_cast<size_t>(cell) * 256 + ik_pos(e) * 2], &d->keys[static_cast<size_t>(cell) * kIdxDim + e], 2);
        for (uint32_t e = 0; e < kDim; ++e) {
          const uint16_t kb = f32_to_f16(d->kraw[static_cast<size_t>(cc) * kDim + e]), vb = f32_to_f16(d->vraw[static_cast<size_t>(cc) * kDim + e]);
          std::memcpy(&kc[static_cast<size_t>(cell) * 512 + e * 2], &kb, 2);
          std::memcpy(&vc[static_cast<size_t>(cell) * 512 + e * 2], &vb, 2);
        }
      }
      out.expected[B_IKC] = ikc;
      out.expected[B_KC] = kc;
      out.expected[B_VC] = vc;
      std::vector<uint8_t> sb = host[B_SCORE];
      if (d->score) {
        std::vector<float> keys(static_cast<size_t>(d->rows) * kIdxDim);
        for (size_t i = 0; i < keys.size(); ++i) keys[i] = f16_to_f32(d->keys[i]);
        for (uint32_t cc = 0; cc < d->ncols; ++cc) {
          const uint32_t nc = d->n + cc;
          float w[kIdxHeads];
          for (uint32_t h = 0; h < kIdxHeads; ++h) w[h] = d->iw[cc * kIdxHeads + h] * wscale;
          std::vector<float> sc(nc);
          par_for((nc + 4095) / 4096, [&](uint32_t blk) {   // cells are independent: blocks of 4096 on several threads
            const uint32_t c0 = blk * 4096, c1 = std::min(nc, c0 + 4096);
            rue::ref::nc::indexer_scores(&d->iq[static_cast<size_t>(cc) * kIdxHeads * kIdxDim], kIdxHeads, kIdxDim, keys.data() + static_cast<size_t>(c0) * kIdxDim,
                                         static_cast<int>(c1 - c0), w, nullptr, sc.data() + c0);
          });
          std::memcpy(&sb[static_cast<size_t>(cc) * d->stride * 4], sc.data(), nc * 4);
        }
      }
      out.expected[B_SCORE] = sb;
      ref->assign(sb.size() / 4, 0.0f);
      std::memcpy(ref->data(), sb.data(), sb.size());
    };
    p.checks = {Check{B_SCORE, Elem::F32, 0.0, 0.0}, Check{B_IKC, Elem::U16, 0.0, 0.0}, Check{B_KC, Elem::U16, 0.0, 0.0}, Check{B_VC, Elem::U16, 0.0, 0.0}};
    p.validate = [d, ref](const Blobs&, const Blobs& got, unsigned) -> std::string {
      size_t first = 0;
      const size_t nd = bit_diffs(got[B_SCORE].data(), reinterpret_cast<const uint8_t*>(ref->data()), ref->size() * 4, &first);
      if (nd) return strf("%zu score words differ in their bits; first at %zu", nd, first);
      if (d->score) {   // how tie-heavy the data is (for the record): distinct values among column 0's scores
        std::vector<float> s0(ref->begin(), ref->begin() + d->n);
        std::sort(s0.begin(), s0.end());
        const size_t distinct = static_cast<size_t>(std::unique(s0.begin(), s0.end()) - s0.begin());
        const size_t zeros = static_cast<size_t>(std::count(ref->begin(), ref->begin() + d->n, 0.0f));
        if (d->n >= 2049) std::fprintf(stderr, "nc_idx_score n=%u: %zu distinct scores, %zu exact zeros\n", d->n, distinct, zeros);
      }
      return {};
    };
    p.weight_bytes = d->score ? static_cast<uint64_t>(d->rows) * 256 : 0;
    p.note = strf("n %u, %u column(s)%s", d->n, d->ncols, d->score ? "" : ", cache write only");
    return p;
  };
}
