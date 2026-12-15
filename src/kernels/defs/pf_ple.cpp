// pf_ple: the n-gram (PLE) injection of block 1 for a prefill chunk (GLSL: glsl/pf_ple.comp; maths docs/MODEL.md 4.5).
// Phases run as one chain per chunk: emb (Q8_0 rows -> f32), stats (gate, rg per token and stream), mix (R' = R + gv + conv), ring (history for the next chunk).
// The two BF16 projections (key = ple_key . emb, value = ple_value . emb) belong to the dense kernels (pf_mm_f): here key and value are inputs.
// Test: a sequence of T tokens at positions pos0 .. pos0 + T - 1 with a ring holding the history before pos0; `chunk` splits it into consecutive chunks
// (ring hand-over, tail chunk). Reference in double: the sequential definition (cin for every token, conv over the position-indexed history).
// Shape keys: T, pos0, chunk (0 = T). Variant: wg, rndbf (info: emb rounded to bf16).
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t rows, emb, rin, key, value, g_key, g_query, g_conv, conv_w, ring, gs, rout;
  uint32_t T, pos0, phase, rows_stride, nrows, pad0, pad1, pad2;
};
constexpr uint32_t kRing = 42, kRowBytes = 16 * 136;
enum { B_ROWS, B_EMB, B_R, B_KEY, B_VAL, B_GK, B_GQ, B_GC, B_CW, B_RING, B_GS, B_ROUT, B_N };

float q8_row_val(const uint8_t* rows, uint32_t t, uint32_t e) {
  const uint32_t hh = e >> 7, i = e & 127u, b = i >> 5;
  const uint8_t* blk = rows + static_cast<size_t>(t) * kRowBytes + hh * 136 + b * 34;
  uint16_t d;
  std::memcpy(&d, blk, 2);
  return f16_to_f32(d) * static_cast<float>(static_cast<int8_t>(blk[2 + (i & 31)]));
}
}  // namespace

RUE_KERNEL(pf_ple) {
  k.doc = "prefill chunk n-gram injection at block 1: Q8_0 n-gram rows -> f32, gate/rg stats, R += gv + conv (dilated causal conv over the position-indexed ring), ring write";
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.spec_axis("rndbf", 1, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"T", 1}, {"pos0", 0}, {"chunk", 0}}, Params{{"T", 5}, {"pos0", 0}, {"chunk", 0}}, Params{{"T", 12}, {"pos0", 0}, {"chunk", 0}},
                     Params{{"T", 30}, {"pos0", 7}, {"chunk", 0}}, Params{{"T", 60}, {"pos0", 100}, {"chunk", 0}}, Params{{"T", 70}, {"pos0", 100}, {"chunk", 16}},
                     Params{{"T", 50}, {"pos0", 0}, {"chunk", 4}}};
  k.bench_shapes = {Params{{"T", 2048}, {"pos0", 100}, {"chunk", 0}}, Params{{"T", 512}, {"pos0", 100}, {"chunk", 0}}, Params{{"T", 4096}, {"pos0", 100}, {"chunk", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), pos0 = c.shape.u32("pos0"), chunk = c.shape.get("chunk", 0) ? c.shape.u32("chunk") : T;
    const uint32_t wg = c.variant.u32("wg"), RB = c.variant.u32("rndbf"), ph = static_cast<uint32_t>(c.shape.get("ph", 15));   // ph: bit mask of phases to run (bench only)
    const bool adv = c.kind == "adversarial";
    Rng rng(c.rng.u64());
    std::vector<uint8_t> rows(static_cast<size_t>(T) * kRowBytes);
    for (uint32_t t = 0; t < T; ++t)
      for (int h = 0; h < 16; ++h)
        for (int b = 0; b < 4; ++b) {
          uint8_t* blk = &rows[static_cast<size_t>(t) * kRowBytes + h * 136 + b * 34];
          const uint16_t d = sane_scale(rng);
          std::memcpy(blk, &d, 2);
          for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(rng.u32() >> 24);
        }
    std::vector<float> R(static_cast<size_t>(T) * 8192), key(static_cast<size_t>(T) * 8192), val(static_cast<size_t>(T) * 2048);
    for (auto& x : R) x = static_cast<float>(rng.normal() * (adv ? 50.0 : 1.0));
    for (auto& x : key) x = static_cast<float>(rng.normal() * (adv ? 20.0 : 3.0));
    for (auto& x : val) x = static_cast<float>(rng.normal() * (adv ? 8.0 : 1.0));
    std::vector<float> gk(8192), gq(8192), gc(8192), ring0(static_cast<size_t>(kRing) * 8192, 0.f);
    for (auto& x : gk) x = static_cast<float>(rng.uniform(0.2, 2.0));
    for (auto& x : gq) x = static_cast<float>(rng.uniform(0.2, 2.0));
    for (auto& x : gc) x = static_cast<float>(rng.uniform(0.2, 2.0));
    std::vector<uint8_t> cw(8192 * 8);
    std::vector<float> cwf(8192 * 4);
    for (size_t i = 0; i < 8192 * 4; ++i) {
      const uint16_t h = f32_to_bf16(static_cast<float>(rng.normal() * 0.5));
      std::memcpy(&cw[2 * i], &h, 2);
      cwf[i] = bf16_to_f(h);
    }
    // history ring: cin values of the positions before pos0 (any values: random)
    for (int64_t p = std::max<int64_t>(0, static_cast<int64_t>(pos0) - 42); p < pos0; ++p)
      for (int i = 0; i < 8192; ++i) ring0[static_cast<size_t>(p % kRing) * 8192 + i] = static_cast<float>(rng.normal());
    auto exp_cin = std::make_shared<std::vector<float>>();     // cin of all tokens [T][8192] (float of the double result)
    auto exp_gs = std::make_shared<std::vector<float>>(static_cast<size_t>(T) * 8), exp_rout = std::make_shared<std::vector<float>>(R.size()), exp_emb = std::make_shared<std::vector<float>>(static_cast<size_t>(T) * 2048);
    auto tol_gs = std::make_shared<std::vector<double>>(exp_gs->size()), tol_rout = std::make_shared<std::vector<double>>(R.size());
    exp_cin->assign(static_cast<size_t>(T) * 8192, 0.f);
    for (uint32_t t = 0; t < T; ++t)
      for (uint32_t e = 0; e < 2048; ++e) {
        float v = q8_row_val(rows.data(), t, e);
        if (RB) v = round_bf16(v);
        (*exp_emb)[static_cast<size_t>(t) * 2048 + e] = v;
      }
    std::vector<double> cin(static_cast<size_t>(T) * 8192), gate(static_cast<size_t>(T) * 4), cinabs(static_cast<size_t>(T) * 8192);
    for (uint32_t t = 0; t < T; ++t)
      for (int s = 0; s < 4; ++s) {
        double sr = 0, sk = 0, st = 0, sv = 0;
        for (int i = 0; i < 2048; ++i) {
          const double r = R[static_cast<size_t>(t) * 8192 + s * 2048 + i], kk = key[static_cast<size_t>(t) * 8192 + s * 2048 + i], vv = val[static_cast<size_t>(t) * 2048 + i];
          sr += r * r; sk += kk * kk; sv += vv * vv;
          st += kk * gk[s * 2048 + i] * r * gq[s * 2048 + i];
        }
        const double rq = 1.0 / std::sqrt(sr / 2048.0 + kEps), rk = 1.0 / std::sqrt(sk / 2048.0 + kEps);
        const double a = rk * rq * st / std::sqrt(2048.0);
        const double sg = a > 0 ? 1.0 : (a < 0 ? -1.0 : 0.0);
        const double g = sigmoid(sg * std::sqrt(std::max(std::fabs(a), 1e-6)));
        const double rg = 1.0 / std::sqrt(g * g * sv / 2048.0 + kEps);
        gate[t * 4 + s] = g;
        (*exp_gs)[(t * 4 + s) * 2] = static_cast<float>(g);
        (*exp_gs)[(t * 4 + s) * 2 + 1] = static_cast<float>(rg);
        (*tol_gs)[(t * 4 + s) * 2] = 3e-6; (*tol_gs)[(t * 4 + s) * 2 + 1] = 3e-6 * rg;
        for (int i = 0; i < 2048; ++i) {
          const size_t ch = static_cast<size_t>(s) * 2048 + i;
          cin[static_cast<size_t>(t) * 8192 + ch] = (val[static_cast<size_t>(t) * 2048 + i] * g * rg) * gc[ch];
        }
      }
    for (size_t i = 0; i < cin.size(); ++i) (*exp_cin)[i] = static_cast<float>(cin[i]);
    auto cin_at = [&](int64_t t, size_t ch) -> double {
      if (t >= 0) return cin[static_cast<size_t>(t) * 8192 + ch];
      const int64_t p = static_cast<int64_t>(pos0) + t;
      return p < 0 ? 0.0 : static_cast<double>(ring0[static_cast<size_t>(p % kRing) * 8192 + ch]);
    };
    for (uint32_t t = 0; t < T; ++t)
      for (size_t ch = 0; ch < 8192; ++ch) {
        double acc = 0, ab = 0;
        for (int kk = 0; kk < 4; ++kk) { const double w = static_cast<double>(cwf[ch * 4 + kk]) * cin_at(static_cast<int64_t>(t) - 9 + 3 * kk, ch); acc += w; ab += std::fabs(w); }
        const double conv = silu(acc);
        const double gv = static_cast<double>(val[static_cast<size_t>(t) * 2048 + (ch & 2047)]) * gate[t * 4 + (ch >> 11)];
        const size_t e = static_cast<size_t>(t) * 8192 + ch;
        (*exp_rout)[e] = static_cast<float>(R[e] + (gv + conv));
        (*tol_rout)[e] = 1e-5 * (std::fabs(static_cast<double>(R[e])) + std::fabs(gv) + std::fabs(conv) + ab) + 2e-6;
      }
    std::vector<float> ring_final = ring0;
    const uint32_t nr = std::min<uint32_t>(T, kRing);
    for (uint32_t i = 0; i < nr; ++i) {
      const uint32_t tt = T - nr + i;
      for (int ch = 0; ch < 8192; ++ch) ring_final[static_cast<size_t>((pos0 + tt) % kRing) * 8192 + ch] = (*exp_cin)[static_cast<size_t>(tt) * 8192 + ch];
    }
    auto ring_tol = std::make_shared<std::vector<double>>(ring_final.size());
    for (size_t i = 0; i < ring_final.size(); ++i) (*ring_tol)[i] = 1e-5 * std::fabs(static_cast<double>(ring_final[i])) + 1e-6;

    Problem p;
    auto add = [&](const char* nm, Role r, size_t bytes, std::vector<uint8_t> init = {}) { p.bufs.push_back(BufferSpec{nm, r, bytes, std::move(init)}); };
    add("rows", Role::Input, rows.size(), rows);
    add("emb", Role::Output, static_cast<size_t>(T) * 2048 * 4);
    add("R", Role::Input, R.size() * 4, bytes_of(R));
    add("key", Role::Input, key.size() * 4, bytes_of(key));
    add("value", Role::Input, val.size() * 4, bytes_of(val));
    add("g_key", Role::Input, 8192 * 4, bytes_of(gk));
    add("g_query", Role::Input, 8192 * 4, bytes_of(gq));
    add("g_conv", Role::Input, 8192 * 4, bytes_of(gc));
    add("conv_w", Role::Input, cw.size(), cw);
    add("ring", Role::Output, ring0.size() * 4, bytes_of(ring0));
    add("gs", Role::Output, static_cast<size_t>(T) * 8 * 4);
    add("rout", Role::Output, R.size() * 4);
    p.barrier_between_launches = true;
    p.checks = {Check{B_EMB, Elem::F32, 0.0, 0.0}, Check{B_GS, Elem::F32, 1e-30, 0.0}, Check{B_ROUT, Elem::F32, 1e-30, 0.0}, Check{B_RING, Elem::F32, 1e-30, 0.0}};
    p.note = strf("T %u pos0 %u chunk %u wg %u rndbf %u", T, pos0, chunk, wg, RB);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      std::vector<Launch> out;
      for (uint32_t c0 = 0; c0 < T; c0 += chunk) {
        const uint32_t n = std::min(chunk, T - c0);
        PC pc{};
        pc.rows = a[B_ROWS] + static_cast<uint64_t>(c0) * kRowBytes;
        pc.emb = a[B_EMB] + static_cast<uint64_t>(c0) * 2048 * 4;
        pc.rin = a[B_R] + static_cast<uint64_t>(c0) * 8192 * 4;
        pc.key = a[B_KEY] + static_cast<uint64_t>(c0) * 8192 * 4;
        pc.value = a[B_VAL] + static_cast<uint64_t>(c0) * 2048 * 4;
        pc.g_key = a[B_GK]; pc.g_query = a[B_GQ]; pc.g_conv = a[B_GC]; pc.conv_w = a[B_CW]; pc.ring = a[B_RING];
        pc.gs = a[B_GS] + static_cast<uint64_t>(c0) * 8 * 4;
        pc.rout = a[B_ROUT] + static_cast<uint64_t>(c0) * 8192 * 4;
        pc.T = n; pc.pos0 = pos0 + c0; pc.rows_stride = kRowBytes; pc.nrows = std::min<uint32_t>(n, kRing);
        if (ph & 1) { pc.phase = 0; out.push_back(Launch::make(pc, (2048 + wg - 1) / wg, n)); }
        if (ph & 2) { pc.phase = 1; out.push_back(Launch::make(pc, (n * 4 + wg / 32 - 1) / (wg / 32))); }
        if (ph & 4) { pc.phase = 2; out.push_back(Launch::make(pc, (2048 + wg - 1) / wg, n)); }
        if (ph & 8) { pc.phase = 3; out.push_back(Launch::make(pc, (pc.nrows * 2048 + wg - 1) / wg)); }
      }
      return out;
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[B_EMB] = bytes_of(*exp_emb); out.tol[B_EMB].assign(exp_emb->size(), 0.0);
      out.expected[B_GS] = bytes_of(*exp_gs); out.tol[B_GS] = *tol_gs;
      out.expected[B_ROUT] = bytes_of(*exp_rout); out.tol[B_ROUT] = *tol_rout;
      out.expected[B_RING] = bytes_of(ring_final); out.tol[B_RING] = *ring_tol;
    };
    return p;
  };
}
