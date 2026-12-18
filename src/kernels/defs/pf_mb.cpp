// pf_mb: dense quantised GEMM of prompt reading from pre-decoded operands (GLSL: glsl/pf_mb.comp) and its two packers.
//   pf_mb_packw        quantised rows (GPU layout) -> int8 fragments + float scales; every byte is compared with the CPU packer below
//   pf_mb_packa        act32 columns -> int8 fragments + float scales per token tile; every byte compared
//   pf_mb_<type>       the product, operands packed by the CPU; ZERO tolerance against the CPU emulation of pf_mm's float operations (the two kernels must give the same bits)
//   pf_mb_res_<type>   the same with the residual write-back epilogue (tolerance: the GPU's exp in the write weights)
// Shapes: m (rows), k, t (tokens), order (0: row tiles run fastest, 1: token tiles fastest).
#include "kernels/defs/pf_mm_host.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;
using namespace rue::kernels::pfh;

namespace {

int scale_class(int ty) { return ty == kPQ4 || ty == kPQ5 ? 1 : ty == kPQ6 ? 2 : 0; }
uint32_t bblk(int ty) { return scale_class(ty) == 0 ? 576 : 640; }
constexpr uint32_t kAblk = 640;

// integers and scales of 32-weight block b of a GGUF row (q[32] as the kernels see them: K-quants Q4 / Q5 unsigned, Q6_K q - 32, IQ4_XS codebook values)
struct Blk { int8_t q[32]; float s0 = 0, s1 = 0; };
Blk host_block(int ty, const uint8_t* row, uint32_t b) {
  Blk o;
  if (ty == kPQ8) {
    const uint8_t* p = row + size_t(b) * 34;
    std::memcpy(o.q, p + 2, 32);
    o.s0 = f16_val(rd16(p));
  } else if (ty == kPQ4 || ty == kPQ5) {
    const uint8_t* p = row + size_t(b / 8) * (ty == kPQ4 ? 144 : 176);
    const uint32_t j = b % 8, g = j / 2, hi = j & 1;
    const uint8_t* qs = p + (ty == kPQ4 ? 16 : 48) + 32 * g;
    for (int l = 0; l < 32; ++l) {
      int q = hi ? qs[l] >> 4 : qs[l] & 15;
      if (ty == kPQ5) q += ((p[16 + l] >> j) & 1) * 16;
      o.q[l] = static_cast<int8_t>(q);
    }
    int sc, m;
    scmin(p + 4, static_cast<int>(j), sc, m);
    o.s0 = f16_val(rd16(p)) * static_cast<float>(sc);
    o.s1 = f16_val(rd16(p + 2)) * static_cast<float>(m);
  } else if (ty == kPQ6) {
    const uint8_t* p = row + size_t(b / 8) * 210;
    const uint32_t n = (b % 8) / 4, g = b % 4;
    const uint8_t *ql = p + 64 * n, *qh = p + 128 + 32 * n;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192 + 8 * n);
    for (int l = 0; l < 32; ++l) {
      const int lo = (g & 1) ? ql[l + 32] : ql[l];
      o.q[l] = static_cast<int8_t>(((g < 2 ? lo & 15 : lo >> 4) | (((qh[l] >> (2 * g)) & 3) << 4)) - 32);
    }
    const float d = f16_val(rd16(p + 208));
    o.s0 = d * static_cast<float>(sc[2 * g]);
    o.s1 = d * static_cast<float>(sc[2 * g + 1]);
  } else {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const uint8_t* p = row + size_t(b / 8) * 136;
    const uint32_t j = b % 8;
    const int ls = ((p[4 + j / 2] >> (4 * (j & 1))) & 15) | (((rd16(p + 2) >> (2 * j)) & 3) << 4);
    for (int l = 0; l < 16; ++l) {
      o.q[l] = kv[p[8 + 16 * j + l] & 15];
      o.q[16 + l] = kv[p[8 + 16 * j + l] >> 4];
    }
    o.s0 = f16_val(rd16(p)) * static_cast<float>(ls - 32);
  }
  return o;
}

// all blocks of a row, checked against the CPU decoder of the format (src/quant): the reference does not rest on this file's own unpacking
std::vector<Blk> host_row(int ty, const uint8_t* row, uint32_t K) {
  std::vector<float> y(K);
  quant::dequantize(pf_gtype(ty), row, y.data(), K);
  std::vector<Blk> v;
  for (uint32_t b = 0; b < K / 32; ++b) {
    v.push_back(host_block(ty, row, b));
    const Blk& k = v.back();
    for (uint32_t l = 0; l < 32; ++l) {
      const double q = k.q[l], s0 = k.s0, s1 = k.s1;
      const double w = scale_class(ty) == 1 ? q * s0 - s1 : scale_class(ty) == 2 ? q * (l < 16 ? s0 : s1) : q * s0;
      if (std::fabs(w - y[b * 32 + l]) > 1e-6 * (std::fabs(q * s0) + std::fabs(s1 * (scale_class(ty) == 2 ? q : 1.0)))) fail("pf_mb reference: %s block %u weight %u is %g, the decoder says %g", pf_name(ty), b, l, w, static_cast<double>(y[b * 32 + l]));
    }
  }
  return v;
}

std::vector<uint8_t> host_packw(int ty, const std::vector<uint8_t>& g, uint32_t M, uint32_t K) {
  const uint32_t nt = (M + 15) / 16, ng = K / 32, bb = bblk(ty), rb = pf_row_bytes(ty, K);
  std::vector<uint8_t> out(size_t(nt) * ng * bb);
  for (uint32_t t = 0; t < nt; ++t)
    for (uint32_t r = 0; r < 16; ++r) {
      const std::vector<Blk> row = host_row(ty, g.data() + size_t(std::min(t * 16 + r, M - 1)) * rb, K);
      for (uint32_t b = 0; b < ng; ++b) {
        const Blk& k = row[b];
        uint8_t* o = out.data() + (size_t(t) * ng + b) * bb;
        std::memcpy(o + r * 16, k.q, 16);
        std::memcpy(o + 256 + r * 16, k.q + 16, 16);
        if (bb == 576) std::memcpy(o + 512 + r * 4, &k.s0, 4);
        else { std::memcpy(o + 512 + r * 8, &k.s0, 4); std::memcpy(o + 512 + r * 8 + 4, &k.s1, 4); }
      }
    }
  return out;
}

std::vector<uint8_t> host_packa(const std::vector<Act32>& acts, uint32_t K, uint32_t T) {
  const uint32_t nt = (T + 15) / 16, ng = K / 32;
  std::vector<uint8_t> out(size_t(nt) * ng * kAblk);
  for (uint32_t t = 0; t < nt; ++t)
    for (uint32_t r = 0; r < 16; ++r) {
      const Act32& a = acts[std::min(t * 16 + r, T - 1)];
      const uint32_t ti = (r & 3) * 4 + (r >> 2);
      for (uint32_t b = 0; b < ng; ++b) {
        uint8_t* o = out.data() + (size_t(t) * ng + b) * kAblk;
        std::memcpy(o + r * 16, a.q.data() + b * 32, 16);
        std::memcpy(o + 256 + r * 16, a.q.data() + b * 32 + 16, 16);
        const float d = a.d[b], x = static_cast<float>(a.s[2 * b] + a.s[2 * b + 1]);
        std::memcpy(o + 512 + ti * 4, &d, 4);
        std::memcpy(o + 576 + ti * 4, &x, 4);
      }
    }
  return out;
}

float ftz(float v) { return std::fabs(v) < 1.17549435e-38f ? std::copysign(0.0f, v) : v; }   // the card flushes denormal results
// pf_mm's arithmetic (PF_MAGIC = 1) on one cell, operation by operation
float emul_mm(int ty, const std::vector<Blk>& row, const Act32& a) {
  float acc = 0.0f;
  const int sc = scale_class(ty);
  for (size_t b = 0; b < row.size(); ++b) {
    int32_t I[2] = {0, 0};
    for (int l = 0; l < 32; ++l) I[l / 16] += int32_t(row[b].q[l]) * int32_t(a.q[b * 32 + l]);
    auto step = [&](float dw, int32_t v, bool min) {
      float t = ftz(std::fma(dw, 12582912.0f + static_cast<float>(v), -(dw * 12582912.0f)));
      if (min) t = ftz(std::fma(-row[b].s1, static_cast<float>(a.s[2 * b] + a.s[2 * b + 1]), t));
      acc = ftz(std::fma(a.d[b], t, acc));
    };
    if (sc == 2) { step(row[b].s0, I[0], false); step(row[b].s1, I[1], false); }
    else step(row[b].s0, I[0] + I[1], sc == 1);
  }
  return acc;
}

struct PwPC { uint64_t w, o; uint32_t M, K, row_bytes, pad0; };
struct PaPC { uint64_t q, d, s, o; uint32_t K, T; };
struct MbPC { uint64_t b, a, y, p0, p1, p2, p3, p4, p5; uint32_t M, K, T, ldy, order, aux; };
static_assert(sizeof(PwPC) == 32 && sizeof(PaPC) == 40 && sizeof(MbPC) == 96, "push blocks");

size_t add_buf(Problem& p, const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
  p.bufs.push_back(std::move(b));
  return p.bufs.size() - 1;
}
template <class T>
std::vector<uint8_t> raw(const std::vector<T>& v) { std::vector<uint8_t> b(v.size() * sizeof(T)); std::memcpy(b.data(), v.data(), b.size()); return b; }

Params S(int64_t m, int64_t kk, int64_t t, int64_t order = 1) { return Params{{"m", m}, {"k", kk}, {"t", t}, {"order", order}}; }

struct TileCfg { uint32_t bt, bw; };
TileCfg tile_of(int64_t cfg) {
  switch (cfg % 100) {
    case 0: return {64, 64};
    case 2: return {64, 96};
    case 3: return {128, 128};
    default: fail("pf_mb: unknown tile of cfg %lld", static_cast<long long>(cfg));
  }
}

Problem build_mb(const GenCtx& c, int ty, bool res) {
  const uint32_t M = c.shape.u32("m"), K = c.shape.u32("k"), T = c.shape.u32("t"), order = static_cast<uint32_t>(c.shape.get("order", 1));
  const TileCfg tc = tile_of(c.variant.get("cfg"));
  Rng& rng = c.rng;
  const bool big = uint64_t(M) * K > (16u << 20);
  auto gguf = std::make_shared<std::vector<uint8_t>>(synth_weights(ty, big && c.kind == "adversarial" ? "random" : c.kind, M, K, rng));
  auto acts = std::make_shared<std::vector<Act32>>();
  for (uint32_t t = 0; t < T; ++t) acts->push_back(make_act(c.kind, K, rng));
  Problem p;
  std::vector<uint8_t> pw = host_packw(ty, *gguf, M, K), pa = host_packa(*acts, K, T);
  const size_t nb = pw.size(), na = pa.size();
  const size_t ib = add_buf(p, "b", Role::Input, nb, std::move(pw)), ia = add_buf(p, "a", Role::Input, na, std::move(pa));
  size_t iy = 0, ir = 0, il = 0;
  auto R = std::make_shared<std::vector<float>>(), lo = std::make_shared<std::vector<float>>();
  if (res) {
    R->resize(size_t(T) * 8192);
    lo->resize(size_t(T) * 264);
    for (auto& v : *R) v = static_cast<float>(rng.normal() * 3.0);
    for (auto& v : *lo) v = static_cast<float>(rng.normal() * 2.0);
    ir = add_buf(p, "R", Role::Input, R->size() * 4, raw(*R));
    il = add_buf(p, "lo", Role::Input, lo->size() * 4, raw(*lo));
    iy = add_buf(p, "Rout", Role::Output, R->size() * 4);
  } else iy = add_buf(p, "y", Role::Output, size_t(T) * M * 4);
  p.checks = {Check{iy, Elem::F32, 0.0, 0.0}};
  p.weight_bytes = uint64_t(M) * pf_row_bytes(ty, K);
  p.note = strf("%s %u x %u, %u tokens (%s)", pf_name(ty), M, K, T, c.kind.c_str());
  const uint32_t gw = (M + tc.bw - 1) / tc.bw, gt = (T + tc.bt - 1) / tc.bt;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    MbPC pc{};
    pc.b = a[ib]; pc.a = a[ia];
    if (res) { pc.p0 = a[ir]; pc.p1 = a[iy]; pc.p2 = a[il]; } else pc.y = a[iy];
    pc.M = M; pc.K = K; pc.T = T; pc.ldy = M; pc.order = order; pc.aux = 264;
    return std::vector<Launch>{order ? Launch::make(pc, gt, gw) : Launch::make(pc, gw, gt)};
  };
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    const bool all = uint64_t(M) * T * K <= 6000000ull;
    auto tok = [=](uint32_t t) { return all || t < 5 || t + 5 >= T || t == T / 2; };
    auto rowc = [=](uint32_t r) { return all || r < 20 || r + 20 >= M || r % 97 == 0; };
    const uint32_t rb = pf_row_bytes(ty, K);
    const size_t n = p.bufs.empty() ? 0 : (res ? size_t(T) * 8192 : size_t(T) * M);
    out.expected[iy].assign(n * 4, 0);
    out.tol[iy].assign(n, 3e38);
    float* yo = reinterpret_cast<float*>(out.expected[iy].data());
    for (uint32_t r = 0; r < M; ++r) {
      if (!rowc(r)) continue;
      const std::vector<Blk> row = host_row(ty, gguf->data() + size_t(r) * rb, K);
      for (uint32_t t = 0; t < T; ++t) {
        if (!tok(t)) continue;
        const float y = emul_mm(ty, row, (*acts)[t]);
        if (!res) { yo[size_t(t) * M + r] = y; out.tol[iy][size_t(t) * M + r] = 0.0; continue; }
        for (uint32_t s = 0; s < 4; ++s) {
          const size_t at = (size_t(t) * 4 + s) * 2048 + r;
          const double w = 2.0 / (1.0 + std::exp(-double((*lo)[size_t(t) * 264 + 256 + s]) * 0.25));
          yo[at] = static_cast<float>((*R)[at] + y * w);
          out.tol[iy][at] = 1e-6 * std::fabs(y * w) + 2e-7 * std::fabs(yo[at]);
        }
      }
    }
  };
  return p;
}

void define_mb(KernelDef& k, int ty, bool res) {
  k.shader = "pf_mb";
  k.doc = strf("prefill GEMM %s from pre-decoded int8 fragments%s", pf_name(ty), res ? ", residual write-back" : ", output float [T][M]");
  const int64_t base = scale_class(ty) * 100;
  if (res) k.shader_axis("cfg", {1000 + base}, 1000 + base);
  else k.shader_axis("cfg", {base, base + 2, base + 3}, base);
  k.subgroup_axis("wave", {64}, 64);
  if (res) k.kinds = {"random"}; else k.kinds = {"random", "exact", "adversarial"};
  const int64_t km = pf_k_multiple(ty);
  k.valid = [km](const Params&, const Params& s) { return s.get("k") % km == 0; };
  if (res) {
    k.parity_shapes = {S(2048, km, 1), S(2048, 2 * km, 37), S(2048, km, 200, 0), S(2048, 2 * km, 129)};
    k.bench_shapes = {S(2048, 4096, 4096, 0), S(2048, 4096, 4096, 1)};
  } else {
    k.parity_shapes = {S(1, km, 1), S(17, km, 7), S(130, 2 * km, 37), S(260, 2 * km, 200, 0), S(100, km, 129), S(256, 4 * km, 256)};
    if (ty == kPQ8) { k.parity_shapes.push_back(S(260, 8192, 150)); k.parity_shapes.push_back(S(300, 256, 129)); }
    k.bench_shapes = {S(12288, 2048, 4096, 0), S(8192, 2048, 4096, 0)};
  }
  k.generate = [ty, res](const GenCtx& c) { return build_mb(c, ty, res); };
}

}  // namespace

// hc_up: x (float) against the CPU within the error of the GPU's exp, act32 of x against the x the GPU itself wrote
RUE_KERNEL(pf_mb_hcup) {
  k.shader = "pf_mb";
  k.doc = "hc_up (8192 x 256 Q8_0, stream mix, float + act32 x) from pre-decoded fragments";
  k.shader_axis("cfg", {2000, 2002}, 2000);
  k.subgroup_axis("wave", {64}, 64);
  k.kinds = {"random"};
  k.parity_shapes = {Params{{"t", 1}}, Params{{"t", 37}}, Params{{"t", 200}}};
  k.bench_shapes = {Params{{"t", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("t"), M = 8192, K = 256;
    const uint32_t bt = c.variant.get("cfg") == 2000 ? 32 : 48;
    Rng& rng = c.rng;
    auto g = std::make_shared<std::vector<uint8_t>>(synth_weights(kPQ8, "random", M, K, rng));
    auto acts = std::make_shared<std::vector<Act32>>();
    for (uint32_t t = 0; t < T; ++t) {
      acts->push_back(make_act("random", K, rng));
      for (auto& d : acts->back().d) d *= 0.02f;       // logits of a few units: a saturated sigmoid would hide errors
    }
    std::vector<float> R(size_t(T) * 8192), rinv(size_t(T) * 4), gamma(8192);
    for (auto& v : R) v = static_cast<float>(rng.normal() * 3.0);
    for (auto& v : rinv) v = static_cast<float>(rng.uniform(0.2, 2.0));
    for (auto& v : gamma) v = static_cast<float>(rng.uniform(0.5, 1.5));
    Problem p;
    std::vector<uint8_t> pw = host_packw(kPQ8, *g, M, K), pa = host_packa(*acts, K, T);
    const size_t nb = pw.size(), na = pa.size();
    add_buf(p, "b", Role::Input, nb, std::move(pw)); add_buf(p, "a", Role::Input, na, std::move(pa));
    add_buf(p, "R", Role::Input, R.size() * 4, raw(R)); add_buf(p, "rinv", Role::Input, rinv.size() * 4, raw(rinv)); add_buf(p, "gamma", Role::Input, gamma.size() * 4, raw(gamma));
    const size_t ix = add_buf(p, "x", Role::Output, size_t(T) * 8192), iq = add_buf(p, "q", Role::Output, size_t(T) * 2048), id = add_buf(p, "d", Role::Output, size_t(T) * 256), is = add_buf(p, "s", Role::Output, size_t(T) * 512);
    p.checks = {Check{ix, Elem::F32, 1e-30, 0.0}};
    p.weight_bytes = uint64_t(M) * 272;
    p.note = strf("%u tokens", T);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      MbPC pc{};
      pc.b = a[0]; pc.a = a[1]; pc.p0 = a[2]; pc.p1 = a[3]; pc.p2 = a[4]; pc.y = a[5]; pc.p3 = a[6]; pc.p4 = a[7]; pc.p5 = a[8];
      pc.M = M; pc.K = K; pc.T = T;
      return std::vector<Launch>{Launch::make(pc, 64, (T + bt - 1) / bt)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      const float* r = reinterpret_cast<const float*>(host[2].data());
      const float* ri = reinterpret_cast<const float*>(host[3].data());
      const float* gm = reinterpret_cast<const float*>(host[4].data());
      out.expected[ix].assign(size_t(T) * 8192, 0);
      out.tol[ix].assign(size_t(T) * 2048, 3e38);
      float* xo = reinterpret_cast<float*>(out.expected[ix].data());
      std::vector<std::vector<Blk>> rows;
      for (uint32_t i = 0; i < M; ++i) rows.push_back(host_row(kPQ8, g->data() + size_t(i) * 272, K));
      for (uint32_t t = 0; t < T; ++t) {
        if (T > 300 && t >= 8 && t + 8 < T) continue;
        for (uint32_t i = 0; i < 2048; ++i) {
          double sum = 0, as = 0;
          for (uint32_t s = 0; s < 4; ++s) {
            const double G = emul_mm(kPQ8, rows[s * 2048 + i], (*acts)[t]), xn = double(r[(size_t(t) * 4 + s) * 2048 + i]) * ri[t * 4 + s] * gm[s * 2048 + i];
            const double v = xn / (1.0 + std::exp(-G));
            sum += v;
            as += std::fabs(v) * (1.0 + std::fabs(G));
          }
          xo[size_t(t) * 2048 + i] = static_cast<float>(0.25 * sum);
          out.tol[ix][size_t(t) * 2048 + i] = 1e-6 * as;
        }
      }
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* x = reinterpret_cast<const float*>(got[ix].data());
      const float* d = reinterpret_cast<const float*>(got[id].data());
      const int8_t* q = reinterpret_cast<const int8_t*>(got[iq].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[is].data());
      for (size_t t = 0; t < T; ++t) {
        std::string why;
        if (!act32_valid(x + t * 2048, 2048, q + t * 2048, d + t * 64, s + t * 128, &why)) return strf("act32 of token %zu: %s", t, why.c_str());
      }
      return "";
    };
    return p;
  };
}

RUE_KERNEL(pf_mb_packw) {
  k.doc = "pre-decode of a dense quantised matrix: int8 fragments + float scales for pf_mb (t: 0 Q8_0, 1 Q4_K, 2 Q5_K, 3 Q6_K, 4 IQ4_XS)";
  k.shader_axis("t", {0, 1, 2, 3, 4}, 0);
  k.subgroup_axis("wave", {32, 64}, 32);
  k.kinds = {"random", "adversarial"};
  k.parity_shapes = {Params{{"m", 1}, {"k", 2048}}, Params{{"m", 17}, {"k", 2048}}, Params{{"m", 260}, {"k", 8192}}, Params{{"m", 100}, {"k", 256}}, Params{{"m", 33}, {"k", 1024}}};
  k.bench_shapes = {Params{{"m", 12288}, {"k", 2048}}, Params{{"m", 2048}, {"k", 4096}}};
  k.valid = [](const Params& v, const Params& s) { return s.get("k") % pf_k_multiple(static_cast<int>(v.get("t"))) == 0; };
  k.generate = [](const GenCtx& c) {
    const int ty = static_cast<int>(c.variant.get("t"));
    const uint32_t M = c.shape.u32("m"), K = c.shape.u32("k"), rb = pf_row_bytes(ty, K);
    auto g = std::make_shared<std::vector<uint8_t>>(synth_weights(ty, c.kind, M, K, c.rng));
    Problem p;
    std::vector<uint8_t> gl = pf_gpu_layout(ty, *g, M, K);
    const size_t n = gl.size();
    add_buf(p, "w", Role::Weights, n, std::move(gl));
    add_buf(p, "o", Role::Output, size_t((M + 15) / 16) * (K / 32) * bblk(ty));
    p.checks = {Check{1, Elem::U32, 0, 0}};
    p.weight_bytes = uint64_t(M) * rb;
    p.note = strf("%s %u x %u", pf_name(ty), M, K);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PwPC pc{a[0], a[1], M, K, rb, 0};
      return std::vector<Launch>{Launch::make(pc, (M + 15) / 16, (K + 511) / 512)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[1] = host_packw(ty, *g, M, K); };
    return p;
  };
}

RUE_KERNEL(pf_mb_packa) {
  k.doc = "act32 columns -> int8 fragments + float scales per token tile for pf_mb";
  k.subgroup_axis("wave", {32, 64}, 32);
  k.kinds = {"random", "adversarial"};
  k.parity_shapes = {Params{{"k", 64}, {"t", 1}}, Params{{"k", 256}, {"t", 17}}, Params{{"k", 2048}, {"t", 37}}, Params{{"k", 4096}, {"t", 130}}, Params{{"k", 576}, {"t", 16}}, Params{{"k", 8192}, {"t", 5}}};
  k.bench_shapes = {Params{{"k", 2048}, {"t", 4096}}, Params{{"k", 4096}, {"t", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t K = c.shape.u32("k"), T = c.shape.u32("t");
    auto acts = std::make_shared<std::vector<Act32>>();
    for (uint32_t t = 0; t < T; ++t) acts->push_back(make_act(c.kind, K, c.rng));
    std::vector<uint8_t> q, d, s;
    for (auto& a : *acts) {
      const auto qb = raw(a.q), db = raw(a.d), sb = raw(a.s);
      q.insert(q.end(), qb.begin(), qb.end()); d.insert(d.end(), db.begin(), db.end()); s.insert(s.end(), sb.begin(), sb.end());
    }
    Problem p;
    const size_t nq = q.size(), nd = d.size(), ns = s.size();
    add_buf(p, "q", Role::Input, nq, std::move(q));
    add_buf(p, "d", Role::Input, nd, std::move(d));
    add_buf(p, "s", Role::Input, ns, std::move(s));
    add_buf(p, "o", Role::Output, size_t((T + 15) / 16) * (K / 32) * kAblk);
    p.checks = {Check{3, Elem::U32, 0, 0}};
    p.weight_bytes = uint64_t(T) * K;
    p.note = strf("%u tokens x %u", T, K);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PaPC pc{a[0], a[1], a[2], a[3], K, T};
      return std::vector<Launch>{Launch::make(pc, (T + 15) / 16, (K + 511) / 512)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[3] = host_packa(*acts, K, T); };
    return p;
  };
}

RUE_KERNEL(pf_mb_q8) { define_mb(k, kPQ8, false); }
RUE_KERNEL(pf_mb_q4) { define_mb(k, kPQ4, false); }
RUE_KERNEL(pf_mb_q5) { define_mb(k, kPQ5, false); }
RUE_KERNEL(pf_mb_q6) { define_mb(k, kPQ6, false); }
RUE_KERNEL(pf_mb_iq4) { define_mb(k, kPIQ4, false); }
RUE_KERNEL(pf_mb_res_q8) { define_mb(k, kPQ8, true); }
RUE_KERNEL(pf_mb_res_q4) { define_mb(k, kPQ4, true); }
RUE_KERNEL(pf_mb_res_q5) { define_mb(k, kPQ5, true); }
RUE_KERNEL(pf_mb_res_q6) { define_mb(k, kPQ6, true); }
RUE_KERNEL(pf_mb_res_iq4) { define_mb(k, kPIQ4, true); }
