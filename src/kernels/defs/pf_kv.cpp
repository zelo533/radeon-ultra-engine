// pf_kv: the K/V + index-key preparation of one attention layer for a chunk of T tokens (GLSL glsl/pf_kv.comp) and pf_kv_dec, the decode kernel attn_prep
// run once per token on the same data, used for the BIT-IDENTITY check (docs/MODEL.md 4.7: attn_prep).
// pf_kv outputs: qn (f16, normalised + roped queries), K/V cache cells (f16), the index-key ring (37 slots, only the last 37 positions are written),
// the pooled keys of every block completed inside the chunk, the indexer queries as f16 hi + f16 lo (iq = hi + lo to 22 bits) and an f32 tap of them.
// Parity against the double-precision reference (exact RoPE angle; the tolerances of attn_prep: 8e-6 of the rotated pair for floats, f16 cells 1.2e-3 relative).
// Bit identity: with PF_HASH_OUT=<file> every variant appends "key hash" lines (FNV-1a of the f16 words of qn / K cell / V cell of each position, of each pooled
// block, and of the final ring); run `parity pf_kv_dec` and `parity pf_kv` with the same file and check that every key has ONE value.
// kvq8 = 1 (spec constant 16, both kernels): the K / V cells are written in the 8-bit layout of kernels/support/kv_q8.hpp, quantised from the f32 values; the checks are those of attn_prep
// (the scale within an f16 ulp of amax / 127, the dequantised K within half a step of the double-precision value, V equal to the CPU twin of the quantiser, cells that are not written keep the
// poison) and, because both kernels get the same data per (kind, position), the raw words of every cell must be equal in pf_kv and in pf_kv_dec (xcheck: bit-identity of prompt reading and decode).
// Shape keys: pos (position of token 0), t (tokens). Both kernels see the same data per (kind, position).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "kernels/defs/pf_common.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::pf;

namespace {
struct PC {
  uint64_t qraw, kraw, vraw, ikraw, iqraw, qnw, knw, iknw, iqnw, qn, kc, vc, ikring, pooled, iqh, iqdbg;
  uint32_t pos0, T;
};
struct PCD {   // attn_prep
  uint64_t qraw, kraw, vraw, ikraw, qnw, knw, iknw, qn, kc, vc, ikring, pooled, qdbg, kdbg, pdbg;
  uint32_t pos0, pad0;
};
enum { B_QRAW, B_KRAW, B_VRAW, B_IKRAW, B_IQRAW, B_W, B_RING, B_QN, B_KC, B_VC, B_POOL, B_IQH, B_IQDBG };
constexpr size_t kOffK = 1024, kOffIk = 2048, kOffIq = 2560, kWBytes = 3072;

struct Data {
  uint32_t pos0, T;
  std::vector<float> q, k, v, ik, iq;     // [T][...]
  std::vector<float> qnw, knw, iknw, iqnw;
  std::vector<uint16_t> ring;             // [37][128] initial
};

Data make_data(uint32_t pos0, uint32_t T, const std::string& kind) {
  Data d;
  d.pos0 = pos0; d.T = T;
  const bool adv = kind == "adversarial";
  const uint64_t seed = hash_str(kind) ^ 0x6B76;
  d.q.resize(static_cast<size_t>(T) * 8192); d.k.resize(static_cast<size_t>(T) * 512); d.v = d.k; d.ik.resize(static_cast<size_t>(T) * 128); d.iq.resize(static_cast<size_t>(T) * 512);
  const double qs = adv ? 40.0 : 1.5;
  for (uint32_t t = 0; t < T; ++t) {
    Rng r(mix(mix(seed, 0x71), pos0 + t));
    for (int i = 0; i < 8192; ++i) d.q[static_cast<size_t>(t) * 8192 + i] = static_cast<float>(r.normal() * qs);
    for (int i = 0; i < 512; ++i) { d.k[static_cast<size_t>(t) * 512 + i] = static_cast<float>(r.normal() * qs); d.v[static_cast<size_t>(t) * 512 + i] = static_cast<float>(r.normal() * (adv ? 3000.0 : 1.0)); }
    for (int i = 0; i < 128; ++i) d.ik[static_cast<size_t>(t) * 128 + i] = static_cast<float>(r.normal() * qs);
    for (int i = 0; i < 512; ++i) d.iq[static_cast<size_t>(t) * 512 + i] = static_cast<float>(r.normal() * (adv ? 30.0 : 1.5));
    if (adv && ((pos0 + t) % 3) == 1) { std::fill_n(&d.q[static_cast<size_t>(t) * 8192], 256, 0.f); std::fill_n(&d.k[static_cast<size_t>(t) * 512], 256, 0.f); }
  }
  Rng rw(mix(seed, 0x99));
  auto wts = [&](size_t n) { std::vector<float> w(n); for (auto& x : w) x = static_cast<float>(std::fabs(1.0 + 0.4 * rw.normal())); return w; };
  d.qnw = wts(256); d.knw = wts(256); d.iknw = wts(128); d.iqnw = wts(128);
  d.ring.resize(kIdxRing * 128);
  Rng rr(mix(seed, 0xAB));
  for (auto& x : d.ring) x = f32_to_f16(static_cast<float>(rr.normal()));
  // the raw keys of the positions just before the chunk are the ones a block that started earlier needs: the same numbers a token at that position gets
  for (uint32_t q = (pos0 >= 3 ? pos0 - 3 : 0); q < pos0; ++q) {
    Rng rk(mix(mix(seed, 0x72), q));
    for (int i = 0; i < 128; ++i) d.ring[(q % kIdxRing) * 128 + i] = f32_to_f16(static_cast<float>(rk.normal() * qs));
  }
  return d;
}

void add_buf(Problem& p, const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
  p.bufs.push_back(std::move(b));
}
std::vector<uint8_t> u16bytes(const std::vector<uint16_t>& v) { std::vector<uint8_t> b(v.size() * 2); std::memcpy(b.data(), v.data(), b.size()); return b; }

void hash_out(const char* who, const std::string& kind, const Data& d, const uint16_t* qn, const uint16_t* kc, const uint16_t* vc, const uint16_t* pooled, const uint16_t* ring) {
  const char* path = std::getenv("PF_HASH_OUT");
  if (!path) return;
  FILE* f = std::fopen(path, "a");
  if (!f) return;
  const std::string kd = kind + strf(" s%u_%u", d.pos0, d.T);
  for (uint32_t t = 0; t < d.T; ++t) {
    const uint32_t p = d.pos0 + t;
    std::fprintf(f, "%s p%u qn %016llx\n", kd.c_str(), p, static_cast<unsigned long long>(fnv(qn + static_cast<size_t>(t) * 4096, 8192)));
    uint64_t h = fnv(kc + static_cast<size_t>(p) * 512, 1024);
    std::fprintf(f, "%s p%u kc %016llx\n", kd.c_str(), p, static_cast<unsigned long long>(h));
    h = fnv(vc + static_cast<size_t>(p) * 512, 1024);
    std::fprintf(f, "%s p%u vc %016llx\n", kd.c_str(), p, static_cast<unsigned long long>(h));
    if ((p & 3) == 3) std::fprintf(f, "%s b%u pooled %016llx\n", kd.c_str(), p >> 2, static_cast<unsigned long long>(fnv(pooled + static_cast<size_t>(p >> 2) * 128, 256)));
  }
  if (std::getenv("PF_DUMP")) {
    for (uint32_t t = 0; t < d.T; ++t)
      if (((d.pos0 + t) & 3) == 3) {
        const uint32_t b = (d.pos0 + t) >> 2;
        std::fprintf(f, "DUMP %s b%u:", kd.c_str(), b);
        for (int e = 0; e < 40; ++e) std::fprintf(f, " %.5g", static_cast<double>(f16_to_f32(pooled[static_cast<size_t>(b) * 128 + e])));
        std::fprintf(f, "\n");
        break;
      }
  }
  std::fprintf(f, "%s end%u ring %016llx\n", kd.c_str(), d.pos0 + d.T, static_cast<unsigned long long>(fnv(ring, kIdxRing * 128 * 2)));
  std::fclose(f);
  (void)who;
}

// the K cell of token t, head g, as the double reference computes it (rms * gamma, exact RoPE), and the tolerance of the f32 chain
void k_exact(const Data& d, uint32_t t, uint32_t g, uint32_t pp, std::vector<double>& yr, std::vector<double>& tol) {
  std::vector<double> y = rms_gamma(&d.k[static_cast<size_t>(t) * 512 + g * 256], d.knw.data(), 256);
  yr = y;
  rope_apply(yr, 0, pp);
  tol.resize(256);
  for (int e = 0; e < 256; ++e) tol[e] = (e < 64 ? 8e-6 * (std::fabs(y[e & 31]) + std::fabs(y[(e & 31) + 32])) : 3e-6 * std::fabs(y[e])) + 1e-9;
}

void define(KernelDef& k, bool dec) {
  if (dec) { k.shader = "attn_prep"; k.spec_axis("cols", 1, {1}, 1); }
  k.spec_axis("kvq8", 16, {0, 1}, 0);   // 1: the 8-bit attention cache
  k.subgroup_axis("wave", {32}, 32);
  auto shp = [](int64_t pos, int64_t t) { return Params{{"pos", pos}, {"t", t}}; };
  for (auto s : {std::pair{0, 1}, {0, 4}, {0, 16}, {0, 100}, {1, 7}, {2, 6}, {3, 5}, {37, 40}, {35, 37}, {1000, 70}, {2096, 64}, {2099, 75}, {2097, 150}, {34, 80}, {2051, 33}, {100000, 9}, {5, 1}})
    k.parity_shapes.push_back(shp(s.first, s.second));
  k.bench_shapes = {shp(36864, 2048), shp(0, 512), shp(2048, 4096)};
  k.kinds = {"random", "adversarial"};

  k.generate = [dec](const GenCtx& c) {
    const uint32_t pos0 = c.shape.u32("pos"), T = c.shape.u32("t");
    const bool q8 = c.variant.get("kvq8") != 0;
    const Data d = make_data(pos0, T, c.kind);
    const uint32_t nrows = pos0 + T, nblk = (nrows + 3) / 4, Tpad = (T + 15) / 16 * 16;
    Problem p;
    add_buf(p, "qraw", Role::Input, d.q.size() * 4, bytes_of(d.q));
    add_buf(p, "kraw", Role::Input, d.k.size() * 4, bytes_of(d.k));
    add_buf(p, "vraw", Role::Input, d.v.size() * 4, bytes_of(d.v));
    add_buf(p, "ikraw", Role::Input, d.ik.size() * 4, bytes_of(d.ik));
    add_buf(p, "iqraw", Role::Input, d.iq.size() * 4, bytes_of(d.iq));
    {
      std::vector<uint8_t> wb(kWBytes, 0);
      put(wb, 0, d.qnw.data(), 256); put(wb, kOffK, d.knw.data(), 256); put(wb, kOffIk, d.iknw.data(), 128); put(wb, kOffIq, d.iqnw.data(), 128);
      add_buf(p, "wts", Role::Input, kWBytes, wb);
    }
    add_buf(p, "ring", Role::Output, kIdxRing * 128 * 2, u16bytes(d.ring));
    add_buf(p, "qn", Role::Output, static_cast<size_t>(dec ? T : Tpad) * 4096 * (dec ? 4 : 2));
    add_buf(p, "kc", Role::Output, q8 ? static_cast<size_t>(kv8::layer_bytes(static_cast<uint64_t>(nblk) * 4)) : static_cast<size_t>(nrows) * 1024);
    add_buf(p, "vc", Role::Output, q8 ? static_cast<size_t>(kv8::layer_bytes(static_cast<uint64_t>(nblk) * 4)) : static_cast<size_t>(nrows) * 1024);
    add_buf(p, "pooled", Role::Output, static_cast<size_t>(nblk) * 256);
    add_buf(p, "iqh", Role::Output, static_cast<size_t>(dec ? 16 : Tpad) * 2 * 4 * 128 * 2);
    add_buf(p, "iqdbg", Role::Output, static_cast<size_t>(dec ? 16 : T) * 512 * 4);
    if (!dec) {
      p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
        PC pc{};
        pc.qraw = a[B_QRAW]; pc.kraw = a[B_KRAW]; pc.vraw = a[B_VRAW]; pc.ikraw = a[B_IKRAW]; pc.iqraw = a[B_IQRAW];
        pc.qnw = a[B_W]; pc.knw = a[B_W] + kOffK; pc.iknw = a[B_W] + kOffIk; pc.iqnw = a[B_W] + kOffIq;
        pc.qn = a[B_QN]; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.ikring = a[B_RING]; pc.pooled = a[B_POOL]; pc.iqh = a[B_IQH]; pc.iqdbg = a[B_IQDBG];
        pc.pos0 = pos0; pc.T = T;
        return std::vector<Launch>{Launch::make(pc, T)};
      };
    } else {
      p.barrier_between_launches = true;
      p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
        std::vector<Launch> ls;
        for (uint32_t t = 0; t < T; ++t) {
          PCD pc{};
          pc.qraw = a[B_QRAW] + static_cast<uint64_t>(t) * 8192 * 4; pc.kraw = a[B_KRAW] + static_cast<uint64_t>(t) * 512 * 4; pc.vraw = a[B_VRAW] + static_cast<uint64_t>(t) * 512 * 4;
          pc.ikraw = a[B_IKRAW] + static_cast<uint64_t>(t) * 128 * 4;
          pc.qnw = a[B_W]; pc.knw = a[B_W] + kOffK; pc.iknw = a[B_W] + kOffIk;
          pc.qn = a[B_QN] + static_cast<uint64_t>(t) * 4096 * 4; pc.kc = a[B_KC]; pc.vc = a[B_VC]; pc.ikring = a[B_RING]; pc.pooled = a[B_POOL];
          pc.pos0 = pos0 + t;
          ls.push_back(Launch::make(pc, 19, 1));
        }
        return ls;
      };
    }
    // ---- reference (double) ----
    auto dd = std::make_shared<Data>(d);
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<float> qn(static_cast<size_t>(T) * 4096), iqd(static_cast<size_t>(T) * 512);
      std::vector<double> qtol(qn.size()), iqtol(iqd.size());
      std::vector<uint16_t> kc(static_cast<size_t>(nrows) * 512, 0xCDCD), vc = kc, pooled(static_cast<size_t>(nblk) * 128, 0xCDCD), ring = dd->ring;
      std::vector<double> ktol(kc.size(), 0.0), vtol = ktol, ptol(pooled.size(), 0.0);
      std::vector<uint16_t> qn16(static_cast<size_t>(Tpad) * 4096, 0xCDCD);
      for (uint32_t t = 0; t < T; ++t) {
        const uint32_t pp = pos0 + t;
        for (uint32_t h = 0; h < 16; ++h) {
          std::vector<double> y = rms_gamma(&dd->q[static_cast<size_t>(t) * 8192 + h * 512], dd->qnw.data(), 256), yr = y;
          rope_apply(yr, 0, pp);
          for (int e = 0; e < 256; ++e) {
            const size_t ix = (static_cast<size_t>(t) * 16 + h) * 256 + e;
            qn[ix] = static_cast<float>(yr[e]);
            qtol[ix] = 8e-6 * (e < 64 ? std::fabs(y[e & 31]) + std::fabs(y[(e & 31) + 32]) : std::fabs(y[e])) + 1e-9;
            qn16[ix] = f32_to_f16(qn[ix]);
          }
        }
        for (uint32_t g = 0; g < 2; ++g) {
          std::vector<double> y = rms_gamma(&dd->k[static_cast<size_t>(t) * 512 + g * 256], dd->knw.data(), 256), yr = y;
          rope_apply(yr, 0, pp);
          for (int e = 0; e < 256; ++e) {
            const size_t ix = static_cast<size_t>(pp) * 512 + g * 256 + e;
            kc[ix] = f32_to_f16(static_cast<float>(yr[e]));
            ktol[ix] = 1.2e-3 * std::fabs(static_cast<double>(f16_to_f32(kc[ix]))) + 1e-6 + 8e-6 * (std::fabs(y[e & 31]) + std::fabs(y[(e & 31) + 32]));
            vc[ix] = f32_to_f16(dd->v[static_cast<size_t>(t) * 512 + g * 256 + e]);
            vtol[ix] = 1.2e-3 * std::fabs(static_cast<double>(f16_to_f32(vc[ix]))) + 1e-6;
          }
        }
        for (uint32_t h = 0; h < 4; ++h) {
          std::vector<double> y = rms_gamma(&dd->iq[static_cast<size_t>(t) * 512 + h * 128], dd->iqnw.data(), 128), yr = y;
          rope_apply(yr, 0, pp);
          for (int e = 0; e < 128; ++e) {
            iqd[static_cast<size_t>(t) * 512 + h * 128 + e] = static_cast<float>(yr[e]);
            iqtol[static_cast<size_t>(t) * 512 + h * 128 + e] = 8e-6 * (e < 64 ? std::fabs(y[e & 31]) + std::fabs(y[(e & 31) + 32]) : std::fabs(y[e])) + 1e-9;
          }
        }
        // ring and pooled
        if (t + 37 >= T || true) {}
      }
      for (uint32_t t = 0; t < T; ++t)
        for (int e = 0; e < 128; ++e) ring[((pos0 + t) % kIdxRing) * 128 + e] = f32_to_f16(dd->ik[static_cast<size_t>(t) * 128 + e]);
      // pooled keys: the raw keys of the block members are the f16 words each position left in the ring when it completed the block; a member before the
      // chunk comes from the initial ring, a member inside from the raw input (the ring slot of a member inside the chunk may be overwritten later in the chunk
      // by a position 37 further, which the block's completion precedes: use the raw input directly)
      for (uint32_t t = 0; t < T; ++t) {
        const uint32_t pp = pos0 + t;
        if ((pp & 3) != 3) continue;
        const uint32_t b = pp >> 2;
        std::vector<float> mean(128);
        for (int e = 0; e < 128; ++e) {
          float s = 0;
          for (int j = 0; j < 4; ++j) {
            const uint32_t q = 4 * b + j;
            const uint16_t w = q >= pos0 ? f32_to_f16(dd->ik[static_cast<size_t>(q - pos0) * 128 + e]) : dd->ring[(q % kIdxRing) * 128 + e];
            s += f16_to_f32(w);
          }
          mean[e] = s * 0.25f;
        }
        std::vector<double> y = rms_gamma(mean.data(), dd->iknw.data(), 128), yr = y;
        rope_apply(yr, 0, 4 * b);
        for (int e = 0; e < 128; ++e) {
          pooled[static_cast<size_t>(b) * 128 + e] = f32_to_f16(static_cast<float>(yr[e]));
          ptol[static_cast<size_t>(b) * 128 + e] = 1.2e-3 * std::fabs(yr[e]) + 1e-6 + 8e-6 * (e < 64 ? std::fabs(y[e & 31]) + std::fabs(y[(e & 31) + 32]) : std::fabs(y[e]));
        }
      }
      auto f16_out = [&](size_t buf, const std::vector<uint16_t>& v, const std::vector<double>& tol) { out.expected[buf].resize(v.size() * 2); std::memcpy(out.expected[buf].data(), v.data(), v.size() * 2); out.tol[buf] = tol; };
      if (!q8) {
        f16_out(B_KC, kc, ktol);
        f16_out(B_VC, vc, vtol);
      }
      f16_out(B_POOL, pooled, ptol);
      f16_out(B_RING, ring, std::vector<double>(ring.size(), 0.0));
      if (!dec) {
        std::vector<double> tq(qn16.size(), 0.0);
        for (size_t i = 0; i < static_cast<size_t>(T) * 4096; ++i) tq[i] = 1.2e-3 * std::fabs(static_cast<double>(qn[i])) + 1e-6 + qtol[i];
        f16_out(B_QN, qn16, tq);
        out.expected[B_IQDBG] = bytes_of(iqd);
        out.tol[B_IQDBG] = iqtol;
      } else {
        out.expected[B_QN] = bytes_of(qn);
        out.tol[B_QN] = qtol;
        out.expected[B_IQH].assign(out.expected[B_IQH].size(), 0xCD);
        out.expected[B_IQDBG].assign(out.expected[B_IQDBG].size(), 0xCD);
        out.tol[B_IQDBG].assign(out.expected[B_IQDBG].size() / 4, 0.0);
        out.tol[B_IQH].assign(out.expected[B_IQH].size() / 2, 0.0);
      }
    };
    p.checks = {Check{B_RING, Elem::U16, 0, 0}, Check{B_POOL, Elem::F16, 1e-9, 0.0}};
    if (!q8) { p.checks.push_back(Check{B_KC, Elem::F16, 1e-9, 0.0}); p.checks.push_back(Check{B_VC, Elem::F16, 1e-9, 0.0}); }
    p.checks.push_back(dec ? Check{B_QN, Elem::F32, 1e-9, 0.0} : Check{B_QN, Elem::F16, 1e-9, 0.0});
    if (!dec) p.checks.push_back(Check{B_IQDBG, Elem::F32, 1e-9, 0.0});
    const std::string kind = c.kind;
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const uint16_t* qn16;
      std::vector<uint16_t> qconv;
      if (dec) {
        qconv.resize(static_cast<size_t>(T) * 4096);
        const float* f = reinterpret_cast<const float*>(got[B_QN].data());
        for (size_t i = 0; i < qconv.size(); ++i) qconv[i] = f32_to_f16(f[i]);
        qn16 = qconv.data();
      } else {
        qn16 = reinterpret_cast<const uint16_t*>(got[B_QN].data());
      }
      if (q8) {
        const uint8_t* kcb = got[B_KC].data();
        const uint8_t* vcb = got[B_VC].data();
        for (uint32_t cell = 0; cell < nblk * 4; ++cell)
          for (uint32_t g = 0; g < 2; ++g) {
            if (cell < pos0 || cell >= pos0 + T) {
              if (!kv8_head_is_poison(kcb, cell, g) || !kv8_head_is_poison(vcb, cell, g)) return strf("8-bit cache: cell %u (head %u) is outside the chunk but was written", cell, g);
              continue;
            }
            const uint32_t t = cell - pos0;
            std::vector<double> yr, tol;
            k_exact(*dd, t, g, cell, yr, tol);
            if (const std::string m = kv8_check_head(kcb, cell, g, yr.data(), tol.data(), "K"); !m.empty()) return m;
            if (const std::string m = kv8_check_twin(vcb, cell, g, &dd->v[static_cast<size_t>(t) * 512 + g * 256], "V"); !m.empty()) return m;
          }
        // bit-identity of prompt reading and decode: the same logical cell has the same raw words whichever kernel wrote it
        for (uint32_t t = 0; t < T; ++t) {
          const uint64_t h = kv8_cell_hash(vcb, pos0 + t, kv8_cell_hash(kcb, pos0 + t));
          if (const std::string m = xcheck(strf("pf_kv / attn_prep 8-bit cell %s position %u", kind.c_str(), pos0 + t), h); !m.empty()) return m;
        }
      } else {
      hash_out(dec ? "dec" : "pf", kind, *dd, qn16, reinterpret_cast<const uint16_t*>(got[B_KC].data()), reinterpret_cast<const uint16_t*>(got[B_VC].data()),
               reinterpret_cast<const uint16_t*>(got[B_POOL].data()), reinterpret_cast<const uint16_t*>(got[B_RING].data()));
      }
      if (dec) return {};
      if (std::getenv("PF_DUMP")) {
        const float* f = reinterpret_cast<const float*>(got[B_IQDBG].data());
        const Data& d2 = *dd;
        const uint32_t b = (d2.pos0 | 3) >> 2;
        std::vector<float> mean(128);
        for (int e = 0; e < 128; ++e) { float s = 0; for (int j = 0; j < 4; ++j) { const uint32_t q = 4 * b + j; const uint16_t w = q >= d2.pos0 ? f32_to_f16(d2.ik[static_cast<size_t>(q - d2.pos0) * 128 + e]) : d2.ring[(q % kIdxRing) * 128 + e]; s += f16_to_f32(w); } mean[e] = s * 0.25f; }
        double ss = 0; for (int e = 0; e < 128; ++e) ss += static_cast<double>(mean[e]) * mean[e];
        double c, sn; rope_angle(4 * b, 1, c, sn);
        std::fprintf(stderr, "DBG gpu lane1: tot %.9g sc %.9g cs %.9g sn %.9g mean0 %.9g y0 %.9g y1 %.9g | cpu: tot %.9g sc %.9g cs %.9g sn %.9g mean1 %.9g\n", static_cast<double>(f[4000 + 8]), static_cast<double>(f[4001 + 8]), static_cast<double>(f[4002 + 8]), static_cast<double>(f[4003 + 8]), static_cast<double>(f[4004 + 8]), static_cast<double>(f[4005 + 8]), static_cast<double>(f[4006 + 8]), ss, 1.0 / std::sqrt(ss / 128 + 1e-6), c, sn, static_cast<double>(mean[1]));
      }
      // iq = hi + lo to 22 bits: against the double reference
      const uint16_t* iqh = reinterpret_cast<const uint16_t*>(got[B_IQH].data());
      const float* iqd = reinterpret_cast<const float*>(got[B_IQDBG].data());
      for (uint32_t t = 0; t < T; ++t)
        for (int h = 0; h < 4; ++h)
          for (int e = 0; e < 128; ++e) {
            const float hi = f16_to_f32(iqh[((static_cast<size_t>(t) * 2) * 4 + h) * 128 + e]), lo = f16_to_f32(iqh[((static_cast<size_t>(t) * 2 + 1) * 4 + h) * 128 + e]);
            const float y = iqd[static_cast<size_t>(t) * 512 + h * 128 + e];
            if (std::fabs(static_cast<double>(hi) + lo - y) > 1.5e-7 * std::fabs(static_cast<double>(y)) + 3.1e-8)
              return strf("iq hi+lo token %u head %d dim %d: %.9g + %.9g vs the f32 value %.9g", t, h, e, static_cast<double>(hi), static_cast<double>(lo), static_cast<double>(y));
          }
      return {};
    };
    p.note = strf("%s: %u tokens from position %u", dec ? "attn_prep per token" : "pf_kv", T, pos0);
    return p;
  };
}
}  // namespace

RUE_KERNEL(pf_kv) {
  k.doc = "prefill: q/k RMS norm + exact RoPE, f16 K/V cells, index-key ring, pooled keys, indexer queries as f16 hi/lo, for a chunk of T tokens";
  define(k, false);
}
RUE_KERNEL(pf_kv_dec) {
  k.doc = "the decode kernel attn_prep run once per token on pf_kv's data (bit-identity reference: PF_HASH_OUT)";
  define(k, true);
}
