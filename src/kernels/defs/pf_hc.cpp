// pf_hc_norm, pf_hc_write, pf_emb: the memory-bound chunk kernels of the hyper-connection stream (GLSL: glsl/pf_hc_norm.comp, pf_hc_write.comp, pf_emb.comp;). All take T tokens (any T, not a multiple of anything) and are tested on awkward T.
//   pf_hc_norm : R [T][4][2048] -> rinv [T][4], act32 of xn [T][8192]      (words identical to decode's hc_norm by construction: same helper functions)
//   pf_hc_write: R' = R + y * 2 sigmoid(lo[256 + s] / 4)                   (stand-alone form of the producers' epilogue)
//   pf_emb     : BF16 rows -> the four residual streams                    (GATHER 0: host staging rows, 1: device table + token ids)
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PCN { uint64_t R, gamma, rinv, xq, xd, xs, xn; uint32_t T, pad; };
struct PCW { uint64_t rin, y, lo, rout; uint32_t T, lo_stride; };
struct PCE { uint64_t emb, tok, R; uint32_t T, emb_stride; };
}  // namespace

RUE_KERNEL(pf_hc_norm) {
  k.doc = "prefill chunk: per-stream RMS norm of R [T][4][2048] in one pass: rinv + act32 of xn (same arithmetic as hc_norm)";
  k.spec_axis("tpw", 1, {1, 2, 4, 8, 16}, 1);
  k.spec_axis("out_act", 2, {1}, 1);
  k.spec_axis("out_xn", 3, {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"T", 1}}, Params{{"T", 3}}, Params{{"T", 17}}, Params{{"T", 70}}, Params{{"T", 129}}};
  k.bench_shapes = {Params{{"T", 2048}}, Params{{"T", 512}}, Params{{"T", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), TPW = c.variant.u32("tpw"), OX = c.variant.u32("out_xn");
    const bool adv = c.kind == "adversarial";
    const uint64_t base = c.rng.u64();
    Rng wr(base);
    std::vector<float> R(static_cast<size_t>(T) * 8192), gamma(8192);
    for (auto& g : gamma) g = static_cast<float>(wr.uniform(adv ? -3.0 : 0.2, 3.0));
    for (uint32_t t = 0; t < T; ++t) {
      Rng cr(mix64(base ^ (0x1000u + t)));
      for (int s = 0; s < 4; ++s) {
        double scale = adv ? (s == 0 ? 1e-25 : s == 1 ? 0.0 : s == 2 ? 1e12 : 1.0) : 1.0;
        for (int i = 0; i < 2048; ++i) R[static_cast<size_t>(t) * 8192 + s * 2048 + i] = static_cast<float>(cr.normal() * scale * (adv ? (1.0 + (i % 7)) : 1.0));
      }
    }
    auto xnall = std::make_shared<std::vector<float>>(static_cast<size_t>(T) * 8192);
    std::vector<float> rinv(static_cast<size_t>(T) * 4);
    for (uint32_t t = 0; t < T; ++t)
      for (int s = 0; s < 4; ++s) rinv[t * 4 + s] = norm_stream(&R[static_cast<size_t>(t) * 8192 + s * 2048], &gamma[s * 2048], &(*xnall)[static_cast<size_t>(t) * 8192 + s * 2048]);
    Problem p;
    p.bufs.push_back(BufferSpec{"R", Role::Weights, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"gamma", Role::Input, 8192 * 4, bytes_of(gamma)});
    p.bufs.push_back(BufferSpec{"rinv", Role::Output, static_cast<size_t>(T) * 16, {}});
    p.bufs.push_back(BufferSpec{"xq", Role::Output, static_cast<size_t>(T) * 8192, {}});
    p.bufs.push_back(BufferSpec{"xd", Role::Output, static_cast<size_t>(T) * 1024, {}});
    p.bufs.push_back(BufferSpec{"xs", Role::Output, static_cast<size_t>(T) * 2048, {}});
    p.bufs.push_back(BufferSpec{"xn", Role::Output, OX ? static_cast<size_t>(T) * 8192 * 4 : 16, {}});
    p.checks = {Check{2, Elem::F32, 0.0, 2e-6}};
    if (OX) p.checks.push_back(Check{6, Elem::F32, 1e-30, 2e-6});
    p.note = strf("T %u tpw %u out_xn %u", T, TPW, OX);
    p.weight_bytes = static_cast<uint64_t>(T) * (32768 + 8192 + 1024 + 2048 + 16);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PCN{a[0], a[1], a[2], a[3], a[4], a[5], OX ? a[6] : 0, T, 0}, 4, (T + TPW - 1) / TPW)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[2].resize(static_cast<size_t>(T) * 16);
      for (size_t i = 0; i < static_cast<size_t>(T) * 4; ++i) put_f(out.expected[2], i, rinv[i]);
      if (OX) {
        out.expected[6].resize(static_cast<size_t>(T) * 8192 * 4);
        for (size_t i = 0; i < xnall->size(); ++i) put_f(out.expected[6], i, (*xnall)[i]);
      }
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      for (uint32_t t = 0; t < T; ++t) {
        const int8_t* q = reinterpret_cast<const int8_t*>(got[3].data()) + static_cast<size_t>(t) * 8192;
        const float* d = reinterpret_cast<const float*>(got[4].data()) + static_cast<size_t>(t) * 256;
        const int32_t* s = reinterpret_cast<const int32_t*>(got[5].data()) + static_cast<size_t>(t) * 512;
        const float* v = &(*xnall)[static_cast<size_t>(t) * 8192];
        for (size_t b = 0; b < 256; ++b) {
          float m = 0;
          for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(v[32 * b + i]));
          int32_t s0 = 0, s1 = 0;
          for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[32 * b + i];
          if (s[2 * b] != s0 || s[2 * b + 1] != s1) return strf("token %u block %zu: half sums do not match q", t, b);
          if (m == 0.0f) { if (d[b] != 0.0f) return strf("token %u block %zu: zero block with d = %g", t, b, static_cast<double>(d[b])); continue; }
          if (std::fabs(d[b] - m / 127.0) > 2e-6 * (m / 127.0)) return strf("token %u block %zu: d = %.9g, expected %.9g", t, b, static_cast<double>(d[b]), m / 127.0);
          for (int i = 0; i < 32; ++i)
            if (std::fabs(q[32 * b + i] - static_cast<double>(v[32 * b + i]) * 127.0 / m) > 0.5 + 2e-3) return strf("token %u block %zu element %d: q = %d for scaled value %.5f", t, b, i, q[32 * b + i], static_cast<double>(v[32 * b + i]) * 127.0 / m);
        }
      }
      return "";
    };
    return p;
  };
}

RUE_KERNEL(pf_hc_write) {
  k.doc = "prefill chunk: R' = R + y * 2 sigmoid(lo[256+s]/4) for T tokens x 4 streams (stand-alone hc_write; fused into epilogues in the pipeline)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 256);
  k.spec_axis("tpt", 1, {1, 2, 4, 8}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"T", 1}}, Params{{"T", 3}}, Params{{"T", 17}}, Params{{"T", 70}}};
  k.bench_shapes = {Params{{"T", 2048}}, Params{{"T", 512}}, Params{{"T", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), wg = c.variant.u32("wg"), TPT = c.variant.u32("tpt"), stride = 260;
    const bool adv = c.kind == "adversarial";
    const uint64_t base = c.rng.u64();
    std::vector<float> R(static_cast<size_t>(T) * 8192), y(static_cast<size_t>(T) * 2048), lo(static_cast<size_t>(T) * stride), want(R.size());
    for (uint32_t t = 0; t < T; ++t) {
      Rng cr(mix64(base ^ (0x1000u + t)));
      for (int i = 0; i < 2048; ++i) y[static_cast<size_t>(t) * 2048 + i] = static_cast<float>(cr.normal() * (adv ? 1e4 : 1.0));
      for (int i = 0; i < 8192; ++i) R[static_cast<size_t>(t) * 8192 + i] = static_cast<float>(cr.normal() * (adv ? 1e3 : 1.0));
      for (uint32_t i = 0; i < stride; ++i) lo[static_cast<size_t>(t) * stride + i] = static_cast<float>(cr.normal() * (adv ? 30.0 : 4.0));
    }
    auto tol = std::make_shared<std::vector<double>>(R.size());
    for (uint32_t t = 0; t < T; ++t)
      for (int s = 0; s < 4; ++s) {
        const double w = 2.0 * sigmoid(static_cast<double>(lo[static_cast<size_t>(t) * stride + 256 + s]) * 0.25);
        for (int i = 0; i < 2048; ++i) {
          const size_t e = static_cast<size_t>(t) * 8192 + s * 2048 + i;
          want[e] = static_cast<float>(R[e] + static_cast<double>(y[static_cast<size_t>(t) * 2048 + i]) * w);
          (*tol)[e] = 5e-6 * (std::fabs(static_cast<double>(R[e])) + std::fabs(static_cast<double>(y[static_cast<size_t>(t) * 2048 + i])) * w) + 1e-30;
        }
      }
    Problem p;
    p.bufs.push_back(BufferSpec{"rin", Role::Weights, R.size() * 4, bytes_of(R)});
    p.bufs.push_back(BufferSpec{"y", Role::Input, y.size() * 4, bytes_of(y)});
    p.bufs.push_back(BufferSpec{"lo", Role::Input, lo.size() * 4, bytes_of(lo)});
    p.bufs.push_back(BufferSpec{"rout", Role::Output, R.size() * 4, {}});
    p.checks = {Check{3, Elem::F32, 1e-30, 0.0}};
    p.note = strf("T %u wg %u tpt %u", T, wg, TPT);
    p.weight_bytes = static_cast<uint64_t>(T) * (32768 * 2 + 8192);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PCW{a[0], a[1], a[2], a[3], T, stride}, (512 + wg - 1) / wg, (T + TPT - 1) / TPT)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[3] = bytes_of(want); out.tol[3] = *tol; };
    return p;
  };
}

RUE_KERNEL(pf_emb) {
  k.doc = "prefill chunk start: BF16 embedding rows of T tokens -> four f32 residual streams R [T][4][2048] (host-staged rows or device table gather)";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 128);
  k.spec_axis("gather", 1, {0, 1}, 0);
  k.spec_axis("tpt", 2, {1, 2, 4}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"T", 1}}, Params{{"T", 3}}, Params{{"T", 17}}, Params{{"T", 70}}};
  k.bench_shapes = {Params{{"T", 2048}}, Params{{"T", 512}}, Params{{"T", 4096}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), wg = c.variant.u32("wg"), G = c.variant.u32("gather"), TPT = c.variant.u32("tpt");
    constexpr uint32_t kVocab = 4096;
    Rng rng(c.rng.u64());
    std::vector<uint8_t> table = random_bf16(rng, static_cast<size_t>(kVocab) * 2048, 1.0);
    std::vector<uint32_t> tok(T);
    for (auto& t : tok) t = rng.below(kVocab);
    std::vector<uint8_t> rows(static_cast<size_t>(T) * 4096);
    for (uint32_t t = 0; t < T; ++t) std::memcpy(&rows[static_cast<size_t>(t) * 4096], &table[static_cast<size_t>(tok[t]) * 4096], 4096);
    std::vector<float> want(static_cast<size_t>(T) * 8192);
    for (uint32_t t = 0; t < T; ++t)
      for (int s = 0; s < 4; ++s)
        for (int i = 0; i < 2048; ++i) {
          uint16_t h;
          std::memcpy(&h, &rows[static_cast<size_t>(t) * 4096 + 2 * i], 2);
          want[static_cast<size_t>(t) * 8192 + s * 2048 + i] = bf16_to_f(h);
        }
    Problem p;
    p.bufs.push_back(BufferSpec{"emb", G ? Role::Weights : Role::Input, G ? table.size() : rows.size(), G ? table : rows});
    std::vector<uint8_t> tb(static_cast<size_t>(T) * 4);
    std::memcpy(tb.data(), tok.data(), tb.size());
    p.bufs.push_back(BufferSpec{"tok", Role::Input, tb.size(), tb});
    p.bufs.push_back(BufferSpec{"R", Role::Output, want.size() * 4, {}});
    p.checks = {Check{2, Elem::F32, 0.0, 0.0}};
    p.note = strf("T %u gather %u wg %u tpt %u", T, G, wg, TPT);
    p.weight_bytes = static_cast<uint64_t>(T) * (4096 + 32768);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PCE{a[0], a[1], a[2], T, 4096}, (512 + wg - 1) / wg, (T + TPT - 1) / TPT)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) { out.expected[2] = bytes_of(want); };
    return p;
  };
}
