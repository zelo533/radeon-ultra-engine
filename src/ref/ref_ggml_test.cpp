// Our activation quantisers and integer dot products against llama.cpp's own CPU kernels (libggml-cpu: the x86 AVX512
// builds the oracle runs), on real weight rows of the model. Needs RUE_MODEL and cmake -DRUE_ORACLE_LLAMACPP=<built tree>.
// Quantisation must be bit-identical; the dot products may differ by float summation order only.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

#include "common/common.hpp"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf/gguf.hpp"
#include "quant/quant.hpp"
#include "ref/ggml_math.hpp"

using namespace rue;
using gguf::Type;
namespace gm = rue::ref::gm;

static int g_bad = 0;

static ggml_type to_ggml(Type t) { return static_cast<ggml_type>(static_cast<uint32_t>(t)); }   // same numbering

int main() {
  const std::string model = env_str("RUE_MODEL");
  if (model.empty()) {
    std::printf("RUE_MODEL is not set: skipped\n");
    return 77;
  }
  ggml_cpu_init();
  gguf::File f = gguf::File::open(model);
  std::map<Type, const gguf::Tensor*> first;
  for (const auto& t : f.tensors())
    if (!first.count(t.type) && t.name.find("blk.40.") == std::string::npos) first[t.type] = &t;
  std::mt19937 rng(123);
  const Type order[] = {Type::Q8_0, Type::Q4_K, Type::Q5_K, Type::Q6_K, Type::IQ4_XS, Type::IQ3_S, Type::IQ3_XXS,
                        Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_M, Type::BF16, Type::F32};
  for (Type ty : order) {
    auto it = first.find(ty);
    if (it == first.end()) {
      std::printf("%-8s no tensor in the file\n", gguf::type_name(ty));
      continue;
    }
    const gguf::Tensor& t = *it->second;
    const size_t K = t.dims[0];
    const ggml_type_traits_cpu* tr = ggml_get_type_traits_cpu(to_ggml(ty));
    const ggml_type vdt = tr->vec_dot_type;
    const ggml_type_traits_cpu* qtr = ggml_get_type_traits_cpu(vdt);
    size_t qbad = 0, nq = 0;
    double worst = 0;
    const uint64_t total_rows = t.n_rows();
    for (int trial = 0; trial < 6; ++trial) {
      std::vector<float> x(K);
      std::normal_distribution<float> nd(0.f, 1.f + trial);
      for (auto& v : x) v = nd(rng);
      x[rng() % K] *= 30.f;                    // an outlier
      if (trial == 5) for (size_t i = 0; i < K; i += 7) x[i] = 0.f;
      // ---- our quantisation vs ggml's
      gm::ActBufs a;
      a.x = x.data();
      a.n = K;
      std::vector<gm::BlockQ8_0> q0(K / 32 + 1);
      std::vector<gm::BlockQ8_K> qk(K / 256 + 1);
      std::vector<uint16_t> bf(K);
      std::vector<uint8_t> gq(K * 4);
      qtr->from_float(x.data(), gq.data(), static_cast<int64_t>(K));
      switch (gm::act_format(ty)) {
        case gm::ActFmt::Q8_0:
          gm::quantize_q8_0(x.data(), q0.data(), K);
          qbad += std::memcmp(q0.data(), gq.data(), (K / 32) * sizeof(gm::BlockQ8_0)) != 0;
          a.q8_0 = q0.data();
          break;
        case gm::ActFmt::Q8_K:
          gm::quantize_q8_K(x.data(), qk.data(), K);
          qbad += std::memcmp(qk.data(), gq.data(), (K / 256) * sizeof(gm::BlockQ8_K)) != 0;
          a.q8_k = qk.data();
          break;
        case gm::ActFmt::BF16:
          gm::quantize_bf16(x.data(), bf.data(), K);
          qbad += std::memcmp(bf.data(), gq.data(), K * 2) != 0;
          a.bf16 = bf.data();
          break;
        case gm::ActFmt::F32: break;
      }
      ++nq;
      // ---- dot products of 48 rows spread over the tensor
      for (int r = 0; r < 48; ++r) {
        const uint64_t row = (total_rows / 48) * r + (rng() % std::max<uint64_t>(1, total_rows / 48));
        const uint8_t* w = t.data + row * t.row_bytes();
        float g = 0;
        tr->vec_dot(static_cast<int>(K), &g, 0, w, 0, ty == Type::F32 ? static_cast<const void*>(x.data()) : static_cast<const void*>(gq.data()), 0, 1);
        const float m = gm::vec_dot(ty, w, a, K);
        // magnitude for the tolerance: sum |w_i * xq_i| through the decoders
        std::vector<float> wf(K), xq(K);
        quant::dequantize_rows(t, row, 1, wf.data());
        switch (gm::act_format(ty)) {
          case gm::ActFmt::Q8_0: gm::dequantize_q8_0(q0.data(), xq.data(), K); break;
          case gm::ActFmt::Q8_K: gm::dequantize_q8_K(qk.data(), xq.data(), K); break;
          case gm::ActFmt::BF16: for (size_t i = 0; i < K; ++i) xq[i] = gm::bf16_to_f32(bf[i]); break;
          case gm::ActFmt::F32: xq = x; break;
        }
        double mag = 0;
        for (size_t i = 0; i < K; ++i) mag += std::fabs(static_cast<double>(wf[i]) * xq[i]);
        const double rel = std::fabs(static_cast<double>(g) - m) / std::max(mag, 1e-30);
        worst = std::max(worst, rel);
        if (rel > 2e-6) {
          ++g_bad;
          std::fprintf(stderr, "%s row %llu: ggml %.9g ours %.9g (mag %.3g)\n", gguf::type_name(ty), static_cast<unsigned long long>(row), g, m, mag);
        }
      }
    }
    std::printf("%-8s K=%-5zu activation format %-4s: quantiser %s (%zu vectors), dot products 288 rows: worst |ggml - ours| / sum|terms| = %.2e\n",
                gguf::type_name(ty), K, ggml_type_name(vdt), qbad ? "DIFFERENT" : "bit-identical", nq, worst);
    g_bad += qbad ? 1 : 0;
  }
  std::printf("ref_ggml_test: %s\n", g_bad ? "FAILED" : "ok");
  return g_bad ? 1 : 0;
}
