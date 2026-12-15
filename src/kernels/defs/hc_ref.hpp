// CPU-side helpers shared by the hyper-connection / n-gram / step-start kernel registrations.
// Not a translation unit of its own: included by defs/hc_*.cpp, defs/ple_*.cpp, defs/step_*.cpp.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

namespace hcref {
using namespace rue;
using namespace rue::kernels;

constexpr double kEps = 9.999999974752427e-07;   // f_norm_rms_eps as float32

inline uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
inline float get_f(const std::vector<uint8_t>& b, size_t i) { float v; std::memcpy(&v, b.data() + 4 * i, 4); return v; }
inline void put_f(std::vector<uint8_t>& b, size_t i, float v) { std::memcpy(b.data() + 4 * i, &v, 4); }
inline std::vector<uint8_t> bytes_of(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
inline uint16_t f32_to_bf16(float f) {   // round to nearest even
  uint32_t u; std::memcpy(&u, &f, 4);
  if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>(u >> 16);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
inline float bf16_to_f(uint16_t h) { uint32_t u = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float round_bf16(float f) { return bf16_to_f(f32_to_bf16(f)); }
inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu(double x) { return x / (1.0 + std::exp(-x)); }

// fp16 scale with magnitude 0.125 .. 2 (always a normal finite number)
inline uint16_t sane_scale(Rng& r) {
  uint32_t sign = r.u32() & 1u, e = 12u + r.below(4), m = r.u32() & 0x3FFu;
  return static_cast<uint16_t>((sign << 15) | (e << 10) | m);
}
// random Q8_0 matrix in the GGUF layout (34-byte blocks). adv: extreme scales and quants.
inline std::vector<uint8_t> random_q8(Rng& rng, uint32_t rows, uint32_t K, bool adv, double scale_mul = 1.0) {
  const uint32_t nb = K / 32;
  std::vector<uint8_t> w(static_cast<size_t>(rows) * nb * 34);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t b = 0; b < nb; ++b) {
      uint8_t* blk = w.data() + (static_cast<size_t>(r) * nb + b) * 34;
      uint16_t d;
      if (!adv) {
        d = sane_scale(rng);
        if (scale_mul != 1.0) d = f32_to_f16(static_cast<float>(f16_to_f32(d) * scale_mul));
        for (int i = 0; i < 32; ++i) blk[2 + i] = static_cast<uint8_t>(rng.u32() >> 24);
      } else {
        static const uint16_t scales[] = {0x3C00, 0x2000, 0x0000, 0xBC00, 0x3800, 0x3400};
        d = scales[(r + b) % 6];
        for (int i = 0; i < 32; ++i) {
          int mode = static_cast<int>(r % 4);
          int8_t q = mode == 0 ? -128 : mode == 1 ? 127 : mode == 2 ? static_cast<int8_t>(i % 2 ? -128 : 127) : static_cast<int8_t>(rng.u32() >> 24);
          blk[2 + i] = static_cast<uint8_t>(q);
        }
      }
      std::memcpy(blk, &d, 2);
    }
  return w;
}
inline std::vector<uint8_t> random_bf16(Rng& rng, size_t n, double sd) {
  std::vector<uint8_t> w(n * 2);
  for (size_t i = 0; i < n; ++i) {
    uint16_t h = f32_to_bf16(static_cast<float>(rng.normal() * sd));
    std::memcpy(w.data() + 2 * i, &h, 2);
  }
  return w;
}

// ---- the stream norm as the GPU computes it (float sums are replaced by double: the difference is ulps) ------------------
// xn = (R * scale) * gamma, scale = 1 / sqrt(mean(R^2) + eps); returns scale.
inline float norm_stream(const float* r, const float* g, float* xn) {
  double ss = 0;
  for (int i = 0; i < 2048; ++i) ss += static_cast<double>(r[i]) * r[i];
  const float mean = static_cast<float>(ss / 2048.0);
  const float scale = 1.0f / std::sqrt(mean + static_cast<float>(kEps));
  for (int i = 0; i < 2048; ++i) xn[i] = (r[i] * scale) * g[i];
  return scale;
}

// elements of v whose act32 quantisation can legitimately differ between the GPU and this CPU code: v * inv is within `win`
// of a half-integer (the inputs of the GPU quantiser differ from the CPU's by a few ulp: sums in another order, exp/sqrt not
// correctly rounded)
inline std::vector<uint32_t> ambiguous(const float* v, size_t n, double win = 3e-4) {
  std::vector<uint32_t> out;
  for (size_t b = 0; b < n / 32; ++b) {
    float m = 0;
    for (int i = 0; i < 32; ++i) m = std::fmax(m, std::fabs(v[32 * b + i]));
    if (!(m > 0) || !std::isfinite(m)) continue;
    const double inv = 127.0 / m;
    for (int i = 0; i < 32; ++i) {
      const double t = static_cast<double>(v[32 * b + i]) * inv;
      const double f = std::fabs(t) - std::floor(std::fabs(t));
      if (std::fabs(f - 0.5) < win + 1e-6 * std::fabs(t)) out.push_back(static_cast<uint32_t>(32 * b + i));
    }
  }
  return out;
}

struct DotOut {
  std::vector<double> y, tol, abs;   // abs[r] = sum of |terms| (the scale of every tolerance)
};
// y[r] = sum_b d_w * d_x * (int dot of the block), W = Q8_0 rows (GGUF layout, K per row), a = act32 of the input.
// tol[r] = 2e-5 * sum of |terms| + the effect of flipping every element of `amb` by one quantisation step.
inline DotOut q8_dot(const uint8_t* W, uint32_t rows, uint32_t K, const Act32& a, const std::vector<uint32_t>& amb) {
  const uint32_t nb = K / 32;
  DotOut o;
  o.y.resize(rows);
  o.tol.resize(rows);
  o.abs.resize(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    double s = 0, abs_sum = 0;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* blk = W + (static_cast<size_t>(r) * nb + b) * 34;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      long long dot = 0, adot = 0;
      for (int i = 0; i < 32; ++i) {
        long long t = static_cast<long long>(static_cast<int8_t>(blk[2 + i])) * a.q[32 * b + i];
        dot += t;
        adot += t < 0 ? -t : t;
      }
      const double sc = static_cast<double>(f16_to_f32(dh)) * static_cast<double>(a.d[b]);
      s += sc * static_cast<double>(dot);
      abs_sum += std::fabs(sc) * static_cast<double>(adot);
    }
    double slack = 0;
    for (uint32_t e : amb) {
      const uint32_t b = e / 32;
      const uint8_t* blk = W + (static_cast<size_t>(r) * nb + b) * 34;
      uint16_t dh;
      std::memcpy(&dh, blk, 2);
      slack += std::fabs(static_cast<double>(f16_to_f32(dh))) * std::fabs(static_cast<double>(a.d[b])) * std::abs(static_cast<int>(static_cast<int8_t>(blk[2 + (e % 32)])));
    }
    o.y[r] = s;
    o.abs[r] = abs_sum;
    o.tol[r] = 2e-5 * abs_sum + slack + 1e-30;
  }
  return o;
}

// ---- row-exactness across COLS: the output words of a column must not depend on COLS ---------------------------------------
// Every variant of one (shape, kind) runs in one process with the same seed and the same column data; the first variant that
// runs stores the hash of each column's output, every later one must reproduce it.
inline std::string cross_cols_check(const std::string& key, const std::vector<std::vector<uint8_t>>& cols) {
  static std::map<std::string, uint64_t> seen;
  for (size_t c = 0; c < cols.size(); ++c) {
    const std::string k = key + "/col" + std::to_string(c);
    const uint64_t h = fnv(cols[c].data(), cols[c].size());
    auto it = seen.find(k);
    if (it == seen.end()) seen[k] = h;
    else if (it->second != h) return "row-exact violated: output words of column " + std::to_string(c) + " differ from an earlier variant of the same data (" + key + ")";
  }
  return "";
}

// ---- real data: oracle dumps (RUE_ORACLE) and the model file (RUE_MODEL) ---------------------------------------------------
inline bool have_oracle() {
  const std::string r = oracle_root();
  return !r.empty() && have_model();
}
// positions with full dumps in acts/short24
inline int short24_pos(int idx) {
  static const int p[6] = {0, 1, 2, 3, 7, 23};
  return p[idx % 6];
}
inline const OracleSet& short24() {
  static OracleSet s(oracle_root() + "/acts/short24");
  return s;
}
inline std::vector<float> node_f32(const OracleSet& o, int pos, const std::string& name, size_t nth = 0) {
  return o.load_f32(o.get(pos, name, nth));
}
// the n-th node of position `pos` whose op is `op` and whose srcs contain `src_substr`
inline const OracleNode* find_by_src(const OracleSet& o, int pos, const std::string& op, const std::string& src_substr, size_t nth = 0) {
  size_t k = 0;
  for (const OracleNode& n : o.nodes())
    if (n.pos == pos && n.op == op && n.srcs.find(src_substr) != std::string::npos)
      if (k++ == nth) return &n;
  return nullptr;
}
inline std::vector<float> tensor_f32_rows(const gguf::Tensor& t, uint64_t row0, uint64_t nrows) {
  std::vector<float> v(nrows * t.row_elems());
  quant::dequantize_rows(t, row0, nrows, v.data());
  return v;
}

// ---- one hyper-connection module of the real model at one oracle position ---------------------------------------------------
inline std::string hc_tensor_name(int layer, int side, const char* kind) {
  return "blk." + std::to_string(layer) + ".hc_" + (side ? "ffn" : "attn") + "_" + kind + ".weight";
}
inline const gguf::Tensor& hc_tensor(int layer, int side, const char* kind) { return model_file().get(hc_tensor_name(layer, side, kind)); }

// the residual that goes INTO the hc read of (layer, side) at the oracle position `pos`  (8192 floats, stream major)
inline std::vector<float> real_R(int layer, int side, int pos) {
  const OracleSet& o = short24();
  if (side == 1) return node_f32(o, pos, "hc_combine-" + std::to_string(layer));
  if (layer == 0) return node_f32(o, pos, "hc_init");
  std::vector<float> r = node_f32(o, pos, "l_last-" + std::to_string(layer - 1));
  if (layer == 1) {   // the n-gram module acts on R before this read: R + (gated value + conv)   (MODEL.md 4.5)
    const std::vector<float> gv = node_f32(o, pos, "ple_gated_value-1"), cv = node_f32(o, pos, "ple_conv_out-1");
    for (size_t i = 0; i < r.size(); ++i) r[i] = r[i] + (gv[i] + cv[i]);
  }
  return r;
}
struct RealHc {
  std::vector<float> R, gamma, lo_raw, gate, mixed;   // lo_raw = the 260 outputs of Wdi . hc_norm (before the 1/4 scale)
};
inline RealHc real_hc(int layer, int side, int pos) {
  const OracleSet& o = short24();
  RealHc h;
  h.R = real_R(layer, side, pos);
  const gguf::Tensor& g = hc_tensor(layer, side, "norm");
  h.gamma.resize(8192);
  std::memcpy(h.gamma.data(), g.data, 8192 * 4);
  const OracleNode* mm = find_by_src(o, pos, "MUL_MAT", hc_tensor_name(layer, side, "down_inject"));
  if (!mm) fail("oracle: no MUL_MAT node for %s at position %d", hc_tensor_name(layer, side, "down_inject").c_str(), pos);
  h.lo_raw = o.load_f32(*mm);
  h.gate = node_f32(o, pos, "hc_gate-" + std::to_string(layer), static_cast<size_t>(side));
  h.mixed = node_f32(o, pos, "hc_mixed-" + std::to_string(layer), static_cast<size_t>(side));
  return h;
}

// the final mixer (output_hc_*) at an oracle position: R = residual after block 39
struct RealHead {
  std::vector<float> R, gamma, lo_raw, gate, result;
};
inline RealHead real_head(int pos) {
  const OracleSet& o = short24();
  RealHead h;
  h.R = node_f32(o, pos, "l_last-39");
  const gguf::Tensor& g = model_file().get("output_hc_norm.weight");
  h.gamma.resize(8192);
  std::memcpy(h.gamma.data(), g.data, 8192 * 4);
  const OracleNode* mm = find_by_src(o, pos, "MUL_MAT", "output_hc_down.weight");
  if (!mm) fail("oracle: no MUL_MAT node for output_hc_down.weight at position %d", pos);
  h.lo_raw = o.load_f32(*mm);
  h.gate = node_f32(o, pos, "hc_gate");
  h.result = node_f32(o, pos, "result_norm");
  return h;
}

// one line per real-data run on stderr: the deviation of the GPU result from the llama.cpp oracle
inline void report_oracle(const char* kernel, const std::string& what, double max_abs_err, double max_abs_val, double max_ratio_to_abs_terms) {
  std::fprintf(stderr, "ORACLE %s %s max_abs_err=%.3g max_abs_value=%.3g max_err_over_sum_abs_terms=%.3g\n", kernel, what.c_str(), max_abs_err, max_abs_val, max_ratio_to_abs_terms);
}
}  // namespace hcref
