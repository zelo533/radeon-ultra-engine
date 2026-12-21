// Mistral 5 Nano (nemochonk) CPU reference: see nc_ref.hpp. Source lines named below are of llama.cpp 77ea610b2.
#include "ref/nc_ref.hpp"

#if defined(__AVX512BF16__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "quant/quant.hpp"
#include "ref/ggml_math.hpp"
#include "ref/threads.hpp"

namespace rue::ref::nc {

namespace gm = rue::ref::gm;
using gguf::Type;

// ---------------------------------------------------------------------------------------------------------------------
// dot products
// ---------------------------------------------------------------------------------------------------------------------
static inline float reduce16(const float* v) {   // _mm512_reduce_add_ps as GCC's header writes it
  float r8[8], r4[4];
  for (int l = 0; l < 8; ++l) r8[l] = v[l] + v[l + 8];
  for (int l = 0; l < 4; ++l) r4[l] = r8[l] + r8[l + 4];
  const float a = r4[0] + r4[2], b = r4[1] + r4[3];
  return a + b;
}

// vdpbf16ps emulated: per lane acc += x[2l+1]*y[2l+1], then acc += x[2l]*y[2l] (exact products, fused adds; the
// instruction's denormal flushing is not reproduced), the rest as ggml_vec_dot_bf16
float dot_bf16_emul(const uint16_t* x, const uint16_t* y, size_t n) {
  size_t i = 0;
  double sumf = 0;
  float c[2][16] = {};
  for (; i + 64 <= n; i += 64)
    for (int a = 0; a < 2; ++a)
      for (int l = 0; l < 16; ++l) {
        const size_t k = i + a * 32 + 2 * l;
        c[a][l] = std::fmaf(gm::bf16_to_f32(x[k + 1]), gm::bf16_to_f32(y[k + 1]), c[a][l]);
        c[a][l] = std::fmaf(gm::bf16_to_f32(x[k]), gm::bf16_to_f32(y[k]), c[a][l]);
      }
  sumf += static_cast<double>(reduce16(c[0]));
  sumf += static_cast<double>(reduce16(c[1]));
  for (; i < n; ++i) sumf += static_cast<double>(gm::bf16_to_f32(x[i]) * gm::bf16_to_f32(y[i]));
  return static_cast<float>(sumf);
}

bool have_bf16_instructions() {
#if defined(__AVX512BF16__)
  return true;
#else
  return false;
#endif
}

// ggml_vec_dot_bf16 (vec.cpp 137): two vdpbf16ps accumulators over 64-element steps, each reduced into a double
float dot_bf16_ggml(const uint16_t* x, const uint16_t* y, size_t n) {
#if defined(__AVX512BF16__)
  size_t i = 0;
  double sumf = 0;
  __m512 c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps();
  for (; i + 64 <= n; i += 64) {
    c1 = _mm512_dpbf16_ps(c1, (__m512bh)_mm512_loadu_si512(x + i), (__m512bh)_mm512_loadu_si512(y + i));
    c2 = _mm512_dpbf16_ps(c2, (__m512bh)_mm512_loadu_si512(x + i + 32), (__m512bh)_mm512_loadu_si512(y + i + 32));
  }
  sumf += static_cast<double>(_mm512_reduce_add_ps(c1));
  sumf += static_cast<double>(_mm512_reduce_add_ps(c2));
  for (; i < n; ++i) sumf += static_cast<double>(gm::bf16_to_f32(x[i]) * gm::bf16_to_f32(y[i]));
  return static_cast<float>(sumf);
#else
  return dot_bf16_emul(x, y, n);
#endif
}

static constexpr int8_t kFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ggml_vec_dot_mxfp4_q8_0, x86 __AVX2__ branch (arch/x86/quants.c 1000): blocks in pairs; lane l of a block = the integer
// sum of its elements 4l..4l+3 (low nibbles are elements 0..15, high nibbles 16..31); accum1 += scale0 * lane (even blocks),
// accum2 += scale1 * lane (odd blocks), scale = fp16(d_y) * e8m0_half(e_x); hsum_float_8(accum1 + accum2); an odd last block
// goes through the scalar tail.
float dot_mxfp4_q8_0_x86(const uint8_t* xr, const uint8_t* yr, size_t n) {
  const size_t nb = n / 32;
  float acc[2][8] = {};
  size_t ib = 0;
  for (; ib + 1 < nb; ib += 2) {
    for (int h = 0; h < 2; ++h) {
      const uint8_t* xb = xr + (ib + h) * 17;
      const uint8_t* yb = yr + (ib + h) * 34;
      uint16_t d;
      std::memcpy(&d, yb, 2);
      const int8_t* q8 = reinterpret_cast<const int8_t*>(yb + 2);
      int8_t w[32];
      for (int j = 0; j < 16; ++j) {
        w[j] = kFp4[xb[1 + j] & 0x0F];
        w[j + 16] = kFp4[xb[1 + j] >> 4];
      }
      const float scale = gm::f16_to_f32(d) * quant::e8m0_to_f32_half(xb[0]);
      for (int l = 0; l < 8; ++l) {
        int s = 0;
        for (int j = 0; j < 4; ++j) s += w[4 * l + j] * q8[4 * l + j];
        acc[h][l] = std::fmaf(scale, static_cast<float>(s), acc[h][l]);
      }
    }
  }
  float t[8];
  for (int l = 0; l < 8; ++l) t[l] = acc[0][l] + acc[1][l];
  float r[4];
  for (int l = 0; l < 4; ++l) r[l] = t[l + 4] + t[l];
  float sumf = (r[0] + r[2]) + (r[1] + r[3]);
  for (; ib < nb; ++ib) {   // scalar tail (quants.c 1073)
    const uint8_t* xb = xr + ib * 17;
    const uint8_t* yb = yr + ib * 34;
    uint16_t d16;
    std::memcpy(&d16, yb, 2);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(yb + 2);
    const float d = gm::f16_to_f32(d16) * quant::e8m0_to_f32_half(xb[0]);
    int sumi1 = 0, sumi2 = 0;
    for (int j = 0; j < 16; ++j) {
      sumi1 += q8[j] * kFp4[xb[1 + j] & 0xf];
      sumi2 += q8[j + 16] * kFp4[xb[1 + j] >> 4];
    }
    sumf += d * static_cast<float>(sumi1 + sumi2);
  }
  return sumf;
}

// Float mode: exact weights x float activations, 16 fused lanes, lanes summed in double
static float dot_clean(const float* w, const float* x, size_t n) {
  float acc[16] = {};
  size_t i = 0;
  for (; i + 16 <= n; i += 16)
    for (int l = 0; l < 16; ++l) acc[l] = std::fmaf(w[i + l], x[i + l], acc[l]);
  double s = 0;
  for (int l = 0; l < 16; ++l) s += static_cast<double>(acc[l]);
  for (; i < n; ++i) s += static_cast<double>(w[i]) * static_cast<double>(x[i]);
  return static_cast<float>(s);
}
static float dot_bf16w_clean(const uint16_t* w, const float* x, size_t n) {
  float acc[16] = {};
  size_t i = 0;
  for (; i + 16 <= n; i += 16)
    for (int l = 0; l < 16; ++l) {
      uint32_t b = static_cast<uint32_t>(w[i + l]) << 16;
      float wf;
      std::memcpy(&wf, &b, 4);
      acc[l] = std::fmaf(wf, x[i + l], acc[l]);
    }
  double s = 0;
  for (int l = 0; l < 16; ++l) s += static_cast<double>(acc[l]);
  for (; i < n; ++i) s += static_cast<double>(gm::bf16_to_f32(w[i])) * static_cast<double>(x[i]);
  return static_cast<float>(s);
}

int padded_n_kv(int n_cells, int n_ctx) {
  const int pad = ((n_cells + 255) / 256) * 256;
  return std::min(n_ctx, std::max(256, pad));
}

// ---------------------------------------------------------------------------------------------------------------------
// products on the mapped weights
// ---------------------------------------------------------------------------------------------------------------------
namespace {

struct Ctx {
  Mode mode = Mode::Ggml;
  ThreadPool* pool = nullptr;
};

// y = W x for a 2-D tensor {K, rows} of type F32 or BF16
class Lin final : public MatVec {
 public:
  Lin() = default;
  Lin(const gguf::Tensor* t, const Ctx* c) : t_(t), c_(c) {}
  explicit operator bool() const { return t_ != nullptr; }
  int64_t rows() const override { return static_cast<int64_t>(t_->n_rows()); }
  int64_t cols() const override { return static_cast<int64_t>(t_->dims[0]); }
  void mul(const float* x, float* y) const override {
    const size_t K = t_->dims[0], R = t_->n_rows();
    const size_t rb = t_->row_bytes();
    const uint8_t* base = t_->data;
    const size_t chunk = R >= 65536 ? 512 : 16;
    if (t_->type == Type::F32) {
      c_->pool->parallel_for(R, chunk, [&](size_t b, size_t e) {
        for (size_t r = b; r < e; ++r) y[r] = dot_f32(reinterpret_cast<const float*>(base + r * rb), x, K);
      });
    } else if (t_->type == Type::BF16) {
      if (c_->mode == Mode::Ggml) {
        std::vector<uint16_t> xb(K);
        gm::quantize_bf16(x, xb.data(), K);
        c_->pool->parallel_for(R, chunk, [&](size_t b, size_t e) {
          for (size_t r = b; r < e; ++r) y[r] = dot_bf16_ggml(reinterpret_cast<const uint16_t*>(base + r * rb), xb.data(), K);
        });
      } else {
        c_->pool->parallel_for(R, chunk, [&](size_t b, size_t e) {
          for (size_t r = b; r < e; ++r) y[r] = dot_bf16w_clean(reinterpret_cast<const uint16_t*>(base + r * rb), x, K);
        });
      }
    } else if (t_->type == Type::Q8_0) {   // the release files (dense weights Q8_0): ggml's vec_dot_q8_0_q8_0
      std::vector<gm::BlockQ8_0> xq(K / 32);
      gm::quantize_q8_0(x, xq.data(), K);
      gm::ActBufs a;
      a.x = x;
      a.n = K;
      a.q8_0 = xq.data();
      c_->pool->parallel_for(R, chunk, [&](size_t b, size_t e) {
        for (size_t r = b; r < e; ++r) y[r] = gm::vec_dot(Type::Q8_0, base + r * rb, a, K);
      });
    } else {
      fail("nc_ref: %s has type %s, expected F32, BF16 or Q8_0", t_->name.c_str(), gguf::type_name(t_->type));
    }
  }

 private:
  const gguf::Tensor* t_ = nullptr;
  const Ctx* c_ = nullptr;
};

// y = W_e x for a 3-D MXFP4 expert stack {K, rows, n_expert}
class ExpertLin final : public ExpertMatVec {
 public:
  ExpertLin() = default;
  ExpertLin(const gguf::Tensor* t, const Ctx* c) : t_(t), c_(c) {
    if (t->type != Type::MXFP4) fail("nc_ref: %s has type %s, expected MXFP4", t->name.c_str(), gguf::type_name(t->type));
  }
  int64_t rows() const override { return static_cast<int64_t>(t_->dims[1]); }
  int64_t cols() const override { return static_cast<int64_t>(t_->dims[0]); }
  void mul(int expert, const float* x, float* y) const override {
    const size_t K = t_->dims[0], R = t_->dims[1];
    const size_t rb = t_->row_bytes();
    const uint8_t* base = t_->data + static_cast<size_t>(expert) * R * rb;
    if (c_->mode == Mode::Ggml) {
      std::vector<gm::BlockQ8_0> q(K / 32);
      gm::quantize_q8_0(x, q.data(), K);
      const uint8_t* qb = reinterpret_cast<const uint8_t*>(q.data());
      c_->pool->parallel_for(R, 32, [&](size_t b, size_t e) {
        for (size_t r = b; r < e; ++r) y[r] = dot_mxfp4_q8_0_x86(base + r * rb, qb, K);
      });
    } else {
      c_->pool->parallel_for(R, 32, [&](size_t b, size_t e) {
        std::vector<float> w(K);
        for (size_t r = b; r < e; ++r) {
          quant::dequant_mxfp4(base + r * rb, w.data(), K / 32);
          y[r] = dot_clean(w.data(), x, K);
        }
      });
    }
  }

 private:
  const gguf::Tensor* t_ = nullptr;
  const Ctx* c_ = nullptr;
};

const float* f32p(const gguf::Tensor* t) {
  if (!t) return nullptr;
  if (t->type != Type::F32) fail("nc_ref: %s has type %s, expected F32", t->name.c_str(), gguf::type_name(t->type));
  return reinterpret_cast<const float*>(t->data);
}

struct Block {
  // hyper-connections (trunk only)
  const float *hc_attn_read = nullptr, *hc_attn_mix = nullptr, *hc_attn_write = nullptr;
  const float *hc_ffn_read = nullptr, *hc_ffn_mix = nullptr, *hc_ffn_write = nullptr, *hc_moe_read = nullptr;
  const float *attn_norm = nullptr, *ffn_norm = nullptr, *ffn_pre_exp_norm = nullptr;
  // mixer
  Lin wq, wk, wv, wo, wg, ssm_alpha, ssm_beta;
  GdpWeights gdp;
  Lin idx_q_b, idx_k, idx_proj;
  const float *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
  // FFN
  Lin ffn_up, ffn_down;
  Lin gate_inp, latent_down, latent_up, up_shexp, down_shexp;
  ExpertLin up_exps, down_exps;
  const float *exp_probs_b = nullptr, *routed_norm = nullptr;
  LatentMoe moe;
  // MTP
  Lin eh_proj;
  const float *enorm = nullptr, *hnorm = nullptr, *shared_head_norm = nullptr;
};

std::string lname(int il, const char* what) { return "L" + std::to_string(il) + "." + what; }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// config
// ---------------------------------------------------------------------------------------------------------------------
std::string Config::describe() const {
  std::ostringstream s;
  int n_gdp = 0, n_mqa = 0, n_moe = 0, n_dense = 0, n_none = 0;
  for (int i = 0; i < n_layer; ++i) {
    (is_gdp(i) ? n_gdp : n_mqa)++;
    if (is_moe(i)) ++n_moe;
    else if (n_ff[i]) ++n_dense;
    else ++n_none;
  }
  s << "blocks " << n_layer << " trunk + " << (n_layer_all - n_layer) << " MTP; embd " << n_embd << ", vocab " << n_vocab
    << ", streams " << n_stream << "\n";
  s << "mixers: " << n_gdp << " GDP (h " << gdp.h << ", d " << gdp.d << ", v " << gdp.v << ", r " << gdp.r << ", channels "
    << gdp.channels() << "), " << n_mqa << " MQA (" << n_head << " heads x " << head_dim << ", 1 kv head, indexer "
    << idx_heads << " x " << idx_dim << " top-" << idx_top_k << ")\n";
  s << "FFN: " << n_moe << " MoE (" << n_expert << " experts, top " << router.n_used << ", latent " << latent
    << ", ff " << (n_moe ? *std::max_element(n_ff_exp.begin(), n_ff_exp.end()) : 0) << ", scale " << router.scale
    << ", bias on " << (router.bias_on_logits ? "logits" : "scores") << "), " << n_dense << " dense relu^2, " << n_none
    << " without FFN\n";
  s << "eps rms " << rms_eps << ", layer norm " << ln_eps << "; decay_min " << decay_min << "; relu clamp " << relu_limit;
  return s.str();
}

Config read_config(const gguf::File& f) {
  const std::string arch(f.get_string("general.architecture"));
  if (arch != "nemochonk") fail("%s: architecture '%s', expected nemochonk", f.path().c_str(), arch.c_str());
  auto key = [](const char* k) { return std::string("nemochonk.") + k; };
  auto per_layer = [&](const char* k, int n) {
    std::vector<int> v;
    if (f.info(key(k)).type == gguf::MetaType::Array) {
      for (auto x : f.array_ints(key(k))) v.push_back(static_cast<int>(x));
    } else {
      v.assign(n, static_cast<int>(f.get_int(key(k))));
    }
    if (static_cast<int>(v.size()) != n) fail("%s: %s has %zu entries for %d blocks", f.path().c_str(), k, v.size(), n);
    return v;
  };
  Config c;
  c.n_layer_all = static_cast<int>(f.get_uint(key("block_count")));
  const int nextn = f.has(key("nextn_predict_layers")) ? static_cast<int>(f.get_uint(key("nextn_predict_layers"))) : 0;
  if (nextn > 1) fail("nc_ref: %d nextn layers, at most 1 supported", nextn);
  c.n_layer = c.n_layer_all - nextn;
  c.has_mtp = nextn == 1;
  c.n_embd = static_cast<int>(f.get_uint(key("embedding_length")));
  c.n_head = static_cast<int>(f.get_uint(key("attention.head_count")));
  c.head_dim = static_cast<int>(f.get_uint(key("attention.key_length")));
  if (static_cast<int>(f.get_uint(key("attention.value_length"))) != c.head_dim) fail("nc_ref: key and value lengths differ");
  c.n_stream = static_cast<int>(f.get_uint(key("hyper_connection.count")));
  c.n_expert = static_cast<int>(f.get_uint(key("expert_count")));
  c.n_used = static_cast<int>(f.get_uint(key("expert_used_count")));
  c.latent = static_cast<int>(f.get_uint(key("moe_latent_size")));
  c.idx_heads = static_cast<int>(f.get_uint(key("attention.indexer.head_count")));
  c.idx_dim = static_cast<int>(f.get_uint(key("attention.indexer.key_length")));
  c.idx_top_k = static_cast<int>(f.get_uint(key("attention.indexer.top_k")));
  c.rms_eps = static_cast<float>(f.get_float(key("attention.layer_norm_rms_epsilon")));
  c.ln_eps = static_cast<float>(f.get_float(key("attention.layer_norm_epsilon")));
  c.decay_min = f.has(key("ssm.decay_min")) ? static_cast<float>(f.get_float(key("ssm.decay_min"))) : 0.0f;
  const int d_conv = static_cast<int>(f.get_uint(key("ssm.conv_kernel")));
  const int n_group = static_cast<int>(f.get_uint(key("ssm.group_count")));
  const int d_state = static_cast<int>(f.get_uint(key("ssm.state_size")));
  const int dt_rank = static_cast<int>(f.get_uint(key("ssm.time_step_rank")));
  const int d_inner = static_cast<int>(f.get_uint(key("ssm.inner_size")));
  c.gdp.h = n_group;
  c.gdp.d = d_state;
  c.gdp.v = n_group ? d_inner / n_group : 0;
  c.gdp.r = 3;                       // hparams.ssm_householder_count (nemochonk.cpp 25)
  c.relu_limit = 16.0f;              // hparams.relu_clamp (nemochonk.cpp 26)
  c.n_ff = per_layer("feed_forward_length", c.n_layer_all);
  c.n_ff_exp = per_layer("expert_feed_forward_length", c.n_layer_all);
  c.n_head_kv = per_layer("attention.head_count_kv", c.n_layer_all);
  // the checks of load_arch_hparams (nemochonk.cpp 28-79)
  const std::string bias(f.get_string(key("router_bias_space")));
  if (bias != "score" && bias != "logit") fail("nc_ref: router_bias_space '%s'", bias.c_str());
  if (d_state != 128 || dt_rank != n_group || n_group == 0 || n_group > 256 || d_inner != 64 * n_group || d_conv != 4 ||
      c.n_stream != 3 || f.get_uint(key("expert_gating_func")) != 2 || f.get_uint(key("expert_shared_count")) != 1 ||
      c.idx_top_k == 0)
    fail("nc_ref: unsupported nemochonk configuration");
  for (int i = 0; i < c.n_layer_all; ++i) {
    if (c.n_head_kv[i] != 0 && c.n_head_kv[i] != 1) fail("nc_ref: block %d has %d kv heads", i, c.n_head_kv[i]);
    if (i >= c.n_layer && (c.is_gdp(i) || !c.n_ff_exp[i] || c.n_ff[i])) fail("nc_ref: block %d is not an MQA+MoE MTP block", i);
    if (c.n_ff[i] && c.n_ff_exp[i]) fail("nc_ref: block %d has both a dense FFN and experts", i);
  }
  c.router.n_expert = c.n_expert;
  c.router.n_used = c.n_used;
  c.router.bias_on_logits = bias == "logit";
  c.router.norm_w = f.get_bool(key("expert_weights_norm"));
  c.router.norm_eps = 0.0f;          // not loaded by nemochonk (hparams default)
  c.router.scale = static_cast<float>(f.get_float(key("expert_weights_scale")));
  // vocabulary: the output matrix decides (vocab_size is optional)
  const gguf::Tensor& out = f.get("output.weight");
  c.n_vocab = static_cast<int>(out.dims.size() > 1 ? out.dims[1] : 0);
  if (f.has(key("vocab_size")) && static_cast<int>(f.get_uint(key("vocab_size"))) != c.n_vocab)
    fail("nc_ref: vocab_size %d differs from output.weight rows %d", static_cast<int>(f.get_uint(key("vocab_size"))), c.n_vocab);
  return c;
}

// ---------------------------------------------------------------------------------------------------------------------
// the model
// ---------------------------------------------------------------------------------------------------------------------
struct Reference::Impl {
  gguf::File file;
  Config cfg;
  Options opts;
  std::unique_ptr<ThreadPool> pool;
  Ctx ctx;
  std::vector<Block> blk;
  const gguf::Tensor* tok_embd = nullptr;
  Lin output;
  const float *output_norm = nullptr, *hc_head_read = nullptr;

  const gguf::Tensor* T(const std::string& name, std::vector<uint64_t> dims, bool required = true) {
    const gguf::Tensor* t = file.find(name);
    if (!t) {
      if (required) fail("nc_ref: tensor %s missing", name.c_str());
      return nullptr;
    }
    if (t->shape() != dims) {   // shape(): trailing 1s dropped (the release file stores 4 dims)
      std::string got, want;
      for (auto d : t->dims) got += std::to_string(d) + " ";
      for (auto d : dims) want += std::to_string(d) + " ";
      fail("nc_ref: tensor %s has dims [%s], expected [%s]", name.c_str(), got.c_str(), want.c_str());
    }
    return t;
  }

  void bind() {
    const Config& c = cfg;
    const uint64_t E = c.n_embd, S = c.n_stream;
    tok_embd = T("token_embd.weight", {E, static_cast<uint64_t>(c.n_vocab)});
    if (tok_embd->type != Type::BF16 && tok_embd->type != Type::F32 && tok_embd->type != Type::Q8_0) fail("nc_ref: token_embd type %s", gguf::type_name(tok_embd->type));
    output = Lin(T("output.weight", {E, static_cast<uint64_t>(c.n_vocab)}), &ctx);
    output_norm = f32p(T("output_norm.weight", {E}));
    hc_head_read = f32p(T("hc_head_read.weight", {S}));
    blk.resize(c.n_layer_all);
    for (int i = 0; i < c.n_layer_all; ++i) {
      Block& b = blk[i];
      const bool draft = i >= c.n_layer;
      auto n = [&](const char* s) { return "blk." + std::to_string(i) + "." + s; };
      b.attn_norm = f32p(T(n("attn_norm.weight"), {E}));
      if (draft) {
        b.eh_proj = Lin(T(n("nextn.eh_proj.weight"), {2 * E, E}), &ctx);
        b.enorm = f32p(T(n("nextn.enorm.weight"), {E}));
        b.hnorm = f32p(T(n("nextn.hnorm.weight"), {E}));
        b.shared_head_norm = f32p(T(n("nextn.shared_head_norm.weight"), {E}));
      } else {
        b.hc_attn_read = f32p(T(n("hc_attn_read.weight"), {S}));
        b.hc_attn_write = f32p(T(n("hc_attn_write.weight"), {S}));
        b.hc_attn_mix = f32p(T(n("hc_attn_mix.weight"), {S, S}));
      }
      if (c.is_gdp(i)) {
        const uint64_t h = c.gdp.h, d = c.gdp.d * h, v = c.gdp.v * h, r = c.gdp.r;
        b.wq = Lin(T(n("attn_q.weight"), {E, d}), &ctx);
        b.wk = Lin(T(n("attn_k.weight"), {E, d * r}), &ctx);
        b.wv = Lin(T(n("attn_v.weight"), {E, v * r}), &ctx);
        b.wo = Lin(T(n("attn_output.weight"), {v, E}), &ctx);
        b.wg = Lin(T(n("attn_gate.weight"), {E, v}), &ctx);
        b.ssm_alpha = Lin(T(n("ssm_alpha.weight"), {E, h}), &ctx);
        b.ssm_beta = Lin(T(n("ssm_beta.weight"), {E, h * r}), &ctx);
        b.gdp.conv_w = f32p(T(n("ssm_conv1d.weight"), {4, static_cast<uint64_t>(c.gdp.channels())}));
        b.gdp.a = f32p(T(n("ssm_a.weight"), {h}));
        b.gdp.dt_b = f32p(T(n("ssm_dt.bias"), {h}));
        b.gdp.ssm_norm = f32p(T(n("ssm_norm.weight"), {v}));
        b.gdp.decay_min = c.decay_min;
        b.gdp.rms_eps = c.rms_eps;
        b.gdp.l2_eps = 1e-6f;   // build_gdp: build_gdn_l2_norm(..., 1e-6f)
      } else {
        const uint64_t hd = static_cast<uint64_t>(c.head_dim), ih = c.idx_heads, id = c.idx_dim;
        b.wq = Lin(T(n("attn_q.weight"), {E, hd * c.n_head}), &ctx);
        b.wk = Lin(T(n("attn_k.weight"), {E, hd}), &ctx);
        b.wv = Lin(T(n("attn_v.weight"), {E, hd}), &ctx);
        b.wo = Lin(T(n("attn_output.weight"), {hd * c.n_head, E}), &ctx);
        b.idx_q_norm = f32p(T(n("indexer.q_norm.weight"), {E}));
        b.idx_q_norm_b = f32p(T(n("indexer.q_norm.bias"), {E}));
        b.idx_k_norm = f32p(T(n("indexer.k_norm.weight"), {id}));
        b.idx_k_norm_b = f32p(T(n("indexer.k_norm.bias"), {id}));
        b.idx_q_b = Lin(T(n("indexer.attn_q_b.weight"), {E, id * ih}), &ctx);
        b.idx_k = Lin(T(n("indexer.attn_k.weight"), {E, id}), &ctx);
        b.idx_proj = Lin(T(n("indexer.proj.weight"), {E, ih}), &ctx);
      }
      if (!c.has_ffn(i)) continue;
      b.ffn_norm = f32p(T(n("ffn_norm.weight"), {E}));
      if (!draft) {
        b.hc_ffn_read = f32p(T(n("hc_ffn_read.weight"), {S}));
        b.hc_ffn_write = f32p(T(n("hc_ffn_write.weight"), {S}));
        b.hc_ffn_mix = f32p(T(n("hc_ffn_mix.weight"), {S, S}));
      }
      if (!c.is_moe(i)) {
        const uint64_t ff = c.n_ff[i];
        b.ffn_up = Lin(T(n("ffn_up.weight"), {E, ff}), &ctx);
        b.ffn_down = Lin(T(n("ffn_down.weight"), {ff, E}), &ctx);
        continue;
      }
      const uint64_t L = c.latent, F = c.n_ff_exp[i], X = c.n_expert;
      if (!draft) b.hc_moe_read = f32p(T(n("hc_moe_read.weight"), {S}));
      b.ffn_pre_exp_norm = f32p(T(n("ffn_pre_exp_norm.weight"), {E}, !draft));
      b.gate_inp = Lin(T(n("ffn_gate_inp.weight"), {E, X}), &ctx);
      b.exp_probs_b = f32p(T(n("exp_probs_b.bias"), {X}));
      b.latent_down = Lin(T(n("ffn_latent_down.weight"), {E, L}), &ctx);
      b.latent_up = Lin(T(n("ffn_latent_up.weight"), {L, E}), &ctx);
      b.routed_norm = f32p(T(n("ffn_routed_norm.weight"), {L}));
      b.up_exps = ExpertLin(T(n("ffn_up_exps.weight"), {L, F, X}), &ctx);
      b.down_exps = ExpertLin(T(n("ffn_down_exps.weight"), {F, L, X}), &ctx);
      b.up_shexp = Lin(T(n("ffn_up_shexp.weight"), {E, F}), &ctx);
      b.down_shexp = Lin(T(n("ffn_down_shexp.weight"), {F, E}), &ctx);
      LatentMoe& m = b.moe;
      m.gate_inp = &b.gate_inp;
      m.exp_probs_b = b.exp_probs_b;
      m.latent_down = &b.latent_down;
      m.up_exps = &b.up_exps;
      m.down_exps = &b.down_exps;
      m.routed_norm = b.routed_norm;
      m.latent_up = &b.latent_up;
      m.up_shexp = &b.up_shexp;
      m.down_shexp = &b.down_shexp;
      m.router = c.router;
      m.relu_limit = c.relu_limit;
      m.rms_eps = c.rms_eps;
    }
  }

  void embed(int token, float* x) const {
    if (token < 0 || token >= cfg.n_vocab) fail("nc_ref: token %d outside the vocabulary of %d", token, cfg.n_vocab);
    const uint8_t* row = tok_embd->data + static_cast<size_t>(token) * tok_embd->row_bytes();
    if (tok_embd->type == Type::F32) {
      std::memcpy(x, row, sizeof(float) * cfg.n_embd);
    } else if (tok_embd->type == Type::Q8_0) {
      gm::dequantize_q8_0(reinterpret_cast<const gm::BlockQ8_0*>(row), x, static_cast<size_t>(cfg.n_embd));
    } else {
      const uint16_t* r = reinterpret_cast<const uint16_t*>(row);
      for (int e = 0; e < cfg.n_embd; ++e) x[e] = gm::bf16_to_f32(r[e]);
    }
  }

  // build_mqa + build_indexer_mask + build_attn (flash path) for one token at position pos
  void mqa(int il, MqaCache& c, int pos, const float* x, float* out, Taps* taps) {
    const Block& b = blk[il];
    const int H = cfg.n_head, D = cfg.head_dim, ID = cfg.idx_dim, IH = cfg.idx_heads;
    std::vector<float> q(static_cast<size_t>(H) * D), k(D), v(D);
    b.wq.mul(x, q.data());
    b.wk.mul(x, k.data());
    b.wv.mul(x, v.data());
    // indexer key: k = layer_norm(indexer_attn_k x) * k_norm + k_norm_b, written to the indexer cache (F16)
    std::vector<float> ik(ID);
    b.idx_k.mul(x, ik.data());
    layer_norm(ik.data(), ik.data(), ID, cfg.ln_eps, b.idx_k_norm, b.idx_k_norm_b);
    if (taps) taps->f32(lname(il, "idx_k"), ik.data(), {ID});
    const int n_kv = padded_n_kv(pos + 1, opts.n_ctx);
    if (pos >= opts.n_ctx) fail("nc_ref: position %d beyond the context of %d", pos, opts.n_ctx);
    if (c.k.size() < static_cast<size_t>(n_kv) * D) {
      c.k.resize(static_cast<size_t>(n_kv) * D, 0);
      c.v.resize(static_cast<size_t>(n_kv) * D, 0);
      c.idx.resize(static_cast<size_t>(n_kv) * ID, 0);
    }
    for (int i = 0; i < D; ++i) {
      c.k[static_cast<size_t>(pos) * D + i] = gm::f32_to_f16(k[i]);
      c.v[static_cast<size_t>(pos) * D + i] = gm::f32_to_f16(v[i]);
    }
    for (int i = 0; i < ID; ++i) c.idx[static_cast<size_t>(pos) * ID + i] = gm::f32_to_f16(ik[i]);
    // causal mask over the padded cells
    std::vector<float> mask(n_kv);
    for (int j = 0; j < n_kv; ++j) mask[j] = j <= pos ? 0.0f : -INFINITY;
    if (n_kv > cfg.idx_top_k) {   // build_indexer_mask: only once the cache holds more cells than top_k
      std::vector<float> qn(cfg.n_embd), iq(static_cast<size_t>(IH) * ID), w(IH), keys(static_cast<size_t>(n_kv) * ID), sc(n_kv);
      layer_norm(x, qn.data(), cfg.n_embd, cfg.ln_eps, b.idx_q_norm, b.idx_q_norm_b);
      b.idx_q_b.mul(qn.data(), iq.data());
      b.idx_proj.mul(x, w.data());
      const float ws = 1.0f / std::sqrt(static_cast<float>(ID * IH));
      for (auto& t : w) t = t * ws;
      for (size_t j = 0; j < keys.size(); ++j) keys[j] = gm::f16_to_f32(c.idx[j]);
      std::vector<float> mask16(n_kv);   // the mask goes to the indexer as F16 (values 0 / -inf are exact)
      for (int j = 0; j < n_kv; ++j) mask16[j] = gm::round_f16(mask[j]);
      indexer_scores(iq.data(), IH, ID, keys.data(), n_kv, w.data(), mask16.data(), sc.data());
      std::vector<int32_t> picks(cfg.idx_top_k);
      top_k(sc.data(), n_kv, cfg.idx_top_k, picks.data());
      std::vector<float> m2(n_kv);
      top_k_mask(mask.data(), n_kv, picks.data(), cfg.idx_top_k, m2.data());
      mask.swap(m2);
      if (taps) {
        taps->f32(lname(il, "indexer_score"), sc.data(), {n_kv});
        taps->i32(lname(il, "indexer_top_k"), picks.data(), {cfg.idx_top_k});
      }
    }
    const int chunks = (n_kv >= 512 && opts.attn_threads > 1) ? opts.attn_threads : 1;
    std::vector<float> kqv(static_cast<size_t>(H) * D);
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    pool->parallel_for(H, 1, [&](size_t hb, size_t he) {
      for (size_t h = hb; h < he; ++h)
        mqa_head(q.data() + h * D, c.k.data(), c.v.data(), D, D, mask.data(), n_kv, scale, kqv.data() + h * D, chunks);
    });
    if (taps) taps->f32(lname(il, "kqv_out"), kqv.data(), {static_cast<int64_t>(H) * D});
    b.wo.mul(kqv.data(), out);
  }

  // build_gdp for one token
  void gdp(int il, std::vector<float>& conv, std::vector<float>& S, const float* x, float* out, Taps* taps) {
    const Block& b = blk[il];
    const GdpDims& dm = cfg.gdp;
    const int C = dm.channels(), hd = dm.h * dm.d, v = dm.h * dm.v;
    std::vector<float> qkv(C), beta(dm.r * dm.h), alpha(dm.h), gate(v), o(v);
    b.wq.mul(x, qkv.data());
    b.wk.mul(x, qkv.data() + hd);
    b.wv.mul(x, qkv.data() + hd + static_cast<size_t>(dm.r) * hd);
    b.ssm_beta.mul(x, beta.data());
    b.ssm_alpha.mul(x, alpha.data());
    b.wg.mul(x, gate.data());
    GdpIn in;
    in.qkv = qkv.data();
    in.beta_in = beta.data();
    in.alpha_in = alpha.data();
    in.gate_in = gate.data();
    std::vector<float> core(v);
    GdpTrace tr;
    tr.core = core.data();
    gdp_step(dm, b.gdp, conv.data(), S.data(), in, o.data(), &tr);
    if (taps) {
      taps->f32(lname(il, "gdp_core"), core.data(), {v});
      taps->f32(lname(il, "gdp_out"), o.data(), {v});
    }
    b.wo.mul(o.data(), out);
  }

  // dense relu^2 FFN or latent MoE; x feeds the shared/dense FFN, routed the router and the latent
  void ffn(int il, const float* x, const float* routed, float* out, Taps* taps) {
    const Block& b = blk[il];
    if (!cfg.is_moe(il)) {
      relu2_ffn(b.ffn_up, b.ffn_down, x, out, cfg.relu_limit);
    } else {
      MoeTrace tr;
      latent_moe(b.moe, x, routed, out, &tr);
      if (taps) {
        if (taps->want(lname(il, "ffn_moe_logits"))) {
          std::vector<float> lg(cfg.n_expert);
          b.gate_inp.mul(routed, lg.data());
          taps->f32(lname(il, "ffn_moe_logits"), lg.data(), {cfg.n_expert});
        }
        taps->i32(lname(il, "ffn_moe_topk"), tr.ids.data(), {static_cast<int64_t>(tr.ids.size())});
        taps->f32(lname(il, "ffn_moe_weights_scaled"), tr.weights.data(), {static_cast<int64_t>(tr.weights.size())});
        taps->f32(lname(il, "ffn_moe_out"), tr.latent.data(), {static_cast<int64_t>(tr.latent.size())});
      }
    }
    if (taps) taps->f32(lname(il, "ffn_out"), out, {cfg.n_embd});
  }
};

Reference::Reference() : p_(new Impl) {}
Reference::~Reference() = default;
const Config& Reference::config() const { return p_->cfg; }
const Options& Reference::options() const { return p_->opts; }
void Reference::set_mode(Mode m) {
  if (m == Mode::Act32) fail("nc_ref: Mode::Act32 is not implemented for nemochonk yet");
  p_->opts.mode = m;
  p_->ctx.mode = m;
}

std::unique_ptr<Reference> Reference::load(const std::string& model, const Options& opts) {
  std::unique_ptr<Reference> r(new Reference());
  Impl& I = *r->p_;
  I.file = gguf::File::open(model);
  I.cfg = read_config(I.file);
  I.opts = opts;
  I.pool = std::make_unique<ThreadPool>(opts.threads);
  I.ctx.pool = I.pool.get();
  r->set_mode(opts.mode);
  I.bind();
  return r;
}

State Reference::new_state() const {
  const Config& c = p_->cfg;
  State s;
  s.conv.resize(c.n_layer);
  s.S.resize(c.n_layer);
  s.attn.resize(c.n_layer);
  for (int i = 0; i < c.n_layer; ++i) {
    if (c.is_gdp(i)) {
      s.conv[i].assign(static_cast<size_t>(c.gdp.channels()) * 3, 0.0f);
      s.S[i].assign(static_cast<size_t>(c.gdp.h) * c.gdp.d * c.gdp.d, 0.0f);
    }
  }
  return s;
}

MtpState Reference::new_mtp_state() const { return MtpState{}; }

void Reference::step(State& st, int token, float* logits, Taps* taps, float* h_nextn, Feed* feed) {
  Impl& I = *p_;
  const Config& c = I.cfg;
  const int E = c.n_embd, NS = c.n_stream;
  const int pos = st.n_pos;
  std::vector<float> x(E), cur(E), routed(E), upd(E), streams(static_cast<size_t>(E) * NS);
  I.embed(token, x.data());
  if (taps) taps->f32("embd", x.data(), {E});
  for (int e = 0; e < E; ++e)
    for (int s = 0; s < NS; ++s) streams[static_cast<size_t>(e) * NS + s] = x[e];

  for (int il = 0; il < c.n_layer; ++il) {
    const Block& b = I.blk[il];
    hc_read(streams.data(), E, b.hc_attn_read, b.attn_norm, c.rms_eps, cur.data());
    const bool moe = c.is_moe(il);
    if (moe) hc_read(streams.data(), E, b.hc_moe_read, b.ffn_pre_exp_norm, c.rms_eps, routed.data());
    if (taps) {
      taps->f32(lname(il, "attn_norm"), cur.data(), {E});
      if (moe) taps->f32(lname(il, "moe_routed"), routed.data(), {E});
    }
    if (c.is_gdp(il))
      I.gdp(il, st.conv[il], st.S[il], cur.data(), upd.data(), taps);
    else
      I.mqa(il, st.attn[il], pos, cur.data(), upd.data(), taps);
    if (taps) taps->f32(lname(il, "attn_out"), upd.data(), {E});
    hc_write(streams.data(), E, b.hc_attn_mix, b.hc_attn_write, upd.data());
    if (taps) taps->f32(lname(il, "attn_streams"), streams.data(), {NS, E});
    if (b.ffn_norm) {
      hc_read(streams.data(), E, b.hc_ffn_read, b.ffn_norm, c.rms_eps, cur.data());
      if (taps) taps->f32(lname(il, "ffn_norm"), cur.data(), {E});
      I.ffn(il, cur.data(), routed.data(), upd.data(), taps);
      hc_write(streams.data(), E, b.hc_ffn_mix, b.hc_ffn_write, upd.data());
    }
    const std::string lo = lname(il, "l_out");
    if (taps) taps->f32(lo, streams.data(), {NS, E});
    if (feed) feed->fill(lo, streams.data(), streams.size());
  }
  st.n_pos = pos + 1;
  st.tokens.push_back(token);
  const bool head = logits || h_nextn || (taps && (taps->want("result_norm") || taps->want("result_output")));
  if (!head) return;
  hc_read(streams.data(), E, I.hc_head_read, I.output_norm, c.rms_eps, x.data());
  if (taps) taps->f32("result_norm", x.data(), {E});
  if (h_nextn) std::memcpy(h_nextn, x.data(), sizeof(float) * E);
  if (logits || (taps && taps->want("result_output"))) {
    std::vector<float> tmp;
    float* lg = logits;
    if (!lg) {
      tmp.resize(c.n_vocab);
      lg = tmp.data();
    }
    I.output.mul(x.data(), lg);
    if (taps) taps->f32("result_output", lg, {c.n_vocab});
  }
}

void Reference::draft_step(MtpState& st, int token, const float* h_prev, float* logits, float* h_out, Taps* taps) {
  Impl& I = *p_;
  const Config& c = I.cfg;
  if (!c.has_mtp) fail("nc_ref: the file has no MTP block");
  const int il = c.n_layer, E = c.n_embd;
  const Block& b = I.blk[il];
  std::vector<float> e(E), eh(2 * static_cast<size_t>(E)), x(E), cur(E), attn(E), residual(E), routed(E), moe(E), out(E);
  I.embed(token, e.data());
  rms_norm(e.data(), eh.data(), E, c.rms_eps, b.enorm);              // build_mtp: e = norm(e) * enorm
  rms_norm(h_prev, eh.data() + E, E, c.rms_eps, b.hnorm);            //            h = norm(h) * hnorm
  b.eh_proj.mul(eh.data(), x.data());                                //            x = eh_proj(concat(e, h))
  if (taps) taps->f32(lname(il, "eh_proj"), x.data(), {E});
  rms_norm(x.data(), cur.data(), E, c.rms_eps, b.attn_norm);
  if (taps) taps->f32(lname(il, "attn_norm"), cur.data(), {E});
  I.mqa(il, st.cache, st.n_pos, cur.data(), attn.data(), taps);
  if (taps) taps->f32(lname(il, "attn_out"), attn.data(), {E});
  for (int i = 0; i < E; ++i) residual[i] = x[i] + attn[i];
  rms_norm(residual.data(), cur.data(), E, c.rms_eps, b.ffn_norm);
  if (b.ffn_pre_exp_norm)
    rms_norm(x.data(), routed.data(), E, c.rms_eps, b.ffn_pre_exp_norm);
  else
    routed = cur;
  if (taps) {
    taps->f32(lname(il, "ffn_norm"), cur.data(), {E});
    taps->f32(lname(il, "moe_routed"), routed.data(), {E});
  }
  I.ffn(il, cur.data(), routed.data(), moe.data(), taps);
  for (int i = 0; i < E; ++i) cur[i] = residual[i] + moe[i];
  rms_norm(cur.data(), out.data(), E, c.rms_eps, b.shared_head_norm);
  if (taps) taps->f32(lname(il, "h_out"), out.data(), {E});
  if (h_out) std::memcpy(h_out, out.data(), sizeof(float) * E);
  st.n_pos += 1;
  if (logits) I.output.mul(out.data(), logits);
}

}  // namespace rue::ref::nc
