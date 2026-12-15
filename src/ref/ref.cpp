// CPU reference forward pass. See ref.hpp. The structure follows docs/MODEL.md section 4 and llama.cpp's
// src/models/qwen4exp.cpp node by node; the names in comments (hc_mixed, ffn_moe_out, ...) are llama.cpp graph nodes.
#include "ref/ref.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "quant/quant.hpp"
#include "ref/a32.hpp"
#include "ref/ggml_math.hpp"
#include "ref/ops.hpp"
#include "ref/threads.hpp"

namespace rue::ref {

using gguf::Type;
namespace gm = rue::ref::gm;

const char* mode_name(Mode m) { return m == Mode::Float ? "float" : m == Mode::Act32 ? "act32" : "ggml"; }
Mode parse_mode(const std::string& s) {
  if (s == "float") return Mode::Float;
  if (s == "ggml") return Mode::Ggml;
  if (s == "act32") return Mode::Act32;
  fail("ref: unknown mode '%s' (float | ggml | act32)", s.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// Taps
// ---------------------------------------------------------------------------------------------------------------
Taps::Taps(const std::string& filter) {
  if (!filter.empty()) {
    has_filter_ = true;
    re_ = std::regex(filter, std::regex::ECMAScript | std::regex::optimize);
  }
}
bool Taps::want(const std::string& name) const {
  const bool heavy = name.find(".state_") != std::string::npos;
  if (!has_filter_) return !heavy;
  return std::regex_search(name, re_);
}
void Taps::f32(const std::string& name, const float* p, const std::vector<int64_t>& shape) {
  if (!want(name)) return;
  Entry e;
  e.name = name;
  e.shape = shape;
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  e.raw.resize(n * 4);
  std::memcpy(e.raw.data(), p, n * 4);
  entries.push_back(std::move(e));
}
void Taps::i32(const std::string& name, const int32_t* p, const std::vector<int64_t>& shape) {
  if (!want(name)) return;
  Entry e;
  e.name = name;
  e.is_int = true;
  e.shape = shape;
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  e.raw.resize(n * 4);
  std::memcpy(e.raw.data(), p, n * 4);
  entries.push_back(std::move(e));
}

std::vector<int32_t> read_token_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("ref: cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  size_t i = 0;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  if (i < s.size() && s[i] == '{') {   // oracle_tok JSON: take the array after "ids" (or "tokens")
    size_t k = s.find("\"ids\"");
    if (k == std::string::npos) k = s.find("\"tokens\"");
    if (k == std::string::npos) fail("ref: %s: JSON object without ids/tokens", path.c_str());
    k = s.find('[', k);
    size_t e = s.find(']', k);
    if (k == std::string::npos || e == std::string::npos) fail("ref: %s: malformed ids array", path.c_str());
    s = s.substr(k, e - k + 1);
  }
  std::vector<int32_t> ids;
  const char* p = s.c_str();
  while (*p) {
    while (*p && !(std::isdigit(static_cast<unsigned char>(*p)) || *p == '-')) ++p;
    if (!*p) break;
    char* end = nullptr;
    long v = std::strtol(p, &end, 10);
    if (end == p) fail("ref: %s: cannot parse an integer", path.c_str());
    ids.push_back(static_cast<int32_t>(v));
    p = end;
  }
  return ids;
}

// ---------------------------------------------------------------------------------------------------------------
// weights and activations
// ---------------------------------------------------------------------------------------------------------------
namespace {

struct W {   // one weight tensor (matrix, or a stack of experts)
  const gguf::Tensor* t = nullptr;
  Type type = Type::F32;
  size_t K = 0, rows = 0, nexp = 1, rb = 0;
  const uint8_t* data = nullptr;
  mutable std::vector<float> fl;        // Float / Act32 mode: decoded copy (dense matrices only)
  mutable std::once_flag once;
  bool valid() const { return t != nullptr; }
  void bind(const gguf::Tensor& tt) {
    t = &tt;
    type = tt.type;
    K = tt.dims.empty() ? 1 : tt.dims[0];
    rows = tt.dims.size() > 1 ? tt.dims[1] : 1;
    nexp = tt.dims.size() > 2 ? tt.dims[2] : 1;
    rb = tt.row_bytes();
    data = tt.data;
  }
  const uint8_t* row(size_t r) const { return data + r * rb; }   // r counts across experts
};

struct Act {   // an activation vector and its quantised forms (made on demand)
  const float* x = nullptr;
  size_t n = 0;
  std::vector<gm::BlockQ8_0> q0;
  std::vector<gm::BlockQ8_K> qk;
  std::vector<uint16_t> bf;
  std::vector<float> r32;               // Act32 mode: the vector after the act32 round trip (q * d)
  bool h0 = false, hk = false, hb = false, h32 = false;
  void set(const float* xx, size_t nn) {
    x = xx;
    n = nn;
    h0 = hk = hb = h32 = false;
  }
  const float* act32() {                // the input of every quantised-weight product of Mode::Act32
    if (!h32) { r32.resize(n); a32::round_trip(x, n, r32.data()); h32 = true; }
    return r32.data();
  }
  void need(gm::ActFmt f) {
    switch (f) {
      case gm::ActFmt::Q8_0:
        if (!h0) { q0.resize(n / 32); gm::quantize_q8_0(x, q0.data(), n); h0 = true; }
        break;
      case gm::ActFmt::Q8_K:
        if (!hk) { qk.resize(n / 256); gm::quantize_q8_K(x, qk.data(), n); hk = true; }
        break;
      case gm::ActFmt::BF16:
        if (!hb) { bf.resize(n); gm::quantize_bf16(x, bf.data(), n); hb = true; }
        break;
      case gm::ActFmt::F32: break;
    }
  }
  gm::ActBufs bufs() const {
    gm::ActBufs b;
    b.x = x;
    b.n = n;
    b.q8_0 = q0.data();
    b.q8_k = qk.data();
    b.bf16 = bf.data();
    return b;
  }
};

struct Job {
  const W* w;
  size_t row0, nrows;   // rows [row0, row0 + nrows) counted across experts
  Act* a;
  float* out;           // nrows floats
  const float* fbase;   // Float / Act32 mode: decoded floats of row row0 (nrows x K)
};

struct LayerW {
  bool gdn = false;
  // hyper-connections
  W hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
  const float *hc_attn_norm = nullptr, *hc_ffn_norm = nullptr;
  // MoE
  W gate_inp, gate_exps, up_exps, down_exps, sh_gate_inp, sh_gate, sh_up, sh_down;
  // GDN
  W qkvz, ba, ssm_out;
  const float *conv_w = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
  // attention + indexer
  W wq, wk, wv, wo, iq, ik;
  const float *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr;
  // PLE
  W ple_key, ple_value, ple_conv;
  const float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr;
  // MTP
  W eh_proj, mtp_down, mtp_up;
  const float *enorm = nullptr, *hnorm = nullptr, *mtp_norm = nullptr;
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------------------------------------------
struct Reference::Impl {
  Options opt;
  gguf::File mf, nf;
  std::unique_ptr<ThreadPool> pool;
  std::vector<LayerW> L;       // 41 blocks
  W tok_embd, output, head_down, head_up;
  const float* head_norm = nullptr;
  const gguf::Tensor* ngram = nullptr;
  ops::PleParams ple;
  int ple_layer = -1;
  float eps = 1e-6f;
  float theta_scale = 0;
  float rope_base = 1e7f;
  int rope_dims = 64;
  int n_attn_layers = 10;
  int gdn_index[41];           // layer -> index among GDN layers (or -1)
  int attn_index[41];          // layer -> index among attention layers (or -1)

  // Float / Act32 mode caches
  struct Slab { std::shared_ptr<std::vector<float>> data; std::list<std::pair<const W*, int>>::iterator it; };
  std::map<std::pair<const W*, int>, Slab> slabs;
  std::list<std::pair<const W*, int>> lru;
  size_t slab_bytes = 0;
  std::atomic<size_t> dense_bytes{0};

  // ---- tensors --------------------------------------------------------------------------------------------------
  const gguf::Tensor& T(const std::string& name) const { return mf.get(name); }
  const float* F(const std::string& name) const {
    const gguf::Tensor& t = mf.get(name);
    if (t.type != Type::F32) fail("ref: tensor %s is %s, expected F32", name.c_str(), gguf::type_name(t.type));
    return reinterpret_cast<const float*>(t.data);
  }
  bool has(const std::string& name) const { return mf.find(name) != nullptr; }

  void bind_all();

  // ---- matrix-vector products -------------------------------------------------------------------------------------
  bool decoded() const { return opt.mode != Mode::Ggml; }   // Float and Act32 multiply decoded float32 weights
  const float* dense_floats(const W& w) {
    if (w.type == Type::F32) return reinterpret_cast<const float*>(w.data);
    std::call_once(w.once, [&] {
      w.fl.resize(w.rows * w.K * w.nexp);
      const size_t total_rows = w.rows * w.nexp;
      pool->parallel_for(total_rows, 64, [&](size_t b, size_t e) { quant::dequantize_rows(*w.t, b, e - b, w.fl.data() + b * w.K); });
      dense_bytes += w.fl.size() * 4;
    });
    return w.fl.data();
  }
  // decoded floats of one expert matrix (all its rows); keeps the shared_ptr alive for the caller
  std::shared_ptr<std::vector<float>> expert_floats(const W& w, int e) {
    auto key = std::make_pair(&w, e);
    auto it = slabs.find(key);
    if (it != slabs.end()) {
      lru.erase(it->second.it);
      lru.push_front(key);
      it->second.it = lru.begin();
      return it->second.data;
    }
    auto d = std::make_shared<std::vector<float>>(w.rows * w.K);
    pool->parallel_for(w.rows, 16, [&](size_t b, size_t en) {
      quant::dequantize_rows(*w.t, static_cast<uint64_t>(e) * w.rows + b, en - b, d->data() + b * w.K);
    });
    lru.push_front(key);
    slabs[key] = Slab{d, lru.begin()};
    slab_bytes += d->size() * 4;
    const size_t cap = static_cast<size_t>(opt.expert_cache_gb * 1e9);
    while (slab_bytes > cap && lru.size() > 24) {
      auto last = lru.back();
      auto sit = slabs.find(last);
      slab_bytes -= sit->second.data->size() * 4;
      slabs.erase(sit);
      lru.pop_back();
    }
    return d;
  }

  // Mode::Act32: does a product with this weight type take the act32-rounded activation (quantised weights) or the float one?
  static bool quantised_weights(Type t) { return t != Type::F32 && t != Type::BF16 && t != Type::F16; }

  void run_jobs(std::vector<Job>& jobs) {
    std::vector<size_t> cum(jobs.size() + 1, 0);
    for (size_t i = 0; i < jobs.size(); ++i) cum[i + 1] = cum[i] + jobs[i].nrows;
    std::vector<const float*> xin(jobs.size(), nullptr);   // decoded-weight modes: the activation each job multiplies
    if (opt.mode == Mode::Ggml)
      for (auto& j : jobs) j.a->need(gm::act_format(j.w->type));
    else
      for (size_t i = 0; i < jobs.size(); ++i)
        xin[i] = (opt.mode == Mode::Act32 && quantised_weights(jobs[i].w->type)) ? jobs[i].a->act32() : jobs[i].a->x;
    pool->parallel_for(cum.back(), 16, [&](size_t b, size_t e) {
      size_t ji = static_cast<size_t>(std::upper_bound(cum.begin(), cum.end(), b) - cum.begin()) - 1;
      for (size_t i = b; i < e;) {
        while (i >= cum[ji + 1]) ++ji;
        const Job& j = jobs[ji];
        const size_t last = std::min(e, cum[ji + 1]);
        if (opt.mode == Mode::Ggml) {
          const gm::ActBufs ab = j.a->bufs();
          for (; i < last; ++i) {
            const size_t r = i - cum[ji];
            j.out[r] = gm::vec_dot(j.w->type, j.w->row(j.row0 + r), ab, j.w->K);
          }
        } else {
          for (; i < last; ++i) {
            const size_t r = i - cum[ji];
            j.out[r] = gm::dot_f32_clean(j.fbase + r * j.w->K, xin[ji], j.w->K);
          }
        }
      }
    });
  }
  // dense matrix times vector: out[w.rows]
  void mv(const W& w, Act& a, float* out) {
    std::vector<Job> jobs(1);
    jobs[0] = Job{&w, 0, w.rows, &a, out, decoded() ? dense_floats(w) : nullptr};
    run_jobs(jobs);
  }

  // ---- small helpers -----------------------------------------------------------------------------------------------
  static std::string nm(int il, const char* s) { return il >= 0 ? "L" + std::to_string(il) + "." + s : std::string(s); }
  // Mode::Act32: record the act32-rounded form (dequantised floats q*d) of a vector the GPU quantises, under `<tap>.a32`
  void tap_a32(Taps* T, const std::string& name, const float* x, size_t n, const std::vector<int64_t>& shape) const {
    if (opt.mode != Mode::Act32 || !T || !T->want(name)) return;
    std::vector<float> r(n);
    a32::round_trip(x, n, r.data());
    T->f32(name, r.data(), shape);
  }
  // Mode::Act32 with Options::a32_rndbf: the BF16 rounding of the activations of the kernels that have the `rndbf` axis
  void maybe_bf16(unsigned bit, const float* x, size_t n, std::vector<float>& tmp, const float*& out) const {
    out = x;
    if (opt.mode != Mode::Act32 || !(opt.a32_rndbf & bit)) return;
    tmp.resize(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = gm::bf16_to_f32(gm::f32_to_bf16(x[i]));
    out = tmp.data();
  }

  // ---- hyper-connection read: returns mixed input (2048), inject logits (4) and optionally taps ---------------------
  struct HcOut {
    std::vector<float> norm, xn, z, lo, gate, x;
    float inj[4] = {0, 0, 0, 0};
  };
  void hc_read(const float* R, const float* gamma, const W& down, const W& up, bool has_inject, HcOut& o, Taps* T,
               int il, const char* side);
  void hc_write(const float* R, const float* y, const float* inj, float* Rout, float* wout);

  // ---- layer parts ---------------------------------------------------------------------------------------------------
  void ple_inject(State& st, float* R, const float* ple_emb, Taps* T);
  void gdn_layer(State& st, int il, const float* m, float* y, Taps* T);
  void attn_layer(AttnCache& cache, int il, int pos, const float* m, float* y, Taps* T, bool mtp);
  void moe_layer(int il, const float* m, float* y, Taps* T);
  void head(const float* R, const float* gamma, const W& down, const W& up, float* x, Taps* T, const char* prefix);
  void output_logits(const float* x, float* logits);
};

void Reference::Impl::bind_all() {
  L = std::vector<LayerW>(41);
  tok_embd.bind(T("token_embd.weight"));
  output.bind(T("output.weight"));
  head_down.bind(T("output_hc_down.weight"));
  head_up.bind(T("output_hc_up.weight"));
  head_norm = F("output_hc_norm.weight");
  int gi = 0, ai = 0;
  for (int il = 0; il <= kLayers; ++il) {
    LayerW& l = L[il];
    const std::string b = "blk." + std::to_string(il) + ".";
    l.gdn = has(b + "attn_qkv_gate.weight");
    gdn_index[il] = l.gdn ? gi++ : -1;
    attn_index[il] = (!l.gdn && il < kLayers) ? ai++ : -1;
    l.hc_attn_norm = F(b + "hc_attn_norm.weight");
    l.hc_ffn_norm = F(b + "hc_ffn_norm.weight");
    l.hc_attn_down.bind(T(b + "hc_attn_down_inject.weight"));
    l.hc_attn_up.bind(T(b + "hc_attn_up.weight"));
    l.hc_ffn_down.bind(T(b + "hc_ffn_down_inject.weight"));
    l.hc_ffn_up.bind(T(b + "hc_ffn_up.weight"));
    l.gate_inp.bind(T(b + "ffn_gate_inp.weight"));
    l.gate_exps.bind(T(b + "ffn_gate_exps.weight"));
    l.up_exps.bind(T(b + "ffn_up_exps.weight"));
    l.down_exps.bind(T(b + "ffn_down_exps.weight"));
    l.sh_gate_inp.bind(T(b + "ffn_gate_inp_shexp.weight"));
    l.sh_gate.bind(T(b + "ffn_gate_shexp.weight"));
    l.sh_up.bind(T(b + "ffn_up_shexp.weight"));
    l.sh_down.bind(T(b + "ffn_down_shexp.weight"));
    if (l.gdn) {
      l.qkvz.bind(T(b + "attn_qkv_gate.weight"));
      l.ba.bind(T(b + "ssm_beta_alpha.weight"));
      l.ssm_out.bind(T(b + "ssm_out.weight"));
      l.conv_w = F(b + "ssm_conv1d.weight");
      l.dt_bias = F(b + "ssm_dt.bias");
      l.ssm_a = F(b + "ssm_a");
      l.ssm_norm = F(b + "ssm_norm.weight");
    } else {
      l.wq.bind(T(b + "attn_q.weight"));
      l.wk.bind(T(b + "attn_k.weight"));
      l.wv.bind(T(b + "attn_v.weight"));
      l.wo.bind(T(b + "attn_output.weight"));
      l.iq.bind(T(b + "indexer.q_proj.weight"));
      l.ik.bind(T(b + "indexer.k_proj.weight"));
      l.qn = F(b + "attn_q_norm.weight");
      l.kn = F(b + "attn_k_norm.weight");
      l.iqn = F(b + "indexer.q_norm.weight");
      l.ikn = F(b + "indexer.k_norm.weight");
    }
    if (has(b + "ple_key.weight")) {
      l.ple_key.bind(T(b + "ple_key.weight"));
      l.ple_value.bind(T(b + "ple_value.weight"));
      l.ple_conv.bind(T(b + "ple_conv1d.weight"));
      l.ple_nk = F(b + "ple_norm_key.weight");
      l.ple_nq = F(b + "ple_norm_query.weight");
      l.ple_nc = F(b + "ple_norm_conv.weight");
    }
    if (il == kLayers) {
      l.eh_proj.bind(T(b + "nextn.eh_proj.weight"));
      l.enorm = F(b + "nextn.enorm.weight");
      l.hnorm = F(b + "nextn.hnorm.weight");
      l.mtp_norm = F(b + "nextn.hc_head_norm.weight");
      l.mtp_down.bind(T(b + "nextn.hc_head_down.weight"));
      l.mtp_up.bind(T(b + "nextn.hc_head_up.weight"));
    }
  }
}

std::unique_ptr<Reference> Reference::load(const std::string& model, const std::string& ngram, const Options& opts) {
  std::unique_ptr<Reference> r(new Reference());
  r->p_ = std::make_unique<Impl>();
  Impl& I = *r->p_;
  I.opt = opts;
  I.mf = gguf::File::open(model);
  I.nf = gguf::File::open(ngram);
  I.pool = std::make_unique<ThreadPool>(opts.threads);
  const gguf::File& f = I.mf;
  if (f.get_string("general.architecture") != "qwen4exp") fail("ref: %s is not a qwen4exp model", model.c_str());
  I.eps = f.get_f32("qwen4exp.attention.layer_norm_rms_epsilon");
  I.rope_base = f.get_f32("qwen4exp.rope.freq_base");
  I.rope_dims = static_cast<int>(f.get_u32("qwen4exp.rope.dimension_count"));
  I.theta_scale = ops::rope_theta_scale(I.rope_base, I.rope_dims);
  const auto layers = f.array_ints("qwen4exp.ple.layers");
  I.ple_layer = layers.empty() ? -1 : static_cast<int>(layers[0]);
  I.ple.n_gram = static_cast<int>(f.get_u32("qwen4exp.ple.ngram_size"));
  I.ple.heads_per_ngram = static_cast<int>(f.get_u32("qwen4exp.ple.heads_per_ngram"));
  I.ple.n_heads = (I.ple.n_gram - 1) * I.ple.heads_per_ngram;
  I.ple.eos = f.get_u32("qwen4exp.ple.eos_token_id");
  const auto mult = f.array_uints("qwen4exp.ple.layer_multipliers");
  const auto offs = f.array_uints("qwen4exp.ple.head_offsets");
  const auto vocs = f.array_uints("qwen4exp.ple.head_vocab_sizes");
  for (size_t i = 0; i < mult.size() && i < 8; ++i) I.ple.mult[i] = mult[i];
  for (int h = 0; h < I.ple.n_heads; ++h) {
    I.ple.offset[h] = static_cast<uint32_t>(offs.at(h));
    I.ple.vocab[h] = static_cast<uint32_t>(vocs.at(h));
  }
  I.bind_all();
  I.ngram = &I.nf.get("per_layer_token_embd.weight");
  if (I.ngram->type != Type::Q8_0 || I.ngram->dims[0] != 128) fail("ref: unexpected n-gram table layout");
  I.nf.map().advise_random();
  return r;
}

Reference::Reference() = default;
Reference::~Reference() = default;
const Options& Reference::options() const { return p_->opt; }
void Reference::set_mode(Mode m) { p_->opt.mode = m; }
void Reference::set_a32_rndbf(unsigned mask) { p_->opt.a32_rndbf = mask; }
size_t Reference::resident_float_bytes() const { return p_->dense_bytes.load() + p_->slab_bytes; }

State Reference::new_state() const {
  State s;
  int n_gdn = 0, n_attn = 0;
  for (int il = 0; il < kLayers; ++il) (p_->L[il].gdn ? n_gdn : n_attn)++;
  s.conv.assign(n_gdn, std::vector<float>(8192 * 3, 0.0f));
  s.S.assign(n_gdn, std::vector<float>(static_cast<size_t>(32) * 128 * 128, 0.0f));
  s.ple_hist.assign(static_cast<size_t>(8192) * 9, 0.0f);
  s.attn.resize(n_attn);
  return s;
}
MtpState Reference::new_mtp_state() const { return MtpState{}; }

// ---------------------------------------------------------------------------------------------------------------
// hyper-connections (build_hc_mix / build_hc_combine)
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::hc_read(const float* R, const float* gamma, const W& down, const W& up, bool has_inject, HcOut& o,
                              Taps* T, int il, const char* side) {
  const std::string pre = std::string("hc_") + side + ".";
  o.norm.resize(kHcDim);
  o.xn.resize(kHcDim);
  for (int s = 0; s < kStreams; ++s) {
    gm::rms_norm(R + s * kEmbd, o.norm.data() + s * kEmbd, kEmbd, eps);
    for (int i = 0; i < kEmbd; ++i) o.xn[s * kEmbd + i] = o.norm[s * kEmbd + i] * gamma[s * kEmbd + i];
  }
  Act a;
  a.set(o.xn.data(), kHcDim);
  o.z.resize(down.rows);
  mv(down, a, o.z.data());
  for (auto& v : o.z) v = v * 0.25f;                       // ggml_scale(1/hc), both parts
  o.lo.resize(256);
  gm::silu_vec(o.z.data(), o.lo.data(), 256);
  Act b;
  b.set(o.lo.data(), 256);
  o.gate.resize(kHcDim);
  mv(up, b, o.gate.data());
  // DSV4_HC_PRE: sum_h x*sigmoid(g) (float, h ascending) times 1/hc
  o.x.resize(kEmbd);
  for (int i = 0; i < kEmbd; ++i) {
    float sum = 0.0f;
    for (int s = 0; s < kStreams; ++s) sum += o.xn[s * kEmbd + i] * (1.0f / (1.0f + std::exp(-o.gate[s * kEmbd + i])));
    o.x[i] = 0.25f * sum;
  }
  if (has_inject)
    for (int s = 0; s < kStreams; ++s) o.inj[s] = o.z[256 + s];
  if (T) {
    T->f32(nm(il, (pre + "norm").c_str()), o.norm.data(), {kEmbd, kStreams});
    T->f32(nm(il, (pre + "xn").c_str()), o.xn.data(), {kHcDim});
    T->f32(nm(il, (pre + "z").c_str()), o.z.data(), {static_cast<int64_t>(down.rows)});
    T->f32(nm(il, (pre + "lo").c_str()), o.lo.data(), {256});
    T->f32(nm(il, (pre + "gate").c_str()), o.gate.data(), {kEmbd, kStreams});
    T->f32(nm(il, (pre + "x").c_str()), o.x.data(), {kEmbd});
    if (has_inject) T->f32(nm(il, (pre + "inj").c_str()), o.inj, {4});
    // Mode::Act32: the vectors the GPU's hc_down (xn) and hc_up (lo) consume in act32 form, and the mixed x it produces in act32 form
    tap_a32(T, nm(il, (pre + "xn.a32").c_str()), o.xn.data(), kHcDim, {kHcDim});
    tap_a32(T, nm(il, (pre + "lo.a32").c_str()), o.lo.data(), 256, {256});
    tap_a32(T, nm(il, (pre + "x.a32").c_str()), o.x.data(), kEmbd, {kEmbd});
  }
}

// R' = R + y * (2 * sigmoid(inj)) per stream (DSV4_HC_POST with identity mixing)
void Reference::Impl::hc_write(const float* R, const float* y, const float* inj, float* Rout, float* wout) {
  float w[4];
  for (int s = 0; s < kStreams; ++s) {
    w[s] = 1.0f / (1.0f + std::exp(-inj[s]));
    w[s] = w[s] * 2.0f;
  }
  for (int s = 0; s < kStreams; ++s)
    for (int i = 0; i < kEmbd; ++i) Rout[s * kEmbd + i] = y[i] * w[s] + R[s * kEmbd + i];
  if (wout) std::memcpy(wout, w, sizeof(w));
}

// ---------------------------------------------------------------------------------------------------------------
// PLE (n-gram) injection, build_ple
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::ple_inject(State& st, float* R, const float* ple_emb, Taps* T) {
  const LayerW& l = L[ple_layer];
  Act ea;
  std::vector<float> ea_r;
  const float* ea_x = nullptr;
  maybe_bf16(1u, ple_emb, 2048, ea_r, ea_x);          // Act32 + a32_rndbf bit 0: ple_proj rounds the embedding to BF16
  ea.set(ea_x, 2048);
  std::vector<float> key(kHcDim), value(kEmbd);
  {
    std::vector<Job> jobs(2);
    jobs[0] = Job{&l.ple_key, 0, l.ple_key.rows, &ea, key.data(), decoded() ? dense_floats(l.ple_key) : nullptr};
    jobs[1] = Job{&l.ple_value, 0, l.ple_value.rows, &ea, value.data(), decoded() ? dense_floats(l.ple_value) : nullptr};
    run_jobs(jobs);
  }
  std::vector<float> keyn(kHcDim), query(kHcDim), a(kStreams), gate(kStreams);
  for (int s = 0; s < kStreams; ++s) {
    gm::rms_norm(key.data() + s * kEmbd, keyn.data() + s * kEmbd, kEmbd, eps, l.ple_nk + s * kEmbd);
    gm::rms_norm(R + s * kEmbd, query.data() + s * kEmbd, kEmbd, eps, l.ple_nq + s * kEmbd);
  }
  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(kEmbd));
  for (int s = 0; s < kStreams; ++s) {
    double sum = 0.0;                                        // ggml_sum_rows: double accumulation
    for (int i = 0; i < kEmbd; ++i) sum += static_cast<double>(keyn[s * kEmbd + i] * query[s * kEmbd + i]);
    const float dot = static_cast<float>(sum);
    a[s] = dot * inv_sqrt;
    const float mag = std::sqrt(std::max(std::fabs(a[s]), 1e-6f));
    const float sg = a[s] > 0.0f ? 1.0f : (a[s] < 0.0f ? -1.0f : 0.0f);
    gate[s] = gm::sigmoid_s(sg * mag);
  }
  std::vector<float> gv(kHcDim), cin(kHcDim), conv(kHcDim);
  for (int s = 0; s < kStreams; ++s)
    for (int i = 0; i < kEmbd; ++i) gv[s * kEmbd + i] = value[i] * gate[s];
  for (int s = 0; s < kStreams; ++s) gm::rms_norm(gv.data() + s * kEmbd, cin.data() + s * kEmbd, kEmbd, eps, l.ple_nc + s * kEmbd);
  // the conv weights are BF16 [4][8192]; the direct depthwise conv reads them as exact floats, the input unrounded
  static thread_local std::vector<float> w4;
  w4.resize(static_cast<size_t>(kHcDim) * 4);
  {
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(l.ple_conv.data);
    for (size_t i = 0; i < w4.size(); ++i) w4[i] = gm::bf16_to_f32(wb[i]);
  }
  if (T) T->f32("ple.hist", st.ple_hist.data(), {9, kHcDim});
  std::vector<float> conv_raw(kHcDim);
  ops::conv_ple_step(st.ple_hist.data(), cin.data(), w4.data(), conv_raw.data(), kHcDim);
  gm::silu_vec(conv_raw.data(), conv.data(), kHcDim);
  std::vector<float> sum2(kHcDim);
  for (int i = 0; i < kHcDim; ++i) sum2[i] = gv[i] + conv[i];
  std::vector<float> Rn(kHcDim);
  for (int i = 0; i < kHcDim; ++i) Rn[i] = R[i] + sum2[i];
  if (T) {
    T->f32("ple.key", keyn.data(), {kEmbd, kStreams});
    T->f32("ple.value", value.data(), {kEmbd});
    T->f32("ple.query", query.data(), {kEmbd, kStreams});
    T->f32("ple.a", a.data(), {kStreams});
    T->f32("ple.gate", gate.data(), {kStreams});
    T->f32("ple.gv", gv.data(), {kEmbd, kStreams});
    T->f32("ple.cin", cin.data(), {kHcDim});
    T->f32("ple.conv", conv.data(), {kEmbd, kStreams});
    T->f32(nm(ple_layer, "res.after_ple").c_str(), Rn.data(), {kEmbd, kStreams});
  }
  std::memcpy(R, Rn.data(), kHcDim * 4);
}

// ---------------------------------------------------------------------------------------------------------------
// Gated DeltaNet layer (build_layer_attn_linear)
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::gdn_layer(State& st, int il, const float* m, float* y, Taps* T) {
  const LayerW& l = L[il];
  const int gi = gdn_index[il];
  Act a;
  a.set(m, kEmbd);
  std::vector<float> qkvz(12288), ba(64);
  {
    std::vector<Job> jobs(2);
    jobs[0] = Job{&l.qkvz, 0, l.qkvz.rows, &a, qkvz.data(), decoded() ? dense_floats(l.qkvz) : nullptr};
    jobs[1] = Job{&l.ba, 0, l.ba.rows, &a, ba.data(), decoded() ? dense_floats(l.ba) : nullptr};
    run_jobs(jobs);
  }
  const float* qkv = qkvz.data();           // 8192 channels: q 2048 | k 2048 | v 4096 (tiled head order)
  const float* z = qkvz.data() + 8192;      // 4096
  if (T) {
    T->f32(nm(il, "gdn.qkvz").c_str(), qkvz.data(), {12288});
    T->f32(nm(il, "gdn.ba").c_str(), ba.data(), {64});
    T->f32(nm(il, "gdn.conv_in").c_str(), st.conv[gi].data(), {3, 8192});
  }
  std::vector<float> raw(8192), cs(8192);
  ops::conv4_step(st.conv[gi].data(), qkv, l.conv_w, raw.data(), 8192);
  gm::silu_vec(raw.data(), cs.data(), 8192);
  // L2 norm of q and k per K head: rms_norm(x, eps/128) * (1/sqrt(128))
  std::vector<float> qn(2048), kn(2048);
  const float c128 = 1.0f / std::sqrt(128.0f);
  for (int h = 0; h < 16; ++h) {
    gm::rms_norm(cs.data() + h * 128, qn.data() + h * 128, 128, eps / 128.0f);
    gm::rms_norm(cs.data() + 2048 + h * 128, kn.data() + h * 128, 128, eps / 128.0f);
    for (int i = 0; i < 128; ++i) {
      qn[h * 128 + i] *= c128;
      kn[h * 128 + i] *= c128;
    }
  }
  const float* v = cs.data() + 4096;
  float beta[32], alpha_sp[32], g[32];
  for (int h = 0; h < 32; ++h) {
    beta[h] = gm::sigmoid_s(ba[h]);
    const float ab = ba[32 + h] + l.dt_bias[h];
    alpha_sp[h] = gm::softplus_s(ab);
    g[h] = alpha_sp[h] * l.ssm_a[h];
  }
  std::vector<float> core(4096);
  if (T) T->f32(nm(il, "gdn.state_in").c_str(), st.S[gi].data(), {128, 128, 32});
  pool->parallel_for(32, 1, [&](size_t b, size_t e) {
    for (size_t h = b; h < e; ++h) {
      const size_t kh = h % 16;
      ops::delta_rule_step(st.S[gi].data() + h * 128 * 128, qn.data() + kh * 128, kn.data() + kh * 128, v + h * 128, g[h],
                           beta[h], core.data() + h * 128, 128);
    }
  });
  // gated norm: rms(core_h) * ssm_norm * sigmoid(z_h)
  std::vector<float> normed(4096), fin(4096);
  for (int h = 0; h < 32; ++h) {
    gm::rms_norm(core.data() + h * 128, normed.data() + h * 128, 128, eps, l.ssm_norm);
    for (int i = 0; i < 128; ++i) fin[h * 128 + i] = normed[h * 128 + i] * gm::sigmoid_s(z[h * 128 + i]);
  }
  Act fa;
  fa.set(fin.data(), 4096);
  mv(l.ssm_out, fa, y);
  if (T) {
    T->f32(nm(il, "gdn.conv_raw").c_str(), raw.data(), {8192});
    T->f32(nm(il, "gdn.conv").c_str(), cs.data(), {8192});
    T->f32(nm(il, "gdn.q").c_str(), qn.data(), {128, 16});
    T->f32(nm(il, "gdn.k").c_str(), kn.data(), {128, 16});
    T->f32(nm(il, "gdn.v").c_str(), v, {128, 32});
    T->f32(nm(il, "gdn.beta").c_str(), beta, {32});
    T->f32(nm(il, "gdn.alpha_sp").c_str(), alpha_sp, {32});
    T->f32(nm(il, "gdn.g").c_str(), g, {32});
    T->f32(nm(il, "gdn.state_out").c_str(), st.S[gi].data(), {128, 128, 32});
    T->f32(nm(il, "gdn.core").c_str(), core.data(), {128, 32});
    T->f32(nm(il, "gdn.normed").c_str(), normed.data(), {128, 32});
    T->f32(nm(il, "gdn.final").c_str(), fin.data(), {4096});
    tap_a32(T, nm(il, "gdn.final.a32"), fin.data(), 4096, {4096});
    T->f32(nm(il, "gdn.out").c_str(), y, {kEmbd});
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Sparse (QSA) attention layer with its block-pooled indexer (build_layer_attn / build_qsa_sel)
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::attn_layer(AttnCache& c, int il, int pos, const float* m, float* y, Taps* T, bool mtp) {
  (void)mtp;
  const LayerW& l = L[il];
  const int r = pos;                       // rank in the cache = position (a sequence starts at 0)
  if (T) {                                 // heavy taps: the cache BEFORE this step (positions 0..r-1), F16 values widened to float32
    auto widen = [&](const char* tap, const std::vector<uint16_t>& v, int64_t d0, int64_t d1, int64_t d2) {
      const std::string name = nm(il, tap);
      if (v.empty() || !T->want(name)) return;
      std::vector<float> f(v.size());
      for (size_t i = 0; i < v.size(); ++i) f[i] = gm::f16_to_f32(v[i]);
      T->f32(name, f.data(), d2 > 0 ? std::vector<int64_t>{d0, d1, d2} : std::vector<int64_t>{d0, d1});
    };
    widen("attn.state_k", c.k, 256, 2, r);
    widen("attn.state_v", c.v, 256, 2, r);
    widen("attn.state_raw", c.raw, 128, r, 0);
    widen("attn.state_pool", c.pool, 128, r / 4, 0);
  }
  Act a;
  a.set(m, kEmbd);
  // ---- projections: attention q (16 x [q256|gate256]), k, v (2 x 256), indexer k (128) and q (4 x 128)
  std::vector<float> qfull(8192), k0(512), v0(512), ikraw(128), iq(512);
  {
    std::vector<Job> jobs(5);
    auto fb = [&](const W& w) { return decoded() ? dense_floats(w) : nullptr; };
    jobs[0] = Job{&l.wq, 0, l.wq.rows, &a, qfull.data(), fb(l.wq)};
    jobs[1] = Job{&l.wk, 0, l.wk.rows, &a, k0.data(), fb(l.wk)};
    jobs[2] = Job{&l.wv, 0, l.wv.rows, &a, v0.data(), fb(l.wv)};
    jobs[3] = Job{&l.ik, 0, l.ik.rows, &a, ikraw.data(), fb(l.ik)};
    jobs[4] = Job{&l.iq, 0, l.iq.rows, &a, iq.data(), fb(l.iq)};
    run_jobs(jobs);
  }
  // ---- indexer cache: raw key of this token (F16), pooled key of a block when its last member arrives
  const size_t base_raw = c.raw.size();
  c.raw.resize(base_raw + 128);
  for (int i = 0; i < 128; ++i) c.raw[base_raw + i] = gm::f32_to_f16(ikraw[i]);
  std::vector<float> pooled_new;
  if ((r + 1) % 4 == 0) {
    const size_t b0 = static_cast<size_t>(r - 3) * 128;
    std::vector<float> acc(128), nrm(128);
    for (int i = 0; i < 128; ++i) acc[i] = gm::f16_to_f32(c.raw[b0 + i]);
    for (int mm = 1; mm < 4; ++mm)
      for (int i = 0; i < 128; ++i) acc[i] = acc[i] + gm::f16_to_f32(c.raw[b0 + mm * 128 + i]);
    for (int i = 0; i < 128; ++i) acc[i] = acc[i] * 0.25f;
    gm::rms_norm(acc.data(), nrm.data(), 128, eps, l.ikn);
    float cache[64];
    ops::rope_cache(r - 3, rope_dims, theta_scale, cache);
    ops::rope_apply(nrm.data(), rope_dims, cache);
    pooled_new = nrm;
    const size_t base = c.pool.size();
    c.pool.resize(base + 128);
    for (int i = 0; i < 128; ++i) c.pool[base + i] = gm::f32_to_f16(nrm[i]);
  }
  // ---- indexer scores of the nv complete blocks visible to this token, then the selection
  const int nv = (r + 1) / 4;
  float rcache[64];
  ops::rope_cache(r, rope_dims, theta_scale, rcache);
  std::vector<float> iqn(512);
  for (int h = 0; h < 4; ++h) {
    gm::rms_norm(iq.data() + h * 128, iqn.data() + h * 128, 128, eps, l.iqn);
    ops::rope_apply(iqn.data() + h * 128, rope_dims, rcache);
  }
  std::vector<float> score(nv), pool_f(static_cast<size_t>(nv) * 128);
  for (size_t i = 0; i < pool_f.size(); ++i) pool_f[i] = gm::f16_to_f32(c.pool[i]);
  ops::index_scores(iqn.data(), pool_f.data(), nv, score.data());
  const int budget = 512;                  // indexer.top_k 2048 / block size 4
  const std::vector<int32_t> picks = ops::select_blocks(score.data(), nv, budget);
  const std::vector<int32_t> cells = ops::attended_cells(picks, nv, r);   // blocks ascending, then the tail (r first)

  // ---- q / k normalisation and RoPE
  float cache[64];
  ops::rope_cache(r, rope_dims, theta_scale, cache);
  std::vector<float> qnorm(4096), qrot(4096), knorm(512), krot(512);
  for (int h = 0; h < 16; ++h) gm::rms_norm(qfull.data() + h * 512, qnorm.data() + h * 256, 256, eps, l.qn);
  for (int g = 0; g < 2; ++g) gm::rms_norm(k0.data() + g * 256, knorm.data() + g * 256, 256, eps, l.kn);
  qrot = qnorm;
  krot = knorm;
  for (int h = 0; h < 16; ++h) ops::rope_apply(qrot.data() + h * 256, rope_dims, cache);
  for (int g = 0; g < 2; ++g) ops::rope_apply(krot.data() + g * 256, rope_dims, cache);
  // ---- KV cache (F16)
  const size_t kb = c.k.size();
  c.k.resize(kb + 512);
  c.v.resize(kb + 512);
  for (int i = 0; i < 512; ++i) {
    c.k[kb + i] = gm::f32_to_f16(krot[i]);
    c.v[kb + i] = gm::f32_to_f16(v0[i]);
  }
  // ---- attention over the selected cells (flash attention, F16 q/K/V, online softmax in cell order)
  std::vector<float> o(4096);
  const float kq_scale = 1.0f / std::sqrt(256.0f);
  // Mode::Act32: the GPU (attn_part) rounds the query to F16 before the scores (llama.cpp's build keeps it float32)
  std::vector<float> qatt;
  if (opt.mode == Mode::Act32) {
    qatt.resize(4096);
    for (int i = 0; i < 4096; ++i) qatt[i] = gm::f16_to_f32(gm::f32_to_f16(qrot[i]));
  }
  const float* qa = opt.mode == Mode::Act32 ? qatt.data() : qrot.data();
  pool->parallel_for(16, 1, [&](size_t hb, size_t he) {
    for (size_t h = hb; h < he; ++h)
      ops::flash_head(qa + h * 256, c.k.data(), c.v.data(), static_cast<int>(h / 8), cells.data(), static_cast<int>(cells.size()),
                      kq_scale, o.data() + h * 256);
  });
  // ---- output gate and projection
  std::vector<float> gate(4096), gsig(4096), gated(4096);
  for (int h = 0; h < 16; ++h)
    for (int i = 0; i < 256; ++i) gate[h * 256 + i] = qfull[h * 512 + 256 + i];
  for (int i = 0; i < 4096; ++i) {
    gsig[i] = gm::sigmoid_s(gate[i]);
    gated[i] = o[i] * gsig[i];
  }
  Act ga;
  ga.set(gated.data(), 4096);
  mv(l.wo, ga, y);
  if (T) {
    T->f32(nm(il, "attn.qfull").c_str(), qfull.data(), {8192});
    T->f32(nm(il, "attn.k_proj").c_str(), k0.data(), {512});
    T->f32(nm(il, "attn.v").c_str(), v0.data(), {256, 2});
    T->f32(nm(il, "attn.q_normed").c_str(), qnorm.data(), {256, 16});
    T->f32(nm(il, "attn.k_normed").c_str(), knorm.data(), {256, 2});
    T->f32(nm(il, "attn.q").c_str(), qrot.data(), {256, 16});
    T->f32(nm(il, "attn.k").c_str(), krot.data(), {256, 2});
    T->f32(nm(il, "attn.idx.k_raw").c_str(), ikraw.data(), {128});
    if (!pooled_new.empty()) T->f32(nm(il, "attn.idx.pool_new").c_str(), pooled_new.data(), {128});
    T->f32(nm(il, "attn.idx.q").c_str(), iqn.data(), {128, 4});
    if (nv > 0) {
      T->f32(nm(il, "attn.idx.pool").c_str(), pool_f.data(), {128, nv});
      T->f32(nm(il, "attn.idx.score").c_str(), score.data(), {nv});
    }
    T->i32(nm(il, "attn.idx.top").c_str(), picks.data(), {static_cast<int64_t>(picks.size())});
    T->i32(nm(il, "attn.cells").c_str(), cells.data(), {static_cast<int64_t>(cells.size())});
    T->f32(nm(il, "attn.pregate").c_str(), o.data(), {4096});
    T->f32(nm(il, "attn.gate").c_str(), gate.data(), {4096});
    T->f32(nm(il, "attn.gated").c_str(), gated.data(), {4096});
    tap_a32(T, nm(il, "attn.gated.a32"), gated.data(), 4096, {4096});
    if (opt.mode == Mode::Act32) T->f32(nm(il, "attn.q.f16"), qatt.data(), {256, 16});
    T->f32(nm(il, "attn.out").c_str(), y, {kEmbd});
  }
}

// ---------------------------------------------------------------------------------------------------------------
// MoE feed-forward (build_layer_ffn / build_moe_ffn)
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::moe_layer(int il, const float* m, float* y, Taps* T) {
  const LayerW& l = L[il];
  Act a;
  a.set(m, kEmbd);
  std::vector<float> logits(256), probs(256);
  // router logits and the three dense products that share the input (shared-expert gate/up, shared-expert scalar gate)
  std::vector<float> sh_g(512), sh_u(512), sh_gl(1);
  {
    std::vector<Job> jobs(4);
    auto fb = [&](const W& w) { return decoded() ? dense_floats(w) : nullptr; };
    jobs[0] = Job{&l.gate_inp, 0, l.gate_inp.rows, &a, logits.data(), fb(l.gate_inp)};
    jobs[1] = Job{&l.sh_gate, 0, l.sh_gate.rows, &a, sh_g.data(), fb(l.sh_gate)};
    jobs[2] = Job{&l.sh_up, 0, l.sh_up.rows, &a, sh_u.data(), fb(l.sh_up)};
    jobs[3] = Job{&l.sh_gate_inp, 0, 1, &a, sh_gl.data(), fb(l.sh_gate_inp)};
    run_jobs(jobs);
  }
  gm::softmax_row(logits.data(), probs.data(), 256);
  int32_t top[8];
  ops::topk_desc(probs.data(), 256, 8, top);
  float wsel[8];
  double wsum = 0.0;
  for (int k = 0; k < 8; ++k) {
    wsel[k] = probs[top[k]];
    wsum += static_cast<double>(wsel[k]);
  }
  float wsum_f = static_cast<float>(wsum);
  wsum_f = std::max(wsum_f, 6.103515625e-5f);
  float wts[8];
  for (int k = 0; k < 8; ++k) wts[k] = wsel[k] / wsum_f;

  // routed experts: gate and up of 8 experts, SwiGLU, down
  std::vector<float> eg(8 * 512), eu(8 * 512), sw(8 * 512), ed(8 * 2048);
  std::vector<std::shared_ptr<std::vector<float>>> held;
  {
    std::vector<Job> jobs;
    jobs.reserve(16);
    for (int k = 0; k < 8; ++k) {
      const float* fg = nullptr;
      const float* fu = nullptr;
      if (decoded()) {
        held.push_back(expert_floats(l.gate_exps, top[k]));
        fg = held.back()->data();
        held.push_back(expert_floats(l.up_exps, top[k]));
        fu = held.back()->data();
      }
      jobs.push_back(Job{&l.gate_exps, static_cast<size_t>(top[k]) * 512, 512, &a, eg.data() + k * 512, fg});
      jobs.push_back(Job{&l.up_exps, static_cast<size_t>(top[k]) * 512, 512, &a, eu.data() + k * 512, fu});
    }
    run_jobs(jobs);
  }
  for (int k = 0; k < 8; ++k) gm::swiglu_vec(eg.data() + k * 512, eu.data() + k * 512, sw.data() + k * 512, 512);
  {
    std::vector<Act> acts(8);
    std::vector<Job> jobs;
    jobs.reserve(8);
    held.clear();
    for (int k = 0; k < 8; ++k) {
      acts[k].set(sw.data() + k * 512, 512);
      const float* fd = nullptr;
      if (decoded()) {
        held.push_back(expert_floats(l.down_exps, top[k]));
        fd = held.back()->data();
      }
      jobs.push_back(Job{&l.down_exps, static_cast<size_t>(top[k]) * 2048, 2048, &acts[k], ed.data() + k * 2048, fd});
    }
    run_jobs(jobs);
  }
  std::vector<float> weighted(8 * 2048), moe(2048);
  for (int k = 0; k < 8; ++k)
    for (int i = 0; i < 2048; ++i) weighted[k * 2048 + i] = ed[k * 2048 + i] * wts[k];
  for (int i = 0; i < 2048; ++i) {
    float s = weighted[i] + weighted[2048 + i];
    for (int k = 2; k < 8; ++k) s = s + weighted[k * 2048 + i];
    moe[i] = s;
  }
  // shared expert
  std::vector<float> sh_sw(512), sh_d(2048), shg(2048);
  gm::swiglu_vec(sh_g.data(), sh_u.data(), sh_sw.data(), 512);
  Act sa;
  sa.set(sh_sw.data(), 512);
  mv(l.sh_down, sa, sh_d.data());
  const float gsig = gm::sigmoid_s(sh_gl[0]);
  for (int i = 0; i < 2048; ++i) shg[i] = sh_d[i] * gsig;
  for (int i = 0; i < 2048; ++i) y[i] = moe[i] + shg[i];
  if (T) {
    T->f32(nm(il, "ffn.router_logits").c_str(), logits.data(), {256});
    T->f32(nm(il, "ffn.probs").c_str(), probs.data(), {256});
    T->i32(nm(il, "ffn.top8").c_str(), top, {8});
    T->f32(nm(il, "ffn.wts").c_str(), wts, {8});
    T->f32(nm(il, "ffn.gate").c_str(), eg.data(), {512, 8});
    T->f32(nm(il, "ffn.up").c_str(), eu.data(), {512, 8});
    T->f32(nm(il, "ffn.swiglu").c_str(), sw.data(), {512, 8});
    tap_a32(T, nm(il, "ffn.swiglu.a32"), sw.data(), 8 * 512, {512, 8});
    T->f32(nm(il, "ffn.down").c_str(), ed.data(), {2048, 8});
    T->f32(nm(il, "ffn.weighted").c_str(), weighted.data(), {2048, 8});
    T->f32(nm(il, "ffn.moe").c_str(), moe.data(), {2048});
    T->f32(nm(il, "ffn.sh_gate").c_str(), sh_g.data(), {512});
    T->f32(nm(il, "ffn.sh_up").c_str(), sh_u.data(), {512});
    T->f32(nm(il, "ffn.sh_swiglu").c_str(), sh_sw.data(), {512});
    tap_a32(T, nm(il, "ffn.sh_swiglu.a32"), sh_sw.data(), 512, {512});
    T->f32(nm(il, "ffn.sh_down").c_str(), sh_d.data(), {2048});
    T->f32(nm(il, "ffn.sh_glogit").c_str(), sh_gl.data(), {1});
    T->f32(nm(il, "ffn.sh_gsig").c_str(), &gsig, {1});
    T->f32(nm(il, "ffn.sh_out").c_str(), shg.data(), {2048});
    T->f32(nm(il, "ffn.out").c_str(), y, {2048});
  }
}

// ---------------------------------------------------------------------------------------------------------------
// output head: the final hyper-connection mixer is the output norm (no inject rows, no RMS afterwards)
// ---------------------------------------------------------------------------------------------------------------
void Reference::Impl::head(const float* R, const float* gamma, const W& down, const W& up, float* x, Taps* T, const char* prefix) {
  std::vector<float> norm(kHcDim), xn(kHcDim), z(256), lo(256), gate(kHcDim);
  for (int s = 0; s < kStreams; ++s) {
    gm::rms_norm(R + s * kEmbd, norm.data() + s * kEmbd, kEmbd, eps);
    for (int i = 0; i < kEmbd; ++i) xn[s * kEmbd + i] = norm[s * kEmbd + i] * gamma[s * kEmbd + i];
  }
  Act a;
  std::vector<float> xn_r, lo_r;
  const float *xn_x = nullptr, *lo_x = nullptr;
  maybe_bf16(2u, xn.data(), kHcDim, xn_r, xn_x);       // Act32 + a32_rndbf bit 1: hc_head_down rounds xn to BF16
  a.set(xn_x, kHcDim);
  mv(down, a, z.data());
  for (auto& v : z) v = v * 0.25f;
  gm::silu_vec(z.data(), lo.data(), 256);
  Act b;
  maybe_bf16(4u, lo.data(), 256, lo_r, lo_x);          // bit 2: hc_head_up rounds lo to BF16
  b.set(lo_x, 256);
  mv(up, b, gate.data());
  // unfused path (il = -1): gated = xn * sigmoid(gate), mean over the streams (adds in stream order, then * 1/hc)
  for (int i = 0; i < kEmbd; ++i) {
    float sum = xn[i] * (1.0f / (1.0f + std::exp(-gate[i])));
    for (int s = 1; s < kStreams; ++s) sum = sum + xn[s * kEmbd + i] * (1.0f / (1.0f + std::exp(-gate[s * kEmbd + i])));
    x[i] = sum * 0.25f;
  }
  if (T) {
    const std::string p = prefix;
    T->f32(p + "norm", norm.data(), {kEmbd, kStreams});
    T->f32(p + "xn", xn.data(), {kHcDim});
    T->f32(p + "z", z.data(), {256});
    T->f32(p + "lo", lo.data(), {256});
    T->f32(p + "gate", gate.data(), {kEmbd, kStreams});
    T->f32(p + "x", x, {kEmbd});
    tap_a32(T, p + "x.a32", x, kEmbd, {kEmbd});   // the input of output.weight (Q6_K): what the GPU's head multiplies
  }
}

void Reference::Impl::output_logits(const float* x, float* logits) {
  Act a;
  a.set(x, kEmbd);
  std::vector<Job> jobs(1);
  jobs[0] = Job{&output, 0, output.rows, &a, logits, decoded() ? dense_floats(output) : nullptr};
  run_jobs(jobs);
}

// ---------------------------------------------------------------------------------------------------------------
// one token step
// ---------------------------------------------------------------------------------------------------------------
void Reference::step(State& st, int token, float* logits, Taps* T, float* h_nextn, Feed* feed) {
  Impl& I = *p_;
  if (token < 0 || token >= kVocab) fail("ref: token id %d outside the vocabulary", token);
  const int pos = st.n_pos;
  const int64_t prev1 = pos >= 1 ? st.tokens[pos - 1] : -1;
  const int64_t prev2 = pos >= 2 ? st.tokens[pos - 2] : -1;
  st.tokens.push_back(token);

  // n-gram rows -> ple_embd (16 rows x 128 of the Q8_0 table)
  int32_t rows[16];
  ops::ngram_rows(I.ple, token, prev1, prev2, rows);
  std::vector<float> ple_emb(2048);
  for (int h = 0; h < I.ple.n_heads; ++h)
    quant::dequantize(Type::Q8_0, I.ngram->data + static_cast<size_t>(rows[h]) * 136, ple_emb.data() + h * 128, 128);
  if (T) {
    const int32_t t = token;
    T->i32("tok", &t, {1});
    T->i32("ple.rows", rows, {16});
    const int32_t prev[2] = {static_cast<int32_t>(prev2), static_cast<int32_t>(prev1)};   // tokens at p-2, p-1 (-1: before the start)
    T->i32("ple.state_prev", prev, {2});
    T->f32("ple.emb", ple_emb.data(), {2048});
  }
  // embedding and the four identical streams
  std::vector<float> emb(kEmbd), R(kHcDim), Rn(kHcDim), tmp(kHcDim);
  {
    const uint16_t* row = reinterpret_cast<const uint16_t*>(I.tok_embd.data) + static_cast<size_t>(token) * kEmbd;
    for (int i = 0; i < kEmbd; ++i) emb[i] = gm::bf16_to_f32(row[i]);
  }
  for (int s = 0; s < kStreams; ++s) std::memcpy(R.data() + s * kEmbd, emb.data(), kEmbd * 4);
  if (T) {
    T->f32("embed", emb.data(), {kEmbd});
    T->f32("hc_init", R.data(), {kEmbd, kStreams});
  }

  if (feed) feed->fill("hc_init", R.data(), kHcDim);
  Impl::HcOut hc;
  std::vector<float> y(kEmbd);
  for (int il = 0; il < kLayers; ++il) {
    const LayerW& l = I.L[il];
    if (il == I.ple_layer) {
      I.ple_inject(st, R.data(), ple_emb.data(), T);
      if (feed) feed->fill(Impl::nm(il, "res.after_ple"), R.data(), kHcDim);
    }
    I.hc_read(R.data(), l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, true, hc, T, il, "attn");
    if (l.gdn)
      I.gdn_layer(st, il, hc.x.data(), y.data(), T);
    else
      I.attn_layer(st.attn[I.attn_index[il]], il, pos, hc.x.data(), y.data(), T, false);
    float w4[4];
    I.hc_write(R.data(), y.data(), hc.inj, Rn.data(), w4);
    if (T) {
      T->f32(Impl::nm(il, "hc_attn.w").c_str(), w4, {4});
      T->f32(Impl::nm(il, "res.after_attn").c_str(), Rn.data(), {kEmbd, kStreams});
    }
    if (feed) feed->fill(Impl::nm(il, "res.after_attn"), Rn.data(), kHcDim);
    R.swap(Rn);
    I.hc_read(R.data(), l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, true, hc, T, il, "ffn");
    I.moe_layer(il, hc.x.data(), y.data(), T);
    I.hc_write(R.data(), y.data(), hc.inj, Rn.data(), w4);
    if (T) {
      T->f32(Impl::nm(il, "hc_ffn.w").c_str(), w4, {4});
      T->f32(Impl::nm(il, "res.after_ffn").c_str(), Rn.data(), {kEmbd, kStreams});
    }
    if (feed) feed->fill(Impl::nm(il, "res.after_ffn"), Rn.data(), kHcDim);
    R.swap(Rn);
  }
  if (h_nextn) std::memcpy(h_nextn, R.data(), kHcDim * 4);
  if (T) T->f32("h_nextn", R.data(), {kHcDim});
  std::vector<float> lbuf;
  if (!logits && T) {
    lbuf.resize(kVocab);
    logits = lbuf.data();
  }
  if (logits) {   // a prompt token whose logits nobody reads skips the head and the 508M-element output product
    std::vector<float> x(kEmbd);
    I.head(R.data(), I.head_norm, I.head_down, I.head_up, x.data(), T, "head.");
    I.output_logits(x.data(), logits);
    if (T) T->f32("logits", logits, {kVocab});
  }
  st.n_pos++;
}

// ---------------------------------------------------------------------------------------------------------------
// the MTP block as a draft head (graph_mtp)
// ---------------------------------------------------------------------------------------------------------------
void Reference::draft_step(MtpState& st, int token, const float* h_prev, float* logits, float* h_out, Taps* T) {
  Impl& I = *p_;
  const int il = kLayers;
  const LayerW& l = I.L[il];
  if (token < 0 || token >= kVocab) fail("ref: token id %d outside the vocabulary", token);
  const int pos = st.n_pos;
  // h_norm: ONE rms over the whole 8192 vector, then the 8192 gamma; e_norm: rms of the token embedding with enorm
  std::vector<float> emb(kEmbd), e_norm(kEmbd), h_norm(kHcDim);
  {
    const uint16_t* row = reinterpret_cast<const uint16_t*>(I.tok_embd.data) + static_cast<size_t>(token) * kEmbd;
    for (int i = 0; i < kEmbd; ++i) emb[i] = gm::bf16_to_f32(row[i]);
  }
  gm::rms_norm(h_prev, h_norm.data(), kHcDim, I.eps, l.hnorm);
  gm::rms_norm(emb.data(), e_norm.data(), kEmbd, I.eps, l.enorm);
  std::vector<float> R(kHcDim), Rn(kHcDim);
  {
    std::vector<float> in(static_cast<size_t>(kStreams) * 4096);
    std::vector<Act> acts(kStreams);
    std::vector<Job> jobs;
    for (int s = 0; s < kStreams; ++s) {
      std::memcpy(in.data() + s * 4096, e_norm.data(), kEmbd * 4);
      std::memcpy(in.data() + s * 4096 + kEmbd, h_norm.data() + s * kEmbd, kEmbd * 4);
      acts[s].set(in.data() + s * 4096, 4096);
      jobs.push_back(Job{&l.eh_proj, 0, l.eh_proj.rows, &acts[s], R.data() + s * kEmbd,
                         I.decoded() ? I.dense_floats(l.eh_proj) : nullptr});
    }
    I.run_jobs(jobs);
    if (T) {
      T->f32("mtp.e_norm", e_norm.data(), {kEmbd});
      T->f32("mtp.h_norm", h_norm.data(), {kEmbd, kStreams});
      T->f32("mtp.eh", R.data(), {kEmbd, kStreams});
      if (I.opt.mode == Mode::Act32 && T->want("mtp.in.a32")) {   // the four eh_proj inputs (e_norm ; h_norm[s]) in act32 form
        std::vector<float> r(in.size());
        for (int s = 0; s < kStreams; ++s) a32::round_trip(in.data() + s * 4096, 4096, r.data() + s * 4096);
        T->f32("mtp.in.a32", r.data(), {4096, kStreams});
      }
    }
  }
  Impl::HcOut hc;
  std::vector<float> y(kEmbd);
  float w4[4];
  I.hc_read(R.data(), l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, true, hc, T, il, "attn");
  I.attn_layer(st.cache, il, pos, hc.x.data(), y.data(), T, true);
  I.hc_write(R.data(), y.data(), hc.inj, Rn.data(), w4);
  if (T) T->f32(Impl::nm(il, "res.after_attn").c_str(), Rn.data(), {kEmbd, kStreams});
  R.swap(Rn);
  I.hc_read(R.data(), l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, true, hc, T, il, "ffn");
  I.moe_layer(il, hc.x.data(), y.data(), T);
  I.hc_write(R.data(), y.data(), hc.inj, Rn.data(), w4);
  if (T) T->f32(Impl::nm(il, "res.after_ffn").c_str(), Rn.data(), {kEmbd, kStreams});
  R.swap(Rn);
  if (h_out) std::memcpy(h_out, R.data(), kHcDim * 4);
  std::vector<float> x(kEmbd);
  I.head(R.data(), l.mtp_norm, l.mtp_down, l.mtp_up, x.data(), T, "mtp.head.");
  I.output_logits(x.data(), logits);
  if (T) T->f32("mtp.logits", logits, {kVocab});
  st.n_pos++;
}

}  // namespace rue::ref
