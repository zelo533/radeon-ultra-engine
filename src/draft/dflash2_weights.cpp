// Loading of the DFlash2 drafter GGUF and of the two target tensors it shares (token_embd, output.weight).
#include <cstring>

#include "common/common.hpp"
#include "draft/dflash2.hpp"

namespace rue::draft {

namespace {

Mat mat_of(const gguf::Tensor& t) {
  if (t.dims.size() != 2) fail("dflash2: tensor %s is not a matrix", t.name.c_str());
  Mat m;
  m.type = t.type;
  m.k = static_cast<int64_t>(t.dims[0]);
  m.n = static_cast<int64_t>(t.dims[1]);
  m.data = t.data;
  m.row_bytes = static_cast<size_t>(t.row_bytes());
  return m;
}

std::vector<float> f32_of(const gguf::File& f, const std::string& name, size_t expect) {
  const gguf::Tensor& t = f.get(name);
  if (t.type != gguf::Type::F32) fail("dflash2: %s is %s, expected F32", name.c_str(), gguf::type_name(t.type));
  if (t.n_elements() != expect) fail("dflash2: %s has %llu elements, expected %zu", name.c_str(), static_cast<unsigned long long>(t.n_elements()), expect);
  std::vector<float> v(expect);
  std::memcpy(v.data(), t.data, expect * 4);
  return v;
}

void expect_shape(const Mat& m, int64_t k, int64_t n, const char* what) {
  if (m.k != k || m.n != n) fail("dflash2: %s has shape %lld x %lld, expected %lld x %lld", what, static_cast<long long>(m.k), static_cast<long long>(m.n),
                                 static_cast<long long>(k), static_cast<long long>(n));
}

}  // namespace

std::unique_ptr<Dflash2Weights> Dflash2Weights::load(const std::string& drafter_path, const std::string& target_path) {
  auto w = std::make_unique<Dflash2Weights>();
  w->drafter_file = std::make_unique<gguf::File>(gguf::File::open(drafter_path));
  w->target_file = std::make_unique<gguf::File>(gguf::File::open(target_path));
  const gguf::File& f = *w->drafter_file;
  if (f.get_string("general.architecture") != "dflash") fail("dflash2: %s is not a dflash model", drafter_path.c_str());
  Dflash2Config& c = w->cfg;
  c.n_layer = static_cast<int>(f.get_int("dflash.block_count"));
  c.n_embd = static_cast<int>(f.get_int("dflash.embedding_length"));
  c.n_ff = static_cast<int>(f.get_int("dflash.feed_forward_length"));
  c.n_head = static_cast<int>(f.get_int("dflash.attention.head_count"));
  c.n_kv = static_cast<int>(f.get_int("dflash.attention.head_count_kv"));
  c.head_dim = static_cast<int>(f.get_int("dflash.attention.key_length"));
  c.block_size = static_cast<int>(f.get_int("dflash.block_size"));
  c.conv_kernel = static_cast<int>(f.get_int("dflash.conv_kernel_size"));
  c.conv_group = static_cast<int>(f.get_int("dflash.conv_group_size"));
  c.rank = static_cast<int>(f.get_int("dflash.selector_rank"));
  c.top_k = static_cast<int>(f.get_int("dflash.selector_top_k"));
  c.window = static_cast<int>(f.get_int("dflash.attention.sliding_window"));
  c.eps = static_cast<float>(f.get_float("dflash.attention.layer_norm_rms_epsilon"));
  c.rope_base = static_cast<float>(f.get_float("dflash.rope.freq_base"));
  if (f.get_int("dflash.rope.dimension_count") != c.head_dim) fail("dflash2: partial rotary embeddings are not implemented");
  c.causal = f.has("dflash.attention.causal") ? f.get_bool("dflash.attention.causal") : false;
  c.mask_token = static_cast<int>(f.get_int("tokenizer.ggml.mask_token_id"));
  for (int64_t v : f.array_ints("dflash.target_layers")) c.target_layers.push_back(static_cast<int>(v));
  c.n_tap = static_cast<int>(c.target_layers.size());
  if (c.block_size > kMaxBlock || c.top_k != kMaxTopK) fail("dflash2: block size %d / top-k %d beyond the reference's limits", c.block_size, c.top_k);
  if (c.n_head * c.head_dim != c.n_embd) fail("dflash2: attention width %d != hidden %d", c.n_head * c.head_dim, c.n_embd);

  const int D = c.n_embd;
  w->fc = mat_of(f.get("fc.weight"));
  expect_shape(w->fc, static_cast<int64_t>(c.n_tap) * D, D, "fc");
  w->enc_norm = f32_of(f, "enc.output_norm.weight", D);
  w->out_norm = f32_of(f, "output_norm.weight", D);
  w->sel_hidden = mat_of(f.get("selector_hidden.weight"));
  w->sel_pred = mat_of(f.get("selector_predecessor.weight"));
  w->sel_succ = mat_of(f.get("selector_successor.weight"));
  expect_shape(w->sel_hidden, D, c.rank, "selector_hidden");

  const gguf::File& t = *w->target_file;
  w->embd = mat_of(t.get("token_embd.weight"));
  w->head = mat_of(t.get("output.weight"));
  c.n_vocab = static_cast<int>(w->head.n);
  expect_shape(w->embd, D, c.n_vocab, "token_embd");
  expect_shape(w->head, D, c.n_vocab, "output.weight");
  expect_shape(w->sel_pred, c.rank, c.n_vocab, "selector_predecessor");
  expect_shape(w->sel_succ, c.rank, c.n_vocab, "selector_successor");

  const int hd = c.head_dim, kvw = c.n_kv * hd;
  const int proj = 2 * c.conv_kernel * (D / c.conv_group);
  w->layers.resize(c.n_layer);
  for (int i = 0; i < c.n_layer; ++i) {
    auto nm = [&](const char* s) { return strf("blk.%d.%s", i, s); };
    Dflash2Layer& L = w->layers[i];
    L.attn_norm = f32_of(f, nm("attn_norm.weight"), D);
    L.ffn_norm = f32_of(f, nm("ffn_norm.weight"), D);
    L.q_norm = f32_of(f, nm("attn_q_norm.weight"), hd);
    L.k_norm = f32_of(f, nm("attn_k_norm.weight"), hd);
    L.attn_conv_base = f32_of(f, nm("attn_conv_base"), static_cast<size_t>(D) * c.conv_kernel * 2);
    L.ffn_conv_base = f32_of(f, nm("ffn_conv_base"), static_cast<size_t>(D) * c.conv_kernel * 2);
    L.wq = mat_of(f.get(nm("attn_q.weight")));
    L.wk = mat_of(f.get(nm("attn_k.weight")));
    L.wv = mat_of(f.get(nm("attn_v.weight")));
    L.wo = mat_of(f.get(nm("attn_output.weight")));
    L.gate = mat_of(f.get(nm("ffn_gate.weight")));
    L.up = mat_of(f.get(nm("ffn_up.weight")));
    L.down = mat_of(f.get(nm("ffn_down.weight")));
    L.attn_conv_proj = mat_of(f.get(nm("attn_conv_proj.weight")));
    L.ffn_conv_proj = mat_of(f.get(nm("ffn_conv_proj.weight")));
    expect_shape(L.wq, D, c.n_head * hd, "attn_q");
    expect_shape(L.wk, D, kvw, "attn_k");
    expect_shape(L.wv, D, kvw, "attn_v");
    expect_shape(L.wo, c.n_head * hd, D, "attn_output");
    expect_shape(L.gate, D, c.n_ff, "ffn_gate");
    expect_shape(L.up, D, c.n_ff, "ffn_up");
    expect_shape(L.down, c.n_ff, D, "ffn_down");
    expect_shape(L.attn_conv_proj, D, proj, "attn_conv_proj");
    expect_shape(L.ffn_conv_proj, D, proj, "ffn_conv_proj");
  }
  return w;
}

std::vector<Dflash2Weights::Cost> Dflash2Weights::cost() const {
  std::vector<Cost> out;
  auto add = [&](const std::string& what, size_t inj, size_t fc) { out.push_back({what, inj, fc}); };
  size_t wq = 0, wk = 0, wv = 0, wo = 0, gt = 0, up = 0, dn = 0, cp = 0;
  for (const auto& L : layers) {
    wq += L.wq.bytes(); wk += L.wk.bytes(); wv += L.wv.bytes(); wo += L.wo.bytes();
    gt += L.gate.bytes(); up += L.up.bytes(); dn += L.down.bytes(); cp += L.attn_conv_proj.bytes() + L.ffn_conv_proj.bytes();
  }
  add("fc (10240 -> 2048)", fc.bytes(), 0);
  add("attn_k, 5 layers (K of injected rows / of the block rows)", wk, wk);
  add("attn_v, 5 layers", wv, wv);
  add("attn_q, 5 layers", 0, wq);
  add("attn_output, 5 layers", 0, wo);
  add("ffn_gate, 5 layers", 0, gt);
  add("ffn_up, 5 layers", 0, up);
  add("ffn_down, 5 layers", 0, dn);
  add("attn/ffn conv_proj, 5 layers (dynamic conv coefficients)", 0, cp);
  add("selector_hidden", 0, sel_hidden.bytes());
  add("output head (target output.weight), all rows, 7 positions share one pass", 0, head.bytes());
  const size_t rows = static_cast<size_t>(cfg.block_size - 1) * cfg.top_k * 2 + static_cast<size_t>(cfg.block_size - 1);
  add("selector tables, rows gathered (7 x 16 successor + 7 x 16 predecessor + anchor)", 0, rows * sel_succ.row_bytes);
  add("token_embd rows (8 block rows; 2 distinct rows)", 0, 2 * embd.row_bytes);
  size_t norms = 0;
  for (const auto& L : layers) norms += (L.attn_norm.size() + L.ffn_norm.size() + L.q_norm.size() + L.k_norm.size() + L.attn_conv_base.size() + L.ffn_conv_base.size()) * 4;
  add("norms and conv bases (F32, all layers)", norms, norms);
  return out;
}

}  // namespace rue::draft
