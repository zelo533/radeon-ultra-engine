// Real data for the attention-side kernels: the llama.cpp oracle dumps of one attention layer at one position and the layer's
// norm weights from the model file. Header only; used by defs/attn_*.cpp and defs/idx_*.cpp.
#pragma once
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kernels/defs/attn_common.hpp"
#include "kernels/support/fixtures.hpp"

namespace rue::kernels::seq {

inline const OracleSet& oracle_set(const std::string& name) {
  static std::map<std::string, std::unique_ptr<OracleSet>> sets;
  auto it = sets.find(name);
  if (it == sets.end()) it = sets.emplace(name, std::make_unique<OracleSet>(oracle_root() + "/acts/" + name)).first;
  return *it->second;
}

inline std::vector<float> model_f32(const std::string& tensor, size_t n) {
  const auto& t = model_file().get(tensor);
  if (t.type != gguf::Type::F32 || t.n_elements() != n) fail("%s: not F32 x %zu", tensor.c_str(), n);
  std::vector<float> v(n);
  std::memcpy(v.data(), t.data, n * 4);
  return v;
}

struct AttnWeights {
  std::vector<float> qn, kn, ikn, iqn;   // attn_q_norm, attn_k_norm (256), indexer.k_norm, indexer.q_norm (128)
};
inline AttnWeights load_attn_weights(uint32_t layer) {
  AttnWeights w;
  w.qn = model_f32(strf("blk.%u.attn_q_norm.weight", layer), 256);
  w.kn = model_f32(strf("blk.%u.attn_k_norm.weight", layer), 256);
  w.ikn = model_f32(strf("blk.%u.indexer.k_norm.weight", layer), 128);
  w.iqn = model_f32(strf("blk.%u.indexer.q_norm.weight", layer), 128);
  return w;
}

struct AttnOracle {
  std::vector<float> qfull;      // [16][512]  raw q + gate
  std::vector<float> kraw, vraw; // [512]
  std::vector<float> ikraw;      // [128]
  std::vector<float> iqraw;      // [512]  indexer.q_proj output
  std::vector<float> qnormed, qrope, knormed, krope, vcur;   // [16][256], [16][256], [2][256], [2][256], [2][256]
  std::vector<float> iq;         // [4][128] indexer_q (norm + rope)
  std::vector<float> pool_new;   // [128] (empty unless the position completes a block)
  std::vector<float> pregate, gated;   // [4096]
  std::vector<float> score;      // indexer_score (empty when not present)
  std::vector<int32_t> top_k;    // indexer_top_k
};

inline AttnOracle load_attn_oracle(const std::string& set, int pos, uint32_t layer) {
  const OracleSet& os = oracle_set(set);
  const std::string L = strf("-%u", layer);
  AttnOracle o;
  auto last = [&](const char* nm) {
    const auto v = os.find(pos, std::string(nm) + L);
    if (v.empty()) fail("oracle %s: no node %s%s at position %d", set.c_str(), nm, L.c_str(), pos);
    return os.load_f32(*v.back());
  };
  auto first = [&](const char* nm) {
    const auto v = os.find(pos, std::string(nm) + L);
    if (v.empty()) fail("oracle %s: no node %s%s at position %d", set.c_str(), nm, L.c_str(), pos);
    return os.load_f32(*v.front());
  };
  o.qfull = first("Qcur_full");
  o.kraw = first("Kcur");
  o.vraw = first("Vcur");
  o.ikraw = first("indexer_k_raw");
  o.qnormed = first("Qcur_normed");
  o.qrope = last("Qcur");
  o.knormed = first("Kcur_normed");
  o.krope = last("Kcur");
  o.vcur = last("Vcur");
  o.iq = first("indexer_q");
  o.pregate = first("attn_pregate");
  o.gated = first("attn_gated");
  const std::string wname = strf("blk.%u.indexer.q_proj.weight", layer);
  for (const OracleNode& n : os.nodes())
    if (n.pos == pos && n.op == "MUL_MAT" && n.srcs.find(wname) != std::string::npos && n.has_data()) o.iqraw = os.load_f32(n);
  if (o.iqraw.size() != 512) fail("oracle %s: indexer q projection of layer %u at %d not found", set.c_str(), layer, pos);
  if (!os.find(pos, "indexer_pool_k_new" + L).empty()) o.pool_new = first("indexer_pool_k_new");
  if (!os.find(pos, "indexer_score" + L).empty()) {
    o.score = first("indexer_score");
    o.top_k = os.load_i32(*os.find(pos, "indexer_top_k" + L).front());
  }
  return o;
}

// positions 0..3 of acts/short24: q after RoPE, the K/V cells (f16), the oracle's attention output
struct DenseReal {
  std::vector<AttnOracle> o;
  std::vector<float> q;                 // [4][4096]
  std::vector<uint16_t> kc, vc;         // [4][2][256] f16 bits
};
inline DenseReal load_dense_real(uint32_t layer) {
  DenseReal d;
  for (int p = 0; p < 4; ++p) {
    d.o.push_back(load_attn_oracle("short24", p, layer));
    d.q.insert(d.q.end(), d.o.back().qrope.begin(), d.o.back().qrope.end());
    for (float x : d.o.back().krope) d.kc.push_back(f32_to_f16(x));
    for (float x : d.o.back().vcur) d.vc.push_back(f32_to_f16(x));
  }
  return d;
}

}  // namespace rue::kernels::seq
