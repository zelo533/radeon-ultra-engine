#include "ref/dump.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>

#include "common/common.hpp"

namespace rue::ref {

static void mkdir_p(const std::string& path) {
  std::string cur;
  for (size_t i = 0; i <= path.size(); ++i) {
    if (i == path.size() || path[i] == '/') {
      if (!cur.empty()) ::mkdir(cur.c_str(), 0775);
    }
    if (i < path.size()) cur += path[i];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// top-k of a logit vector (the oracle's rule: value descending, ties to the lower id, NaN last)
// ---------------------------------------------------------------------------------------------------------------
TopKRow top_k_row(const float* logits, int n, int k) {
  TopKRow r;
  std::vector<int32_t> idx(n);
  for (int i = 0; i < n; ++i) idx[i] = i;
  auto cmp = [&](int32_t a, int32_t b) {
    float va = logits[a], vb = logits[b];
    bool na = std::isnan(va), nb = std::isnan(vb);
    if (na != nb) return nb;
    if (va != vb) return va > vb;
    return a < b;
  };
  k = std::min(k, n);
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
  r.ids.assign(idx.begin(), idx.begin() + k);
  for (int i = 0; i < k; ++i) r.val.push_back(logits[r.ids[i]]);
  r.argmax = r.ids.empty() ? -1 : r.ids[0];
  double mx = -INFINITY;
  for (int i = 0; i < n; ++i)
    if (logits[i] > mx) mx = logits[i];
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(logits[i]) - mx);
  r.lse = mx + std::log(s);
  return r;
}

// ---------------------------------------------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------------------------------------------
static std::string shape_str(const std::vector<int64_t>& s) {
  std::string out;
  for (int i = 0; i < 4; ++i) {
    if (i) out += "x";
    out += std::to_string(i < static_cast<int>(s.size()) ? s[i] : 1);
  }
  return out;
}

DumpWriter::DumpWriter(const std::string& dir) : dir_(dir) {
  mkdir_p(dir_);
  mkdir_p(dir_ + "/data");
  mkdir_p(dir_ + "/logits");
  idx_ = std::fopen((dir_ + "/index.tsv").c_str(), "w");
  pos_ = std::fopen((dir_ + "/positions.tsv").c_str(), "w");
  top_ = std::fopen((dir_ + "/top64.tsv").c_str(), "w");
  if (!idx_ || !pos_ || !top_) fail("ref: cannot write into %s", dir_.c_str());
  std::fprintf(idx_, "pos\tname\top\tshape\tdtype\tfile\tsum\tmin\tmax\tord\tnan\tinf\tsrcs\tnote\n");
  std::fprintf(pos_, "pos\ttoken\tfed\tfull\tn_nodes_recorded\tseconds\targmax\n");
  std::fprintf(top_, "pos\ttoken\targmax\tlogsumexp\ttop64_ids\ttop64_logits\n");
}
DumpWriter::~DumpWriter() {
  if (idx_) std::fclose(idx_);
  if (pos_) std::fclose(pos_);
  if (top_) std::fclose(top_);
}

void DumpWriter::position(int pos, int token, const Taps* taps, int argmax, double seconds) {
  int n = 0;
  if (taps && !taps->entries.empty()) {
    char pd[64];
    std::snprintf(pd, sizeof pd, "/data/p%06d", pos);
    mkdir_p(dir_ + pd);
    int ord = 0;
    for (const auto& e : taps->entries) {
      char fn[600];
      std::snprintf(fn, sizeof fn, "%05d_%s.bin", ord, e.name.c_str());
      const std::string rel = std::string("data/p") + [&] { char b[16]; std::snprintf(b, sizeof b, "%06d", pos); return std::string(b); }() + "/" + fn;
      FILE* f = std::fopen((dir_ + "/" + rel).c_str(), "wb");
      if (!f) fail("ref: cannot write %s", rel.c_str());
      std::fwrite(e.raw.data(), 1, e.raw.size(), f);
      std::fclose(f);
      double sum = 0, mn = INFINITY, mx = -INFINITY;
      int64_t nan = 0, inf = 0;
      const size_t cnt = e.raw.size() / 4;
      for (size_t i = 0; i < cnt; ++i) {
        double v;
        if (e.is_int) {
          int32_t x;
          std::memcpy(&x, e.raw.data() + i * 4, 4);
          v = x;
        } else {
          float x;
          std::memcpy(&x, e.raw.data() + i * 4, 4);
          v = x;
          if (std::isnan(v)) { ++nan; continue; }
          if (std::isinf(v)) { ++inf; continue; }
        }
        sum += v;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      std::fprintf(idx_, "%d\t%s\tTAP\t%s\t%s\t%s\t%.9g\t%.9g\t%.9g\t%d\t%" PRId64 "\t%" PRId64 "\t-\t-\n", pos, e.name.c_str(),
                   shape_str(e.shape).c_str(), e.is_int ? "i32" : "f32", rel.c_str(), sum, cnt ? mn : 0.0, cnt ? mx : 0.0, ord, nan, inf);
      ++ord;
    }
    n = ord;
    std::fflush(idx_);
  }
  std::fprintf(pos_, "%d\t%d\tsingle\t%d\t%d\t%.3f\t%d\n", pos, token, n > 0 ? 1 : 0, n, seconds, argmax);
  std::fflush(pos_);
}

void DumpWriter::top64(const TopKRow& r) {
  std::fprintf(top_, "%d\t%d\t%d\t%.9f\t", r.pos, r.token, r.argmax, r.lse);
  for (size_t i = 0; i < r.ids.size(); ++i) std::fprintf(top_, "%s%d", i ? "," : "", r.ids[i]);
  std::fprintf(top_, "\t");
  for (size_t i = 0; i < r.val.size(); ++i) std::fprintf(top_, "%s%.9g", i ? "," : "", static_cast<double>(r.val[i]));
  std::fprintf(top_, "\n");
  std::fflush(top_);
}

void DumpWriter::write_logits(int pos, const float* logits, int n) {
  char b[64];
  std::snprintf(b, sizeof b, "/logits/p%06d.f32", pos);
  FILE* f = std::fopen((dir_ + b).c_str(), "wb");
  if (!f) fail("ref: cannot write logits file");
  std::fwrite(logits, 4, static_cast<size_t>(n), f);
  std::fclose(f);
}

void DumpWriter::write_meta(const std::string& json) {
  std::ofstream(dir_ + "/meta.json") << json << "\n";
}

// ---------------------------------------------------------------------------------------------------------------
// reading
// ---------------------------------------------------------------------------------------------------------------
std::vector<int64_t> IndexRow::dims() const {
  std::vector<int64_t> d;
  std::stringstream ss(shape);
  std::string t;
  while (std::getline(ss, t, 'x')) d.push_back(std::atoll(t.c_str()));
  while (d.size() < 4) d.push_back(1);
  return d;
}
int64_t IndexRow::numel() const {
  int64_t n = 1;
  for (auto v : dims()) n *= v;
  return n;
}

static std::vector<std::string> split_tab(const std::string& line) {
  std::vector<std::string> out;
  size_t b = 0;
  for (;;) {
    size_t e = line.find('\t', b);
    if (e == std::string::npos) {
      out.push_back(line.substr(b));
      break;
    }
    out.push_back(line.substr(b, e - b));
    b = e + 1;
  }
  return out;
}

std::vector<IndexRow> read_index(const std::string& dir, const std::vector<int>& positions) {
  std::ifstream f(dir + "/index.tsv");
  if (!f) fail("ref: cannot read %s/index.tsv", dir.c_str());
  std::set<int> want(positions.begin(), positions.end());
  std::string line;
  std::getline(f, line);
  std::vector<IndexRow> rows;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    // cheap position filter before the full split
    const int pos = std::atoi(line.c_str());
    if (!want.empty() && !want.count(pos)) continue;
    auto c = split_tab(line);
    if (c.size() < 14) continue;
    IndexRow r;
    r.pos = pos;
    r.name = c[1];
    r.op = c[2];
    r.shape = c[3];
    r.dtype = c[4];
    r.file = c[5];
    r.ord = std::atoi(c[9].c_str());
    r.srcs = c[12];
    rows.push_back(std::move(r));
  }
  return rows;
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("ref: cannot read %s", path.c_str());
  f.seekg(0, std::ios::end);
  size_t n = static_cast<size_t>(f.tellg());
  f.seekg(0);
  std::vector<uint8_t> b(n);
  f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(n));
  return b;
}

std::vector<TopKRow> read_top64(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("ref: cannot read %s", path.c_str());
  std::string line;
  std::getline(f, line);
  std::vector<TopKRow> out;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    auto c = split_tab(line);
    if (c.size() < 6) continue;
    TopKRow r;
    r.pos = std::atoi(c[0].c_str());
    r.token = std::atoi(c[1].c_str());
    r.argmax = std::atoi(c[2].c_str());
    r.lse = std::atof(c[3].c_str());
    std::stringstream a(c[4]), b(c[5]);
    std::string t;
    while (std::getline(a, t, ',')) r.ids.push_back(std::atoi(t.c_str()));
    while (std::getline(b, t, ',')) r.val.push_back(static_cast<float>(std::atof(t.c_str())));
    out.push_back(std::move(r));
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// KL from top-64
// ---------------------------------------------------------------------------------------------------------------
KlStats kl_from_top64(const std::vector<TopKRow>& oracle, const std::vector<TopKRow>& ours, std::vector<double>* per_pos) {
  std::map<int, const TopKRow*> mo, mu;
  for (auto& r : oracle) mo[r.pos] = &r;
  for (auto& r : ours) mu[r.pos] = &r;
  KlStats st;
  double sum = 0;
  int agree = 0;
  for (auto& [pos, po] : mo) {
    auto it = mu.find(pos);
    if (it == mu.end()) continue;
    const TopKRow* pu = it->second;
    std::map<int, std::pair<double, double>> pq;   // id -> (P, Q)
    std::map<int, bool> inP, inQ;
    double pmin = 1, qmin = 1;
    for (size_t i = 0; i < po->ids.size(); ++i) {
      double p = std::exp(static_cast<double>(po->val[i]) - po->lse);
      pq[po->ids[i]].first = p;
      inP[po->ids[i]] = true;
      pmin = std::min(pmin, p);
    }
    for (size_t i = 0; i < pu->ids.size(); ++i) {
      double q = std::exp(static_cast<double>(pu->val[i]) - pu->lse);
      pq[pu->ids[i]].second = q;
      inQ[pu->ids[i]] = true;
      qmin = std::min(qmin, q);
    }
    double sp = 0, sq = 0, kl = 0;
    for (auto& [id, v] : pq) {
      double p = inP.count(id) ? v.first : pmin;     // a token outside a top-64 has at most the 64th probability
      double q = inQ.count(id) ? v.second : qmin;
      sp += p;
      sq += q;
      if (p > 0 && q > 0) kl += p * std::log(p / q);
    }
    const double pr = std::max(1.0 - sp, 0.0), qr = std::max(1.0 - sq, 0.0);
    if (pr > 1e-12 && qr > 1e-12) kl += pr * std::log(pr / qr);
    if (kl < 0) kl = 0;
    sum += kl;
    ++st.n;
    if (kl > st.max_kl) {
      st.max_kl = kl;
      st.max_kl_pos = pos;
    }
    if (po->argmax == pu->argmax) ++agree;
    else ++st.top1_mismatch;
    if (per_pos) per_pos->push_back(kl);
  }
  if (st.n) {
    st.mean_kl = sum / st.n;
    st.top1_agree = static_cast<double>(agree) / st.n;
  }
  return st;
}

// ---------------------------------------------------------------------------------------------------------------
// comparison
// ---------------------------------------------------------------------------------------------------------------
namespace {

struct Spec {
  const char* name = nullptr;     // exact node name; '%' = the layer number
  const char* op = nullptr;
  const char* shape = nullptr;
  const char* srcs = nullptr;     // substring of the sources column; '%' = the layer number
  int nth = 0;
  int64_t off = 0, len = -1;      // element window inside the node's data
  enum Scope { Layer, All, Tail } scope = Layer;
};

std::string subst(const char* s, int layer) {
  std::string out;
  for (const char* p = s; *p; ++p) {
    if (*p == '%') out += std::to_string(layer);
    else out += *p;
  }
  return out;
}

// suffix of a layer tap -> how to find its oracle node. nullptr name/op/shape/srcs = do not care.
const std::map<std::string, Spec>& layer_specs() {
  static const std::map<std::string, Spec> m = [] {
    std::map<std::string, Spec> t;
    for (int s = 0; s < 2; ++s) {
      const std::string p = s == 0 ? "hc_attn." : "hc_ffn.";
      t[p + "norm"] = {"norm-%", "RMS_NORM", "2048x4x1x1", nullptr, s};
      t[p + "xn"] = {"hc_norm-%", "RESHAPE", "8192x1x1x1", nullptr, s};
      t[p + "z"] = {nullptr, "SCALE", "260x1x1x1", nullptr, s};
      t[p + "lo"] = {nullptr, "SILU", "256x1x1x1", nullptr, s};
      t[p + "gate"] = {"hc_gate-%", "MUL_MAT", "8192x1x1x1", nullptr, s};
      t[p + "x"] = {"hc_mixed-%", "DSV4_HC_PRE", nullptr, nullptr, s};
      t[p + "inj"] = {"hc_inject-%", "VIEW", nullptr, nullptr, s};
      t[p + "w"] = {nullptr, "SCALE", "4x1x1x1", nullptr, s};
    }
    t["res.after_attn"] = {"hc_combine-%", "DSV4_HC_POST"};
    t["res.after_ffn"] = {"l_last-%", "DSV4_HC_POST"};
    t["res.after_ple"] = {nullptr, "ADD", "2048x4x1x1", nullptr, 1};
    t["gdn.qkvz"] = {"linear_attn_qkvz-%", "MUL_MAT"};
    t["gdn.ba"] = {"beta_alpha-%", "MUL_MAT"};
    t["gdn.conv_in"] = {"conv_state_at-%", nullptr, "3x8192x1x1"};
    t["gdn.conv_raw"] = {"conv_output_raw-%", "SSM_CONV"};
    t["gdn.conv"] = {"conv_output_silu-%", "SILU"};
    t["gdn.q"] = {"q_conv_predelta-%", "SCALE"};
    t["gdn.k"] = {"k_conv_predelta-%", "SCALE"};
    t["gdn.v"] = {"v_conv_predelta-%", "VIEW"};
    t["gdn.beta"] = {"beta_sigmoid-%", "SIGMOID"};
    t["gdn.alpha_sp"] = {"a_softplus-%", "SOFTPLUS"};
    t["gdn.g"] = {"gate-%", "MUL", "32x1x1x1"};
    t["gdn.core"] = {nullptr, "GATED_DELTA_NET", "4096x129x1x1", nullptr, 0, 0, 4096};
    t["gdn.state_out"] = {nullptr, "GATED_DELTA_NET", "4096x129x1x1", nullptr, 0, 4096, 524288};
    t["gdn.normed"] = {nullptr, "MUL", "128x32x1x1", nullptr, 0};
    t["gdn.final"] = {"final_output-%", "RESHAPE"};
    t["gdn.out"] = {"linear_attn_out-%", "MUL_MAT"};
    t["attn.qfull"] = {"Qcur_full-%", "MUL_MAT"};
    t["attn.q_normed"] = {"Qcur_normed-%", "MUL"};
    t["attn.q"] = {"Qcur-%", "ROPE"};
    t["attn.k_proj"] = {"Kcur-%", "MUL_MAT"};
    t["attn.k_normed"] = {"Kcur_normed-%", "MUL"};
    t["attn.k"] = {"Kcur-%", "ROPE"};
    t["attn.v"] = {"Vcur-%", "MUL_MAT"};
    t["attn.idx.k_raw"] = {"indexer_k_raw-%", "MUL_MAT"};
    t["attn.idx.pool_new"] = {"indexer_pool_k_new-%", "RESHAPE"};
    t["attn.idx.q"] = {"indexer_q-%", "ROPE"};
    // the RESHAPE `indexer_k-<l>` is not written when it exceeds 64 KB (long contexts): take the GET_ROWS it views, the second
    // gather from the indexer cache of the layer (the first one fetches the rows of the blocks to pool)
    t["attn.idx.pool"] = {nullptr, "GET_ROWS", nullptr, "cache_idx_k_l%", 1};
    t["attn.idx.score"] = {"indexer_score-%", "LIGHTNING_INDEXER"};
    t["attn.idx.top"] = {"indexer_top_k-%", "TOP_K"};
    t["attn.cells"] = {"indexer_sel_rows-%", nullptr};
    t["attn.pregate"] = {"attn_pregate-%", "VIEW"};
    t["attn.gate"] = {"gate_reshaped-%", "CONT"};
    t["attn.gated"] = {"attn_gated-%", "MUL"};
    t["attn.out"] = {"attn_output-%", "MUL_MAT"};
    t["ffn.router_logits"] = {"ffn_moe_logits-%", "MUL_MAT"};
    t["ffn.probs"] = {"ffn_moe_probs-%", "SOFT_MAX"};
    t["ffn.top8"] = {"ffn_moe_topk-%", "VIEW"};
    t["ffn.wts"] = {"ffn_moe_weights_norm-%", "DIV"};
    t["ffn.gate"] = {"ffn_moe_gate-%", "MUL_MAT_ID"};
    t["ffn.up"] = {"ffn_moe_up-%", "MUL_MAT_ID"};
    t["ffn.swiglu"] = {"ffn_moe_swiglu-%", "SWIGLU"};
    t["ffn.down"] = {"ffn_moe_down-%", "MUL_MAT_ID"};
    t["ffn.weighted"] = {"ffn_moe_weighted-%", "MUL"};
    t["ffn.moe"] = {"ffn_moe_out-%", "ADD"};
    t["ffn.sh_gate"] = {"ffn_gate-%", "MUL_MAT"};
    t["ffn.sh_up"] = {"ffn_up-%", "MUL_MAT"};
    t["ffn.sh_swiglu"] = {"ffn_swiglu-%", "SWIGLU"};
    t["ffn.sh_down"] = {"ffn_shexp-%", "MUL_MAT"};
    t["ffn.sh_glogit"] = {"shared_expert_gate-%", "MUL_MAT"};
    t["ffn.sh_gsig"] = {"shared_expert_gate_sigmoid-%", "SIGMOID"};
    t["ffn.sh_out"] = {"ffn_shexp_gated-%", "MUL"};
    t["ffn.out"] = {"ffn_out-%", "ADD"};
    return t;
  }();
  return m;
}

const std::map<std::string, Spec>& global_specs() {
  static const std::map<std::string, Spec> m = [] {
    std::map<std::string, Spec> t;
    t["tok"] = {"inp_tokens", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["ple.rows"] = {nullptr, "NONE", "16x1x1x1", nullptr, 0, 0, -1, Spec::All};
    t["ple.emb"] = {"ple_embd", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["embed"] = {"model.input_embed", "GET_ROWS", nullptr, nullptr, 0, 0, -1, Spec::All};
    t["hc_init"] = {"hc_init", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["ple.hist"] = {"conv_state_at-%", nullptr, "9x8192x1x1", nullptr, 0, 0, -1, Spec::All};
    t["ple.key"] = {nullptr, "MUL", nullptr, "blk.%.ple_norm_key.weight", 0, 0, -1, Spec::All};
    t["ple.value"] = {nullptr, "MUL_MAT", nullptr, "blk.%.ple_value.weight", 0, 0, -1, Spec::All};
    t["ple.query"] = {nullptr, "MUL", nullptr, "blk.%.ple_norm_query.weight", 0, 0, -1, Spec::All};
    t["ple.a"] = {nullptr, "SCALE", "1x4x1x1", nullptr, 0, 0, -1, Spec::All};
    t["ple.gate"] = {"ple_gate-%", "SIGMOID", nullptr, nullptr, 0, 0, -1, Spec::All};
    t["ple.gv"] = {"ple_gated_value-%", "MUL", nullptr, nullptr, 0, 0, -1, Spec::All};
    t["ple.cin"] = {nullptr, "MUL", nullptr, "blk.%.ple_norm_conv.weight", 0, 0, -1, Spec::All};
    t["ple.conv"] = {"ple_conv_out-%", "RESHAPE", "2048x4x1x1", nullptr, 0, 0, -1, Spec::All};
    t["mtp.e_norm"] = {"mtp_enorm-40", nullptr, nullptr, nullptr, 0, 0, 2048, Spec::All};
    t["mtp.h_norm"] = {"mtp_hnorm-40", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["mtp.eh"] = {"mtp_eh_proj-40", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["mtp.head.norm"] = {"norm-40", "RMS_NORM", "2048x4x1x1", nullptr, 2, 0, -1, Spec::All};
    t["mtp.head.xn"] = {"hc_norm-40", "RESHAPE", "8192x1x1x1", nullptr, 2, 0, -1, Spec::All};
    t["mtp.head.z"] = {nullptr, "SCALE", "256x1x1x1", nullptr, 0, 0, -1, Spec::All};
    t["mtp.head.lo"] = {nullptr, "SILU", "256x1x1x1", nullptr, 2, 0, -1, Spec::All};
    t["mtp.head.gate"] = {"hc_gate-40", "MUL_MAT", "8192x1x1x1", nullptr, 2, 0, -1, Spec::All};
    t["mtp.head.x"] = {"result_norm", nullptr, nullptr, nullptr, 0, 0, -1, Spec::All};
    t["mtp.logits"] = {"result_output", "MUL_MAT", nullptr, nullptr, 0, 0, -1, Spec::All};
    t["h_nextn"] = {"h_nextn", nullptr, nullptr, nullptr, 0, 0, -1, Spec::Tail};
    t["head.norm"] = {"norm", "RMS_NORM", "2048x4x1x1", nullptr, 0, 0, -1, Spec::Tail};
    t["head.xn"] = {"hc_norm", "RESHAPE", "8192x1x1x1", nullptr, 0, 0, -1, Spec::Tail};
    t["head.z"] = {nullptr, "SCALE", "256x1x1x1", nullptr, 0, 0, -1, Spec::Tail};
    t["head.lo"] = {nullptr, "SILU", "256x1x1x1", nullptr, 0, 0, -1, Spec::Tail};
    t["head.gate"] = {"hc_gate", "MUL_MAT", nullptr, nullptr, 0, 0, -1, Spec::Tail};
    t["head.x"] = {"result_norm", nullptr, nullptr, nullptr, 0, 0, -1, Spec::Tail};
    t["logits"] = {"result_output", "MUL_MAT", nullptr, nullptr, 0, 0, -1, Spec::Tail};
    return t;
  }();
  return m;
}

struct Oracle {   // the rows of one position of an oracle dump, cut into layers
  std::vector<const IndexRow*> rows;
  std::vector<int> last;      // index of the l_last-N row, -1 when absent
  int tail_begin = 0;
  void build(std::vector<const IndexRow*> r) {
    rows = std::move(r);
    last.assign(41, -1);
    static const std::regex re("^l_last-(\\d+)$");
    int max_layer = -1;
    for (size_t i = 0; i < rows.size(); ++i) {
      std::smatch m;
      if (std::regex_match(rows[i]->name, m, re)) {
        int l = std::stoi(m[1]);
        if (l >= 0 && l < 41) {
          last[l] = static_cast<int>(i);
          max_layer = std::max(max_layer, l);
        }
      }
    }
    tail_begin = max_layer >= 0 ? last[max_layer] + 1 : 0;
  }
  const IndexRow* find(const Spec& sp, int layer) const {
    size_t b = 0, e = rows.size();
    if (sp.scope == Spec::Layer) {
      b = layer == 0 ? 0 : (last[layer - 1] >= 0 ? static_cast<size_t>(last[layer - 1]) + 1 : 0);
      e = last[layer] >= 0 ? static_cast<size_t>(last[layer]) + 1 : rows.size();
    } else if (sp.scope == Spec::Tail) {
      b = static_cast<size_t>(tail_begin);
    }
    const std::string name = sp.name ? subst(sp.name, layer) : "";
    const std::string srcs = sp.srcs ? subst(sp.srcs, layer) : "";
    int seen = 0;
    for (size_t i = b; i < e; ++i) {
      const IndexRow* r = rows[i];
      if (sp.name && r->name != name) continue;
      if (sp.op && r->op != sp.op) continue;
      if (sp.shape && r->shape != sp.shape) continue;
      if (sp.srcs && r->srcs.find(srcs) == std::string::npos) continue;
      if (r->file == "-") continue;   // not written
      if (seen++ == sp.nth) return r;
    }
    return nullptr;
  }
};

struct Result {
  std::string name;
  int ord = 0;
  double abs = 0, rel = 0, rms = 0;
  bool bad_int = false;
  std::string note;
};

std::string class_of(const std::string& name) {
  std::string s = name;
  if (s.size() > 1 && s[0] == 'L' && std::isdigit(static_cast<unsigned char>(s[1]))) s = s.substr(s.find('.') + 1);
  if (s.rfind("hc_", 0) == 0 || s.rfind("res.", 0) == 0) return "hyper-connections";
  if (s.rfind("gdn.", 0) == 0) return "gated delta net";
  if (s.rfind("attn.idx", 0) == 0) return "indexer";
  if (s.rfind("attn.", 0) == 0) return "attention";
  if (s.rfind("ffn.sh_", 0) == 0) return "shared expert";
  if (s.rfind("ffn.", 0) == 0) return "routed moe";
  if (s.rfind("ple.", 0) == 0) return "ple";
  if (s.rfind("head.", 0) == 0 || s == "logits" || s == "h_nextn") return "head";
  return "inputs";
}

}  // namespace

struct OracleReader::Impl {
  std::string dir;
  int ple_layer;
  int cached_pos = -1;
  bool loaded = false;
  std::map<int, std::vector<IndexRow>> by_pos;   // the whole index, read once
  Oracle O;
};
OracleReader::OracleReader(const std::string& dir, int ple_layer) : p_(new Impl) {
  p_->dir = dir;
  p_->ple_layer = ple_layer;
}
OracleReader::~OracleReader() = default;
bool OracleReader::get_i32(int pos, const std::string& name, std::vector<int32_t>& out) {
  std::vector<float> tmp;
  if (!get(pos, name, tmp)) return false;
  out.resize(tmp.size());
  std::memcpy(out.data(), tmp.data(), tmp.size() * 4);
  return true;
}
bool OracleReader::get(int pos, const std::string& name, std::vector<float>& out) {
  Impl& I = *p_;
  if (!I.loaded) {
    for (auto& r : read_index(I.dir)) I.by_pos[r.pos].push_back(std::move(r));
    I.loaded = true;
  }
  if (I.cached_pos != pos) {
    auto it = I.by_pos.find(pos);
    if (it == I.by_pos.end()) return false;
    std::vector<const IndexRow*> v;
    for (auto& r : it->second) v.push_back(&r);
    I.O.build(v);
    I.cached_pos = pos;
  }
  static const std::regex layer_re("^L(\\d+)\\.(.*)$");
  std::smatch m;
  const std::map<std::string, Spec>* tbl = &global_specs();
  std::string key = name;
  int layer = I.ple_layer;
  if (std::regex_match(name, m, layer_re)) {
    layer = std::stoi(m[1]);
    key = m[2];
    tbl = &layer_specs();
  }
  auto it = tbl->find(key);
  if (it == tbl->end()) return false;
  Spec sp = it->second;
  if (layer == 40 && key == "res.after_ffn") { sp.name = "hc_combine-%"; sp.nth = 1; }
  const IndexRow* r = I.O.find(sp, layer);
  if (!r) return false;
  const std::vector<uint8_t> b = read_file_bytes(I.dir + "/" + r->file);
  const int64_t nb = static_cast<int64_t>(b.size() / 4);
  const int64_t off = it->second.off;
  const int64_t len = it->second.len >= 0 ? it->second.len : nb - off;
  if (off + len > nb) return false;
  out.resize(static_cast<size_t>(len));
  std::memcpy(out.data(), b.data() + off * 4, static_cast<size_t>(len) * 4);
  return true;
}

int compare_dirs(const std::string& oracle_dir, const std::string& our_dir, const CompareOptions& o) {
  std::vector<IndexRow> ours_all = read_index(our_dir, o.positions);
  if (ours_all.empty()) fail("ref: no rows in %s/index.tsv for the requested positions", our_dir.c_str());
  std::set<int> poss;
  for (auto& r : ours_all) poss.insert(r.pos);
  std::vector<int> plist(poss.begin(), poss.end());
  std::vector<IndexRow> orc_all = read_index(oracle_dir, plist);
  const bool oracle_is_tap = !orc_all.empty() && orc_all[0].op == "TAP";
  std::regex filt;
  const bool has_filter = !o.taps.empty();
  if (has_filter) filt = std::regex(o.taps, std::regex::ECMAScript | std::regex::optimize);

  std::map<std::string, std::pair<double, std::string>> worst_by_class;   // class -> (rel, "name @ pos")
  std::map<std::string, int> count_by_class;
  std::map<std::string, std::vector<double>> rels_by_class;
  int total_exceed = 0, total_compared = 0, total_pos = 0;
  std::string first_global;
  double worst_all = 0;
  std::string worst_all_name;

  static const std::regex layer_re("^L(\\d+)\\.(.*)$");
  for (int pos : plist) {
    std::vector<const IndexRow*> ours, orc;
    for (auto& r : ours_all)
      if (r.pos == pos && (!has_filter || std::regex_search(r.name, filt))) ours.push_back(&r);
    for (auto& r : orc_all)
      if (r.pos == pos) orc.push_back(&r);
    if (orc.empty()) {
      std::printf("position %d: not in the oracle dump, skipped\n", pos);
      continue;
    }
    ++total_pos;
    Oracle O;
    std::map<std::string, const IndexRow*> by_name;
    if (oracle_is_tap) {
      for (auto* r : orc) by_name[r->name] = r;
    } else {
      O.build(orc);
    }
    std::vector<Result> results;
    int n_missing = 0;
    std::vector<std::string> missing_names;
    for (const IndexRow* ro : ours) {
      Result res;
      res.name = ro->name;
      res.ord = ro->ord;
      const IndexRow* oracle_row = nullptr;
      Spec sp;
      int layer = 0;
      if (oracle_is_tap) {
        auto it = by_name.find(ro->name);
        if (it != by_name.end()) oracle_row = it->second;
      } else {
        std::smatch m;
        const std::map<std::string, Spec>* tbl = &global_specs();
        std::string key = ro->name;
        if (std::regex_match(ro->name, m, layer_re)) {
          layer = std::stoi(m[1]);
          key = m[2];
          tbl = &layer_specs();
        } else {
          layer = o.ple_layer;
        }
        auto it = tbl->find(key);
        if (it != tbl->end()) {
          sp = it->second;
          if (layer == 40 && key == "res.after_ffn") { sp.name = "hc_combine-%"; sp.nth = 1; }   // the MTP graph names both combines hc_combine
          oracle_row = O.find(sp, layer);
        }
      }
      if (!oracle_row) {
        ++n_missing;
        if (missing_names.size() < 3) missing_names.push_back(ro->name);
        continue;
      }
      // ---- load both
      const std::vector<uint8_t> a = read_file_bytes(our_dir + "/" + ro->file);
      const std::vector<uint8_t> b = read_file_bytes(oracle_dir + "/" + oracle_row->file);
      const bool is_int = ro->dtype == "i32";
      const int64_t na = static_cast<int64_t>(a.size() / 4);
      int64_t off = oracle_is_tap ? 0 : sp.off;
      int64_t nb = static_cast<int64_t>(b.size() / 4);
      int64_t len = oracle_is_tap ? nb : (sp.len >= 0 ? sp.len : nb - off);
      if (off + len > nb) len = nb - off;
      const int32_t* ai = reinterpret_cast<const int32_t*>(a.data());
      const int32_t* bi = reinterpret_cast<const int32_t*>(b.data()) + off;
      const float* af = reinterpret_cast<const float*>(a.data());
      const float* bf = reinterpret_cast<const float*>(b.data()) + off;
      const std::string& nm = ro->name;
      auto has_suffix = [&](const char* suf) { return nm.size() >= std::strlen(suf) && nm.compare(nm.size() - std::strlen(suf), std::strlen(suf), suf) == 0; };

      if (is_int) {
        std::vector<int32_t> x(ai, ai + na), y(bi, bi + len);
        if (has_suffix("attn.idx.top") && !oracle_is_tap) {
          // oracle: top-k over ALL pooled cells including the not-yet-visible ones (score -inf): drop those
          std::string sc_name = nm.substr(0, nm.size() - 3) + "score";
          const Spec& ss = layer_specs().at("attn.idx.score");
          std::smatch m;
          std::regex_match(nm, m, layer_re);
          const IndexRow* sr = O.find(ss, std::stoi(m[1]));
          std::vector<int32_t> yy;
          if (sr) {
            auto sb = read_file_bytes(oracle_dir + "/" + sr->file);
            const float* sf = reinterpret_cast<const float*>(sb.data());
            for (int32_t id : y)
              if (id >= 0 && static_cast<size_t>(id) < sb.size() / 4 && sf[id] > -INFINITY) yy.push_back(id);
          } else {
            yy = y;
          }
          y = yy;
          std::sort(x.begin(), x.end());
          std::sort(y.begin(), y.end());
          res.note = "selected block sets";
        } else if (has_suffix("attn.cells") && !oracle_is_tap) {
          std::vector<int32_t> yy;
          for (int32_t id : y)
            if (id >= 0) yy.push_back(id);
          y = yy;
          std::vector<int32_t> xs = x, ys = y;
          std::sort(xs.begin(), xs.end());
          std::sort(ys.begin(), ys.end());
          if (xs == ys && x != y) res.note = "same cell set, other order";
          x = xs;
          y = ys;
        } else if (has_suffix("ffn.top8")) {
          std::vector<int32_t> xs = x, ys = y;
          std::sort(xs.begin(), xs.end());
          std::sort(ys.begin(), ys.end());
          if (xs == ys && x != y) res.note = "same experts, other order";
          x = xs;
          y = ys;
        }
        size_t bad = 0;
        if (x.size() != y.size()) bad = std::max(x.size(), y.size());
        else
          for (size_t i = 0; i < x.size(); ++i) bad += x[i] != y[i];
        res.bad_int = bad > 0;
        res.abs = static_cast<double>(bad);
        res.rel = bad ? 1.0 : 0.0;
        if (bad && x.size() != y.size()) res.note += " (" + std::to_string(x.size()) + " vs " + std::to_string(y.size()) + " entries)";
        results.push_back(res);
        continue;
      }
      // ---- float data
      int64_t n = std::min<int64_t>(na, len);
      if ((has_suffix("attn.idx.score") || has_suffix("attn.idx.pool")) && !oracle_is_tap && na <= len) {
        // the oracle holds every pooled cell of its cache, the not-yet-visible ones scored -inf: only ours exist
        n = na;
        if (has_suffix("attn.idx.score"))
          for (int64_t i = na; i < len; ++i)
            if (bf[i] > -INFINITY) res.note = "oracle has finite score beyond the visible blocks";
      } else if (na != len) {
        res.note = "size mismatch " + std::to_string(na) + " vs " + std::to_string(len);
        res.rel = 1.0;
        res.abs = INFINITY;
        results.push_back(res);
        continue;
      }
      double mx = 0, ref_max = 0, d2 = 0, r2 = 0;
      bool nan_seen = false;
      for (int64_t i = 0; i < n; ++i) {
        const double x = af[i], y = bf[i];
        if (std::isnan(x) || std::isnan(y)) {
          nan_seen = true;
          continue;
        }
        if (std::isinf(x) || std::isinf(y)) {
          if (x != y) nan_seen = true;
          continue;
        }
        const double d = std::fabs(x - y);
        mx = std::max(mx, d);
        ref_max = std::max(ref_max, std::fabs(y));
        d2 += d * d;
        r2 += y * y;
      }
      res.abs = mx;
      res.rel = nan_seen ? INFINITY : mx / std::max(ref_max, 1e-30);
      res.rms = std::sqrt(d2 / std::max(r2, 1e-60));
      if (nan_seen) res.note = "NaN/Inf mismatch";
      results.push_back(res);
    }
    // ---- report
    std::sort(results.begin(), results.end(), [](const Result& x, const Result& y) { return x.ord < y.ord; });
    int exceed = 0;
    const Result* first = nullptr;
    const Result* worst = nullptr;
    for (auto& r : results) {
      ++total_compared;
      const bool ex = r.rel > o.thr;
      if (ex) {
        ++exceed;
        if (!first) first = &r;
      }
      if (!worst || r.rel > worst->rel) worst = &r;
      auto& w = worst_by_class[class_of(r.name)];
      ++count_by_class[class_of(r.name)];
      rels_by_class[class_of(r.name)].push_back(r.rel);
      if (r.rel >= w.first) w = {r.rel, r.name + " @ pos " + std::to_string(pos)};
    }
    total_exceed += exceed;
    std::printf("pos %d: %zu taps compared, %d exceed %.0e, %d without oracle node", pos, results.size(), exceed, o.thr, n_missing);
    if (worst) std::printf("; worst rel %.2e (%s)", worst->rel, worst->name.c_str());
    std::printf("\n");
    if (worst && worst->rel > worst_all) {
      worst_all = worst->rel;
      worst_all_name = worst->name + " @ pos " + std::to_string(pos);
    }
    if (first)
      std::printf("   FIRST exceeding tap in execution order: %s  rel %.2e  abs %.2e  rms-rel %.2e %s\n", first->name.c_str(), first->rel,
                  first->abs, first->rms, first->note.c_str());
    if (o.all) {
      for (auto& r : results) std::printf("   %-34s rel %.3e  abs %.3e  rms-rel %.3e %s\n", r.name.c_str(), r.rel, r.abs, r.rms, r.note.c_str());
    } else if (exceed) {
      int shown = 0;
      for (auto& r : results)
        if (r.rel > o.thr && &r != first && shown++ < 8)
          std::printf("   exceeds: %-30s rel %.3e  abs %.3e %s\n", r.name.c_str(), r.rel, r.abs, r.note.c_str());
      if (exceed - 1 > shown) std::printf("   ... and %d more\n", exceed - 1 - shown);
    }
    if (n_missing && !missing_names.empty()) {
      std::printf("   (no oracle node for");
      for (auto& s : missing_names) std::printf(" %s", s.c_str());
      std::printf("%s)\n", n_missing > static_cast<int>(missing_names.size()) ? " ..." : "");
    }
  }
  std::printf("\nsummary over %d positions: %d taps compared, %d exceed rel %.0e\n", total_pos, total_compared, total_exceed, o.thr);
  std::printf("relative error per kind (max |d| / max |ref| of the tensor):   median      p99        worst\n");
  for (auto& [k, v] : worst_by_class) {
    auto& rv = rels_by_class[k];
    std::sort(rv.begin(), rv.end());
    const double med = rv.empty() ? 0 : rv[rv.size() / 2], p99 = rv.empty() ? 0 : rv[std::min(rv.size() - 1, rv.size() * 99 / 100)];
    std::printf("  %-18s %5d taps  %.2e   %.2e   %.3e  (%s)\n", k.c_str(), count_by_class[k], med, p99, v.first, v.second.c_str());
  }
  std::printf("worst overall: %.3e (%s)\n", worst_all, worst_all_name.c_str());
  return total_exceed;
}

}  // namespace rue::ref
