// rue-prefillparity: correctness tool of the batched prompt reading (GpuPrefill; label gpu + model).
//
//   --mode rows      prefill of the first N tokens of a real prompt against N plain decode steps: the residual after every block of every row, then the
//                    sequence state (recurrent states, conv rings, K / V cells, index-key ring, pooled keys)
//   --mode handover  prefill N tokens, then G greedy decode tokens, against decode-only: logits of the first decode step (KL, top-1), the token streams
//   --mode chunks    one prompt of long2100 (crosses position 2,051) read as one feed and as feed lists cut at other positions (two halves, N - 37 + a 37-token tail, a 1,500-token
//                    prefix and the rest, 37 + middle + 14): last-row logits and the state against decode-only and against the one feed. Feed lists are not bit-identical to each other
//                    (another cut is another float order). The only criterion is the first-token KL of every variant against decode-only (limit 0.05); the comparisons between the feed
//                    lists and of the states are printed, not judged
//   --mode oracle    distribution level against llama.cpp: for a sample of positions p of mixed512 / gen code / gen think: prefill p tokens, logits at p
//   --mode idxcheck  the indexer of the last attention layer on real text at --positions a,b,c (up to 131,000): the card's selection against the CPU's exact top-512, its scores against double precision
//   --mode kl        prefill-only logits at the last position vs decode-only for an arbitrary id file (--ids-file)
//   rue-prefillparity [--mode M] [--n N] [--gen G] [--kv CELLS] [--src mixed512|long2100] [--stride S]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/api.hpp"
#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"
#include "kernels/kernel.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

std::vector<long> parse_ints(const std::string& s, size_t from = 0, size_t to = std::string::npos) {
  std::vector<long> v;
  to = std::min(to, s.size());
  for (size_t i = from; i < to;) {
    if (s[i] >= '0' && s[i] <= '9') {
      long x = 0;
      while (i < to && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}

std::string slurp(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot read %s", path.c_str());
  std::string s;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  std::fclose(f);
  return s;
}

// the array after "key": [ ... ] of a small JSON file (no nesting)
std::vector<long> json_array(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("key %s not found", key);
  size_t a = s.find('[', k), b = s.find(']', a);
  return parse_ints(s, a + 1, b);
}

struct Top64 {
  long pos = 0, token = 0, argmax = 0;
  double lse = 0;
  std::vector<long> ids;
  std::vector<double> logits;
};

std::vector<Top64> read_top64(const std::string& path) {
  std::vector<Top64> v;
  std::string s = slurp(path);
  size_t i = s.find('\n') + 1;
  while (i < s.size()) {
    size_t e = s.find('\n', i);
    if (e == std::string::npos) e = s.size();
    std::string line = s.substr(i, e - i);
    i = e + 1;
    std::vector<std::string> f;
    size_t st = 0;
    for (size_t k = 0; k <= line.size(); ++k)
      if (k == line.size() || line[k] == '\t') f.push_back(line.substr(st, k - st)), st = k + 1;
    if (f.size() < 6) continue;
    Top64 t;
    t.pos = std::atol(f[0].c_str()); t.token = std::atol(f[1].c_str()); t.argmax = std::atol(f[2].c_str()); t.lse = std::atof(f[3].c_str());
    t.ids = parse_ints(f[4]);
    size_t b = 0;
    for (size_t k = 0; k <= f[5].size(); ++k)
      if (k == f[5].size() || f[5][k] == ',') t.logits.push_back(std::atof(f[5].substr(b, k - b).c_str())), b = k + 1;
    v.push_back(std::move(t));
  }
  return v;
}

// logits of the GPU against one oracle row (top-64 + logsumexp): returns KL on the renormalised top-64 set, GPU top-1
struct OracleCmp {
  double kl = 0, lse_diff = 0;
  bool top1 = false;
  long gpu_top = 0;
};
OracleCmp compare_oracle(const std::vector<float>& g, const Top64& o) {
  double mg = -1e300;
  size_t ag = 0;
  for (size_t i = 0; i < g.size(); ++i)
    if (g[i] > mg) mg = g[i], ag = i;
  double zg = 0;
  for (float x : g) zg += std::exp(double(x) - mg);
  const double lse_g = mg + std::log(zg);
  double sp = 0, sq = 0;
  std::vector<double> p(o.ids.size()), q(o.ids.size());
  for (size_t i = 0; i < o.ids.size(); ++i) {
    p[i] = std::exp(o.logits[i] - o.lse);
    q[i] = std::exp(double(g[static_cast<size_t>(o.ids[i])]) - lse_g);
    sp += p[i];
    sq += q[i];
  }
  OracleCmp c;
  for (size_t i = 0; i < o.ids.size(); ++i) c.kl += (p[i] / sp) * (std::log(p[i] / sp) - std::log(std::max(q[i] / sq, 1e-300)));
  c.lse_diff = std::fabs(lse_g - o.lse);
  c.top1 = static_cast<long>(ag) == o.argmax;
  c.gpu_top = static_cast<long>(ag);
  return c;
}



struct Err {
  double max_rel = 0, rms_rel = 0, max_abs = 0;
};
Err compare(const float* a, const float* b, size_t n) {
  double mx = 0, mb = 0, s2 = 0, b2 = 0;
  for (size_t i = 0; i < n; ++i) {
    double d = std::fabs(double(a[i]) - double(b[i]));
    mx = std::max(mx, d);
    mb = std::max(mb, std::fabs(double(b[i])));
    s2 += (double(a[i]) - double(b[i])) * (double(a[i]) - double(b[i]));
    b2 += double(b[i]) * double(b[i]);
    if (!std::isfinite(a[i])) return {1e30, 1e30, 1e30};
  }
  Err e;
  e.max_abs = mx;
  e.max_rel = mx / std::max(mb, 1e-30);
  e.rms_rel = std::sqrt(s2 / std::max(b2, 1e-30));
  return e;
}
std::vector<float> to_floats(const std::vector<uint8_t>& raw) {
  std::vector<float> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), raw.size());
  return v;
}

// ---- state snapshot ------------------------------------------------------------------------------------------------------------------
struct Snap {
  std::vector<float> gdn, gconv, pconv;
  std::vector<uint16_t> idx;
  std::vector<std::vector<uint16_t>> k, v, pooled;
  uint32_t n = 0;
  bool q8 = false;   // the K / V cells are the dequantised 8-bit cache
};
Snap snapshot(GpuCore& core, uint32_t n) {
  SeqState& s = core.seq();
  Snap o;
  o.n = n;
  o.q8 = core.kv_format().compressed();
  o.gdn.resize(s.gdn_state.size / 4);
  s.gdn_state.download(o.gdn.data(), s.gdn_state.size);
  o.gconv.resize(s.gdn_conv.size / 4);
  s.gdn_conv.download(o.gconv.data(), s.gdn_conv.size);
  o.pconv.resize(s.ple_conv.size / 4);
  s.ple_conv.download(o.pconv.data(), s.ple_conv.size);
  o.idx.resize(s.idx_raw.size / 2);
  s.idx_raw.download(o.idx.data(), s.idx_raw.size);
  const size_t nblocks = core.capacity() / 4;
  for (size_t l = 0; l < s.kv_k.size(); ++l) {
    std::vector<uint16_t> k = kv_read_f16(s.kv_k[l], core.kv_format().k, 0, n), v = kv_read_f16(s.kv_v[l], core.kv_format().v, 0, n), pl(size_t(n / 4) * 128);   // the 8-bit cache: the cells as the readers dequantise them
    if (!pl.empty()) s.pooled_keys.download(pl.data(), pl.size() * 2, l * nblocks * 128 * 2);
    o.k.push_back(std::move(k));
    o.v.push_back(std::move(v));
    o.pooled.push_back(std::move(pl));
  }
  return o;
}
std::vector<float> h2f(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = kernels::f16_to_f32(v[i]);
  return f;
}
// ring rows that hold positions [n - keep, n): slot = pos mod len; row_floats per slot
std::vector<float> ring_rows(const std::vector<float>& ring, size_t layers, size_t len, size_t row, uint32_t n, uint32_t keep) {
  std::vector<float> o;
  for (size_t l = 0; l < layers; ++l)
    for (uint32_t p = n > keep ? n - keep : 0; p < n; ++p) o.insert(o.end(), ring.begin() + (l * len + p % len) * row, ring.begin() + (l * len + p % len) * row + row);
  return o;
}
int g_fail = 0;
bool g_strict = true;   // state comparisons count as failures only where both sides were fed the same inputs (rows --inject); free-running runs diverge by the chaos of the model
void report(const char* what, const Err& e, double tol) {
  const bool bad = !(e.rms_rel <= tol);
  std::printf("  %-34s rms-rel %.3e  max|diff| %.3e  max-rel %.3e %s\n", what, e.rms_rel, e.max_abs, e.max_rel, bad ? (g_strict ? "  <-- ABOVE TOLERANCE" : "  (free-running: not a criterion)") : "");
  if (bad && g_strict) ++g_fail;
}
void compare_snaps(const Snap& a, const Snap& b, const char* tag, double tol_state) {
  std::printf("state after %u tokens: %s\n", a.n, tag);
  report("gdn recurrent state (30 layers)", compare(a.gdn.data(), b.gdn.data(), a.gdn.size()), tol_state);
  {
    auto x = ring_rows(a.gconv, 30, 36, 8192, a.n, 3), y = ring_rows(b.gconv, 30, 36, 8192, b.n, 3);
    report("gdn conv ring (last 3 rows)", compare(x.data(), y.data(), x.size()), tol_state);
  }
  {
    auto x = ring_rows(a.pconv, 1, 42, 8192, a.n, 9), y = ring_rows(b.pconv, 1, 42, 8192, b.n, 9);
    // ring [42][8192] only one layer-group: rows (pos mod 42)
    report("n-gram conv ring (last 9 rows)", compare(x.data(), y.data(), x.size()), tol_state);
  }
  {
    std::vector<float> x, y;
    for (size_t l = 0; l < 10; ++l)
      for (uint32_t p = a.n > 4 ? a.n - 4 : 0; p < a.n; ++p)
        for (size_t c = 0; c < 128; ++c) {
          x.push_back(kernels::f16_to_f32(a.idx[(l * 37 + p % 37) * 128 + c]));
          y.push_back(kernels::f16_to_f32(b.idx[(l * 37 + p % 37) * 128 + c]));
        }
    report("index-key ring (last 4 rows)", compare(x.data(), y.data(), x.size()), 2e-3);
  }
  Err kw, vw, pw;
  for (size_t l = 0; l < a.k.size(); ++l) {
    auto ka = h2f(a.k[l]), kb = h2f(b.k[l]), va = h2f(a.v[l]), vb = h2f(b.v[l]);
    Err e = compare(ka.data(), kb.data(), ka.size());
    kw.rms_rel = std::max(kw.rms_rel, e.rms_rel); kw.max_abs = std::max(kw.max_abs, e.max_abs); kw.max_rel = std::max(kw.max_rel, e.max_rel);
    e = compare(va.data(), vb.data(), va.size());
    vw.rms_rel = std::max(vw.rms_rel, e.rms_rel); vw.max_abs = std::max(vw.max_abs, e.max_abs); vw.max_rel = std::max(vw.max_rel, e.max_rel);
    if (!a.pooled[l].empty()) {
      auto pa = h2f(a.pooled[l]), pb = h2f(b.pooled[l]);
      e = compare(pa.data(), pb.data(), pa.size());
      pw.rms_rel = std::max(pw.rms_rel, e.rms_rel); pw.max_abs = std::max(pw.max_abs, e.max_abs); pw.max_rel = std::max(pw.max_rel, e.max_rel);
    }
  }
  // 8-bit cache: the two reads (batched, decode steps) quantise values that differ by the float order of the projections (1e-4 .. 1e-3 relative); a value near a rounding boundary of
  // the step (1/127 of the group's largest) lands one step apart, which is about 1e-2 of the cell's rms for the values that flip: the limit for the dequantised cells is 1e-2 instead of 2e-3
  const double kv_tol = a.q8 ? 1e-2 : 2e-3;
  report("K cells (worst of 10 layers)", kw, kv_tol);
  report("V cells (worst of 10 layers)", vw, kv_tol);
  report("pooled keys (worst of 10 layers)", pw, 2e-3);
}

// ---- logits ------------------------------------------------------------------------------------------------------------------------
struct LogitCmp { double kl = 0, max_diff = 0, margin = 0; long top_a = 0, top_b = 0; bool top1 = false; };
// KL(a || b) over the whole vocabulary, a = reference
LogitCmp compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
  auto lse = [](const std::vector<float>& g, size_t& arg, double& second) {
    double m = -1e300;
    arg = 0;
    for (size_t i = 0; i < g.size(); ++i)
      if (g[i] > m) m = g[i], arg = i;
    second = -1e300;
    double z = 0;
    for (size_t i = 0; i < g.size(); ++i) {
      z += std::exp(double(g[i]) - m);
      if (i != arg && g[i] > second) second = g[i];
    }
    return m + std::log(z);
  };
  size_t aa, ab;
  double sa, sb;
  const double la = lse(a, aa, sa), lb = lse(b, ab, sb);
  LogitCmp c;
  for (size_t i = 0; i < a.size(); ++i) {
    const double p = std::exp(double(a[i]) - la);
    if (p > 1e-12) c.kl += p * ((double(a[i]) - la) - (double(b[i]) - lb));
    c.max_diff = std::max(c.max_diff, std::fabs(double(a[i]) - double(b[i])));
  }
  c.top_a = static_cast<long>(aa);
  c.top_b = static_cast<long>(ab);
  c.top1 = aa == ab;
  c.margin = double(a[aa]) - sa;
  return c;
}

std::vector<long> load_ids(const std::string& src, GpuCore* core = nullptr) {
  const std::string root = env_str("RUE_ORACLE");
  if (src.rfind("text:", 0) == 0) {   // text:FILE[,FILE...]: real text, tokenised without a chat template (natural data for the long tests)
    if (!core) fail("text sources need the model");
    tok::Tokenizer tk = tok::Tokenizer::load(core->weights_file());
    std::string all;
    size_t a = 5;
    while (a <= src.size()) {
      size_t b = src.find(',', a);
      if (b == std::string::npos) b = src.size();
      all += slurp(src.substr(a, b - a)) + "\n";
      a = b + 1;
    }
    std::vector<int32_t> ids = tk.encode(all, false);
    return std::vector<long>(ids.begin(), ids.end());
  }
  if (src == "long2100") return parse_ints(slurp(root + "/acts/long2100/ids.json"));
  if (src == "mixed512") return parse_ints(slurp(root + "/logits/mixed512/ids.json"));
  return parse_ints(slurp(src));
}


// ---- attnstat : the REAL selections of the indexer on a real prompt: how big is the union of the selections of 4 / 8 / 16 / 32 consecutive rows? ----
// Runs the prefill in parity mode (one command buffer per stage) and reads idx.sel after every pf_idx_union stage. Prints, per position range (and for 16 rows per layer),
// the mean union size in blocks / 512 for each tile height, the successive-row overlap, and the kernel's own ucount (16 rows + tail blocks).
int run_attnstat(GpuCore& core, const std::vector<long>& ids, int n, uint32_t chunk) {
  const uint32_t N = static_cast<uint32_t>(std::min<size_t>(ids.size(), static_cast<size_t>(n)));
  PrefillOptions po;
  po.chunk = chunk;
  po.parity = true;
  po.verbose = false;
  GpuPrefill pp(core, po);
  core.reset_state();
  const int kH[5] = {2, 4, 8, 16, 32};
  std::vector<double> popc(17, 0.0);   // histogram: blocks of the 16-row union by the number of rows that selected them
  struct Acc { double sum[5] = {0, 0, 0, 0, 0}; double cnt[5] = {0, 0, 0, 0, 0}; double ovl = 0, ovn = 0, kern = 0, kcnt = 0; };
  std::map<int, Acc> by_range;     // position range (8K steps)
  std::map<int, Acc> by_layer;     // attention layer index within the chunk order
  auto layer_of = [](const std::string& st) { return std::atoi(st.c_str() + 1); };
  pp.stage_hook = [&](uint32_t pos0, uint32_t T, const std::string& st, Workspace& ws) {
    const size_t k = st.find(".attn.idx_union");
    if (k == std::string::npos) return;
    const int gi = std::atoi(st.c_str() + k + 15);
    const uint32_t G = 1024;
    const uint32_t first_row = pos0 >= 2051 ? 0 : 2051 - pos0;
    const uint32_t g0 = first_row / 16 * 16 + static_cast<uint32_t>(gi) * G;
    const uint32_t rows = std::min(G, T - g0);
    std::vector<uint8_t> raw = ws.read("idx.sel"), uc = ws.read("idx.ucount");
    const uint32_t* sel = reinterpret_cast<const uint32_t*>(raw.data());
    const uint32_t* ucount = reinterpret_cast<const uint32_t*>(uc.data());
    const int layer = layer_of(st);
    std::vector<uint64_t> bm(1024);
    for (int hi = 0; hi < 5; ++hi) {
      const uint32_t h = static_cast<uint32_t>(kH[hi]);
      for (uint32_t r0 = 0; r0 + h <= rows; r0 += h) {   // aligned groups of h rows (relative to the group start, a multiple of 16)
        const uint32_t p = pos0 + g0 + r0;
        if (p < 2051) continue;
        std::fill(bm.begin(), bm.end(), 0);
        for (uint32_t r = 0; r < h; ++r)
          for (uint32_t j = 0; j < 512; ++j) { const uint32_t b = sel[size_t(r0 + r) * 512 + j]; bm[b >> 6] |= 1ull << (b & 63); }
        uint32_t u = 0;
        for (uint64_t w : bm) u += static_cast<uint32_t>(__builtin_popcountll(w));
        if (hi == 3) {
          std::vector<uint8_t> cnt(65536, 0);
          for (uint32_t r = 0; r < h; ++r) for (uint32_t j = 0; j < 512; ++j) ++cnt[sel[size_t(r0 + r) * 512 + j]];
          for (uint32_t b = 0; b < 65536; ++b) if (cnt[b]) popc[cnt[b]] += 1;
        }
        Acc& a = by_range[int(p / 8192)];
        Acc& b = by_layer[layer];
        a.sum[hi] += u / 512.0; a.cnt[hi] += 1;
        if (hi == 3) { b.sum[hi] += u / 512.0; b.cnt[hi] += 1; }
      }
    }
    for (uint32_t r = 1; r < rows; ++r) {   // successive-row overlap
      if (pos0 + g0 + r < 2051) continue;
      uint32_t common = 0, ia = 0, ib = 0;
      const uint32_t* A = sel + size_t(r - 1) * 512; const uint32_t* B = sel + size_t(r) * 512;
      while (ia < 512 && ib < 512) { if (A[ia] == B[ib]) { ++common; ++ia; ++ib; } else if (A[ia] < B[ib]) ++ia; else ++ib; }
      Acc& a = by_range[int((pos0 + g0 + r) / 8192)];
      a.ovl += common / 512.0; a.ovn += 1;
    }
    for (uint32_t t = g0; t < g0 + rows; t += 16) {
      if (pos0 + t + 15 < 2051 || t + 16 > T) continue;
      Acc& a = by_range[int((pos0 + t) / 8192)];
      a.kern += ucount[t / 16] / 512.0; a.kcnt += 1;
    }
  };
  std::vector<int32_t> t32(ids.begin(), ids.begin() + N);
  pp.feed(t32, 0, N);
  std::printf("attnstat: %u tokens, chunk %u; mean union / 512 of consecutive aligned rows (1 row = 1.00; 2-row tiles in the first column)\n", N, chunk);
  std::printf("%-14s %8s %8s %8s %8s %8s   %8s  %10s  (tiles of 16 counted)\n", "positions", "2 rows", "4 rows", "8 rows", "16 rows", "32 rows", "overlap", "kern ucnt");
  for (const auto& kv : by_range) {
    const Acc& a = kv.second;
    std::printf("%5dK-%-6dK", kv.first * 8, kv.first * 8 + 8);
    for (int hi = 0; hi < 5; ++hi) std::printf(" %8.3f", a.cnt[hi] ? a.sum[hi] / a.cnt[hi] : 0.0);
    std::printf("   %8.4f  %10.3f  (%.0f)\n", a.ovn ? a.ovl / a.ovn : 0.0, a.kcnt ? a.kern / a.kcnt : 0.0, a.cnt[3]);
  }
  { double tot = 0; for (double v : popc) tot += v;
    std::printf("blocks of the 16-row union by number of rows selecting them (share of the union):");
    for (int i = 1; i <= 16; ++i) std::printf(" %d:%.3f", i, tot ? popc[i] / tot : 0.0);
    std::printf("\n"); }
  std::printf("per attention layer, 16 rows:");
  for (const auto& kv : by_layer) std::printf("  L%d %.3f", kv.first, kv.second.cnt[3] ? kv.second.sum[3] / kv.second.cnt[3] : 0.0);
  std::printf("\n");
  return 0;
}

// ---- diag: one block, stage by stage, decode against prefill from the SAME input residual ---------------------------------------------------------
int run_diag(GpuCore& core, const std::vector<long>& ids, int n, uint32_t kv, int B) {
  (void)kv;
  const uint32_t N = static_cast<uint32_t>(n);
  std::printf("diag: block %d (%s), %u rows of mixed512; prefill (parity executor, injected input) against decode, stage by stage\n", B,
              core.model().find(strf("blk.%d.ssm_out.weight", B)) ? "GDN" : "attention", N);
  const bool gdn = core.model().find(strf("blk.%d.ssm_out.weight", B)) != nullptr;
  const std::string L = strf("L%d.", B);
  const char* Rin = B == 0 ? nullptr : (B == 1 ? "R" : "R2");   // buffer that holds the input of block B (after block B-1)
  const char* Rb = B == 0 ? "R" : "R2";                          // buffer that holds the residual inside block B (decode: R before the PLE, R2 after)
  struct Rec { std::map<std::string, std::vector<float>> v; };
  std::vector<Rec> dec(N), dec2(N);
  // ---- decode (twice: the second pass adds a relative noise of +-2^-23 to the input residual of block B: the noise floor of two equivalent evaluations) ----
  DecodeExec& pe = core.parity_exec(false, HeadMode::None, false);
  const auto& stages = pe.dp->plan.stages();
  auto run = [&](size_t a, size_t b) {
    core.submitter().submit(pe.ex->recorders(a, b), 0);
    core.submitter().wait_poll(0);
  };
  std::vector<float> rin_rows;   // [N][8192]: the decode residual that enters block B
  rin_rows.reserve(size_t(N) * 8192);
  for (int pass = 0; pass < 2; ++pass) {
  core.reset_state();
  std::vector<Rec>& dec_ = pass == 0 ? dec : dec2;
  uint32_t lcg = 12345u;
  for (uint32_t p = 0; p < N; ++p) {
    core.write_step_row(static_cast<uint32_t>(ids[p]));
    core.set_position(pe, p);
    for (size_t si = 0; si < stages.size(); ++si) {
      const std::string& nm = stages[si].name;
      const bool blockB = nm.rfind(L, 0) == 0;
      if (nm.rfind("L", 0) == 0 && !blockB) {
        int il = std::atoi(nm.c_str() + 1);
        if (il > B) break;
      }
      if (nm.rfind("head", 0) == 0) break;
      if (blockB && nm == L + "hc_attn.norm") {   // the input of block B
        std::vector<float> r = to_floats(pe.ws->read(Rin ? Rin : "R"));
        r.resize(8192);
        if (pass == 0) rin_rows.insert(rin_rows.end(), r.begin(), r.end());
        else {
          for (float& v : r) { lcg = lcg * 1664525u + 1013904223u; v *= 1.0f + ((lcg >> 31) ? 1.1920929e-7f : -1.1920929e-7f); }
          pe.ws->write(Rin ? Rin : "R", r.data(), r.size() * 4);
        }
      }
      run(si, si);
      auto grab = [&](const char* key, const char* buf, size_t nfl) {
        std::vector<float> v = to_floats(pe.ws->read(buf));
        v.resize(nfl);
        dec_[p].v[key] = std::move(v);
      };
      if (!blockB) continue;
      if (nm == L + "hc_attn.up") grab("x", "x", 2048);
      if (nm == L + (gdn ? "gdn.write" : "attn.write")) grab("R_mix", Rb, 8192);
      if (nm == L + "ffn.router") { grab("logits", "moe.logits", 256); grab("sg", "moe.sg", 1); }
      if (nm == L + "ffn.gate_up") { grab("ids", "moe.ids", 8); grab("wts", "moe.wts", 8); }
      if (nm == L + "ffn.down") { grab("y", "y", 2048); grab("sh", "sh.out", 2048); }
      if (nm == L + "ffn.write") grab("R_out", Rb, 8192);
    }
    core.seq().pos = p + 1;
  }
  }
  // ---- prefill ----
  PrefillOptions po;
  po.chunk = (N + 15) / 16 * 16;
  po.parity = true;
  po.verbose = false;
  GpuPrefill pp(core, po);
  core.reset_state();
  std::vector<Rec> pf(N);
  const std::string prev_last = B == 0 ? "start.emb" : strf("L%d.ffn.write", B - 1);
  const std::string rbuf_in = B <= 1 ? "R" : "R2";
  pp.stage_hook = [&](uint32_t pos0, uint32_t T, const std::string& st, Workspace& ws) {
    (void)pos0;
    auto grab = [&](const char* key, const char* buf, size_t per) {
      std::vector<float> v = to_floats(ws.read(buf));
      for (uint32_t t = 0; t < T; ++t) pf[t].v[key].assign(v.begin() + size_t(t) * per, v.begin() + size_t(t + 1) * per);
    };
    if (st == prev_last) {   // inject the decode residual of every row into the input of block B
      ws.write(rbuf_in.c_str(), rin_rows.data(), size_t(T) * 8192 * 4);
    }
    if (st.rfind(L, 0) != 0) return;
    if (st == L + "hc_attn.up") grab("x", "x", 2048);
    if (st == L + (gdn ? "gdn.out" : "attn.out")) grab("R_mix", Rb, 8192);
    if (st == L + "ffn.router") { grab("logits", "moe.logits", 256); grab("sg", "moe.sg", 1); }
    if (st == L + "ffn.book2") { grab("sel_id", "moe.sel_id", 8); grab("sel_w", "moe.sel_w", 8); }
    if (st == L + "ffn.down") { grab("out", "moe.out", 8 * 2048); grab("sh", "sh.out", 2048); }
    if (st == L + "ffn.write") grab("R_out", Rb, 8192);
  };
  std::vector<int32_t> t32(ids.begin(), ids.begin() + N);
  pp.feed(t32, 0, N);
  // ---- compare ----
  int fails = 0;
  auto stat = [&](const char* what, auto get_a, auto get_b, size_t per) {
    std::vector<double> v;
    double worst_max = 0;
    for (uint32_t t = 0; t < N; ++t) {
      std::vector<float> a = get_a(t), b = get_b(t);
      if (a.size() < per || b.size() < per) { std::printf("  %-28s missing\n", what); return; }
      Err e = compare(a.data(), b.data(), per);
      v.push_back(e.rms_rel);
      worst_max = std::max(worst_max, e.max_abs);
    }
    std::sort(v.begin(), v.end());
    std::printf("  %-28s median rms-rel %.3e  p90 %.3e  worst %.3e  (max|diff| %.3e)\n", what, v[v.size() / 2], v[size_t(v.size() * 0.9)], v.back(), worst_max);
  };
  stat("hc x (float)", [&](uint32_t t) { return dec[t].v["x"]; }, [&](uint32_t t) { return pf[t].v["x"]; }, 2048);
  stat("residual after the mixer", [&](uint32_t t) { return dec[t].v["R_mix"]; }, [&](uint32_t t) { return pf[t].v["R_mix"]; }, 8192);
  stat("router logits", [&](uint32_t t) { return dec[t].v["logits"]; }, [&](uint32_t t) { return pf[t].v["logits"]; }, 256);
  stat("shared-expert gate logit", [&](uint32_t t) { return dec[t].v["sg"]; }, [&](uint32_t t) { return pf[t].v["sg"]; }, 1);
  int same_set = 0, same_w = 0;
  double wdiff = 0;
  for (uint32_t t = 0; t < N; ++t) {
    std::vector<uint32_t> a(8), b(8);
    std::memcpy(a.data(), dec[t].v["ids"].data(), 32);
    std::memcpy(b.data(), pf[t].v["sel_id"].data(), 32);
    std::vector<uint32_t> sa = a, sb = b;
    std::sort(sa.begin(), sa.end());
    std::sort(sb.begin(), sb.end());
    same_set += sa == sb;
    same_w += a == b;
    if (a == b)
      for (int k = 0; k < 8; ++k) wdiff = std::max(wdiff, double(std::fabs(dec[t].v["wts"][k] - pf[t].v["sel_w"][k])));
  }
  std::printf("  top-8 expert SETS equal in %d of %u rows (same order: %d); max |routing weight diff| where equal %.2e\n", same_set, N, same_w, wdiff);
  // routed output: decode y = sum_s w_s down_s; prefill: the same from the pair rows (host combine in slot order)
  stat("routed experts output y", [&](uint32_t t) { return dec[t].v["y"]; },
       [&](uint32_t t) {
         std::vector<float> y(2048, 0.f);
         for (int s = 0; s < 8; ++s)
           for (int i = 0; i < 2048; ++i) y[i] = std::fma(pf[t].v["sel_w"][s], pf[t].v["out"][size_t(s) * 2048 + i], y[i]);
         return y;
       }, 2048);
  stat("shared expert output", [&](uint32_t t) { return dec[t].v["sh"]; }, [&](uint32_t t) {
         std::vector<float> o = pf[t].v["sh"];
         const float g = 1.0f / (1.0f + std::exp(-pf[t].v["sg"][0]));
         for (float& x : o) x *= g;
         return o;
       }, 2048);
  stat("residual after the block", [&](uint32_t t) { return dec[t].v["R_out"]; }, [&](uint32_t t) { return pf[t].v["R_out"]; }, 8192);
  std::printf("noise floor: decode against decode with a relative +-2^-23 noise on the block input\n");
  stat("hc x (float)", [&](uint32_t t) { return dec[t].v["x"]; }, [&](uint32_t t) { return dec2[t].v["x"]; }, 2048);
  stat("residual after the mixer", [&](uint32_t t) { return dec[t].v["R_mix"]; }, [&](uint32_t t) { return dec2[t].v["R_mix"]; }, 8192);
  stat("router logits", [&](uint32_t t) { return dec[t].v["logits"]; }, [&](uint32_t t) { return dec2[t].v["logits"]; }, 256);
  stat("routed experts output y", [&](uint32_t t) { return dec[t].v["y"]; }, [&](uint32_t t) { return dec2[t].v["y"]; }, 2048);
  stat("shared expert output", [&](uint32_t t) { return dec[t].v["sh"]; }, [&](uint32_t t) { return dec2[t].v["sh"]; }, 2048);
  stat("residual after the block", [&](uint32_t t) { return dec[t].v["R_out"]; }, [&](uint32_t t) { return dec2[t].v["R_out"]; }, 8192);
  return fails;
}

// ---- session: the Engine / Session API with prefix reuse (set_prompt twice, the second an extension of the first) --------------------------------
int run_session(const std::string& src, int n) {
  EngineOptions eo;
  eo.context = 8192;
  std::unique_ptr<Engine> eng = make_gpu_engine(eo);
  GpuCoreOptions go;   // only to tokenise: the tokenizer comes from the model file
  tok::Tokenizer tk = tok::Tokenizer::load(*[&]() { static gguf::File f = gguf::File::open(env_str("RUE_MODEL")); return &f; }());
  std::vector<int32_t> ids;
  {
    std::string all;
    size_t a = 5;
    while (a <= src.size()) {
      size_t b = src.find(',', a);
      if (b == std::string::npos) b = src.size();
      all += slurp(src.substr(a, b - a)) + "\n";
      a = b + 1;
    }
    ids = tk.encode(all, false);
  }
  const size_t n2 = static_cast<size_t>(n), n1 = n2 / 2;
  if (ids.size() < n2 + 1) fail("only %zu ids", ids.size());
  SamplingParams sp;
  auto gen = [&](Session& s, int k) {
    std::vector<int32_t> out;
    s.generate(sp, k, [&](std::span<const int32_t> t) { out.insert(out.end(), t.begin(), t.end()); return true; });
    return out;
  };
  int fails = 0;
  auto sess = eng->new_session();
  sess->set_prompt(std::span<const int32_t>(ids.data(), n1), false, {});
  std::printf("session: first prompt %zu tokens: prompt_ms %.1f (%.0f tok/s), cached %d\n", n1, sess->stats().prompt_ms, n1 / (sess->stats().prompt_ms / 1e3), sess->stats().cached_tokens);
  std::vector<int32_t> g1 = gen(*sess, 12);
  sess->set_prompt(std::span<const int32_t>(ids.data(), n2), true, {});
  const int cached = sess->stats().cached_tokens;
  std::printf("session: extended prompt %zu tokens with reuse: cached %d, prompt_ms %.1f\n", n2, cached, sess->stats().prompt_ms);
  std::vector<int32_t> g2 = gen(*sess, 24);
  auto fresh = eng->new_session();
  fresh->set_prompt(std::span<const int32_t>(ids.data(), n2), false, {});
  std::printf("session: the same prompt without reuse: cached %d, prompt_ms %.1f\n", fresh->stats().cached_tokens, fresh->stats().prompt_ms);
  std::vector<int32_t> g3 = gen(*fresh, 24);
  size_t same = 0;
  while (same < g2.size() && same < g3.size() && g2[same] == g3[same]) ++same;
  std::printf("session: greedy continuation after reuse vs after a fresh read: %zu of %zu tokens identical\n", same, g3.size());
  if (cached < static_cast<int>(n1) - 2 || same < 8) ++fails;
  return fails;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    std::string mode = "rows", src = "mixed512";
    int n = 64, gen = 64, stride = 32;
    uint32_t kv = 4096;
    double tol = 1e-3;
    bool inject = false;
    int block_arg = 2;
    std::string dump_file, vs_file, pos_list;
    bool use_pf = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("missing value after %s", a.c_str());
        return argv[++i];
      };
      if (a == "--mode") mode = val();
      else if (a == "--n") n = std::atoi(val().c_str());
      else if (a == "--gen") gen = std::atoi(val().c_str());
      else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(val().c_str()));
      else if (a == "--src") src = val();
      else if (a == "--stride") stride = std::atoi(val().c_str());
      else if (a == "--tol") tol = std::atof(val().c_str());
      else if (a == "--inject") inject = true;
      else if (a == "--block") block_arg = std::atoi(val().c_str());
      else if (a == "--pf") use_pf = true;
      else if (a == "--positions") pos_list = val();
      else if (a == "--dump") dump_file = val();
      else if (a == "--vs") vs_file = val();
      else fail("usage: rue-prefillparity [--mode rows|handover|chunks|oracle|kl] [--n N] [--gen G] [--kv CELLS] [--src mixed512|long2100|FILE] [--stride S] [--tol X]");
    }
    if (mode == "session") {
      const int f = run_session(src, n);
      std::printf("\n%s\n", f ? "RESULT: FAIL" : "RESULT: ok");
      return f ? 1 : 0;
    }
    g_strict = inject;
    GpuCoreOptions go;
    go.kv_cells = kv;
    go.parity = mode == "idxcheck";   // idxcheck reads decode workspace buffers after a step: one slot per buffer
    go.calibrate = true;
    GpuCore core(go);
    GpuPrefill* pfp = core.prefill_enabled() ? &core.prefill() : nullptr;   // RUE_PREFILL=off: no prefill object (decode-only checks)
    const std::vector<long> ids = load_ids(src, &core);
    auto feed_decode = [&](const std::vector<long>& v, size_t a, size_t b) {
      for (size_t i = a; i < b; ++i) core.step(static_cast<uint32_t>(v[i]), HeadMode::None);
    };
    auto logits_step = [&](long tok) {
      core.step(static_cast<uint32_t>(tok), HeadMode::Logits);
      return core.read_logits();
    };
    auto prefill_range = [&](const std::vector<long>& v, size_t a, size_t b) {
      std::vector<int32_t> t(v.begin(), v.end());
      const uint32_t r = pfp->feed(t, static_cast<uint32_t>(a), static_cast<uint32_t>(b));
      if (r != b) fail("prefill stopped at %u of %zu", r, b);
    };

    if (mode == "idxcheck") {
      // the indexer of the LAST attention layer (block 39) on real text at the given positions (--positions a,b,c; ascending, >= 2,100): the text is read by batched chunks up to P, then one decode step
      // at position P (the sparse plan). From that step: the scores (idx.score), the selection (idx.sel) and the roped indexer query (idx.q) of the layer, and its pooled keys from the sequence state.
      //   (1) the selection must equal the exact CPU top-512 of the card's OWN scores: ties to the lower block id, ascending ids (integer comparison, no tolerance)
      //   (2) the card's scores against a double-precision recomputation from idx.q and the pooled keys: tolerance of the idx_score kernel test (6e-6 x sum |terms| x 1/sqrt(128) + 1e-9)
      //   (3) the selection against the top-512 of the double-precision scores (blocks that differ sit at the 512th place within the tolerance: reported)
      std::vector<uint32_t> cps;
      for (size_t a = 0; a <= pos_list.size();) {
        size_t b = pos_list.find(',', a);
        if (b == std::string::npos) b = pos_list.size();
        if (b > a) cps.push_back(static_cast<uint32_t>(std::atol(pos_list.substr(a, b - a).c_str())));
        a = b + 1;
        if (b == pos_list.size()) break;
      }
      if (cps.empty()) fail("idxcheck: --positions a,b,c");
      if (cps.back() + 1 > ids.size()) fail("idxcheck: %zu ids, a checkpoint needs %u", ids.size(), cps.back() + 1);
      if (cps.back() + 8 > core.capacity()) fail("--kv must be at least %u", cps.back() + 8);
      std::vector<int32_t> t32(ids.begin(), ids.end());
      core.reset_state();
      uint32_t done = 0;
      const uint32_t nblocks = core.capacity() / 4;
      int bad = 0;
      for (uint32_t P : cps) {
        double t0 = now_s();
        if (P > done) done = pfp->feed(t32, done, P);
        core.step(static_cast<uint32_t>(ids[P]), HeadMode::None);
        done = P + 1;
        DecodeExec* ex = core.last_exec();
        const std::vector<float> score = to_floats(ex->ws->read("idx.score"));
        std::vector<uint8_t> selraw = ex->ws->read("idx.sel");
        const uint32_t* sel = reinterpret_cast<const uint32_t*>(selraw.data());
        const std::vector<float> iq = to_floats(ex->ws->read("idx.q"));
        const uint32_t nv = (P + 1) / 4;
        std::vector<uint16_t> pk(static_cast<size_t>(nv) * 128);
        core.seq().pooled_keys.download(pk.data(), pk.size() * 2, static_cast<size_t>(9) * nblocks * 128 * 2);
        // (1) exact select on the card's scores
        auto key = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); if (std::isnan(x)) return 0u; return (u & 0x80000000u) ? ~u : (u | 0x80000000u); };
        std::vector<uint32_t> idx(nv);
        for (uint32_t b = 0; b < nv; ++b) idx[b] = b;
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return key(score[a]) > key(score[b]); });
        idx.resize(std::min<uint32_t>(nv, 512));
        std::sort(idx.begin(), idx.end());
        uint32_t sel_diff = 0;
        for (uint32_t j = 0; j < 512; ++j) sel_diff += (j < idx.size() ? idx[j] : 0xFFFFFFFFu) != sel[j];
        // (2) the scores against double precision
        std::vector<double> ref(nv);
        uint32_t viol = 0;
        double worst = 0;
        for (uint32_t b = 0; b < nv; ++b) {
          double sum = 0, sabs = 0;
          for (int h = 0; h < 4; ++h) {
            double a = 0, aa = 0;
            for (int d = 0; d < 128; ++d) {
              const double x = double(iq[h * 128 + d]) * double(kernels::f16_to_f32(pk[static_cast<size_t>(b) * 128 + d]));
              a += x; aa += std::fabs(x);
            }
            sum += std::max(a, 0.0); sabs += aa;
          }
          ref[b] = sum * 0.08838834764831845;
          const double tol = 6e-6 * sabs * 0.08838834764831845 + 1e-9, err = std::fabs(double(score[b]) - ref[b]);
          worst = std::max(worst, err / tol);
          viol += err > tol;
        }
        // (3) the selection against the top-512 of the double-precision scores
        std::vector<uint32_t> id2(nv);
        for (uint32_t b = 0; b < nv; ++b) id2[b] = b;
        std::stable_sort(id2.begin(), id2.end(), [&](uint32_t a, uint32_t b) { return ref[a] > ref[b]; });
        id2.resize(std::min<uint32_t>(nv, 512));
        std::sort(id2.begin(), id2.end());
        uint32_t flips = 0;
        { size_t i = 0, j = 0; while (i < id2.size() && j < 512) { if (id2[i] == sel[j]) { ++i; ++j; } else if (id2[i] < sel[j]) { ++flips; ++i; } else ++j; } flips += static_cast<uint32_t>(id2.size() - i); }
        const bool ok = sel_diff == 0 && viol == 0;
        std::printf("idxcheck position %6u (%5u blocks, %s): select vs exact top-512 of the card's scores: %u of 512 differ; scores outside tolerance: %u of %u (worst %.2f of the tolerance); selection vs double-precision top-512: %u block(s) differ  [%.1f s]  %s\n",
                    P, nv, P >= 65536 ? "EPT 32" : "EPT 16", sel_diff, viol, nv, worst, flips, now_s() - t0, ok ? "ok" : "FAIL");
        bad += !ok;
      }
      g_fail += bad;
    } else if (mode == "decode") {
      // decode-only: N plain steps then a logits step (isolates decode-path faults from the prefill)
      const size_t N = static_cast<size_t>(n);
      const std::vector<long> ids2 = load_ids(src);
      core.reset_state();
      const double t0 = now_s();
      if (use_pf) {
        std::vector<int32_t> t(N);
        for (size_t i = 0; i < N; ++i) t[i] = static_cast<int32_t>(ids2[i % ids2.size()]);
        pfp->feed(t, 0, static_cast<uint32_t>(N));
      } else {
        for (size_t i = 0; i < N; ++i) core.step(static_cast<uint32_t>(ids2[i % ids2.size()]), HeadMode::None);
      }
      std::vector<float> l = logits_step(ids2[N % ids2.size()]);
      uint32_t cur = 0;
      for (int i = 0; i < gen; ++i) cur = core.step(cur ? cur : static_cast<uint32_t>(ids2[0]), HeadMode::Greedy).token;
      std::printf("%s: %zu tokens + a logits step + %d greedy steps in %.2f s, logit[0] %.4f, last token %u\n", use_pf ? "prefill" : "decode-only", N, gen, now_s() - t0, double(l[0]), cur);
    } else if (mode == "attnstat") {
      g_fail += run_attnstat(core, ids, n, 2048);
    } else if (mode == "diag") {
      g_fail += run_diag(core, ids, n, kv, block_arg);
    } else if (mode == "rows") {
      const size_t N = static_cast<size_t>(n);
      if (ids.size() < N) fail("only %zu ids", ids.size());
      std::printf("rows: %zu tokens of %s, prefill vs plain decode steps (parity executor: one command buffer per stage)\n", N, src.c_str());
      std::vector<std::vector<float>> dec(N * 40);
      core.reset_state();
      DecodeExec& pe = core.parity_exec(false, HeadMode::None, false);
      auto range = [&](const std::string& pre) {
        auto r = pe.dp->stage_range(pre);
        if (r.first < 0) fail("no stage with prefix '%s'", pre.c_str());
        return r;
      };
      auto run = [&](int first, int last) {
        core.submitter().submit(pe.ex->recorders(static_cast<size_t>(first), static_cast<size_t>(last)), 0);
        core.submitter().wait_poll(0);
      };
      double t0 = now_s();
      for (size_t p = 0; p < N; ++p) {
        core.write_step_row(static_cast<uint32_t>(ids[p]));
        core.set_position(pe, static_cast<uint32_t>(p));
        auto st = range("start.");
        run(st.first, st.second);
        for (int il = 0; il < 40; ++il) {
          auto r = range(strf("L%d.", il));
          run(r.first, r.second);
          dec[p * 40 + il] = to_floats(pe.ws->read(il == 0 ? "R" : "R2"));
          dec[p * 40 + il].resize(8192);
        }
        core.seq().pos = static_cast<uint32_t>(p + 1);
      }
      std::printf("  decode reference: %.1f s\n", now_s() - t0);
      Snap sd = snapshot(core, static_cast<uint32_t>(N));
      core.reset_state();
      std::vector<std::vector<float>> pfr(N * 40);
      pfp->block_hook = [&](uint32_t pos0, uint32_t T, int block, Workspace& ws) {
        if (block < 0) return;
        const char* nm = block == 0 ? "R" : "R2";
        std::vector<float> r = to_floats(ws.read(nm));
        for (uint32_t t = 0; t < T; ++t) pfr[(pos0 + t) * 40 + block].assign(r.begin() + size_t(t) * 8192, r.begin() + size_t(t + 1) * 8192);
        if (inject) {   // per-block-alone mode: the next block starts from the DECODE residual of every row (r keeps the prefill's own output, compared below)
          for (uint32_t t = 0; t < T; ++t) std::copy(dec[(pos0 + t) * 40 + block].begin(), dec[(pos0 + t) * 40 + block].end(), r.begin() + size_t(t) * 8192);
          ws.write(nm, r.data(), size_t(T) * 8192 * 4);
        }
      };
      t0 = now_s();
      prefill_range(ids, 0, N);
      std::printf("  prefill: %.1f s (hooked, one block per submit)\n", now_s() - t0);
      pfp->block_hook = nullptr;
      Snap sp = snapshot(core, static_cast<uint32_t>(N));
      std::printf("residual after every block, every row (rms-rel = ||prefill - decode|| / ||decode||, per block over the %zu rows):\n", N);
      if (inject) std::printf("  (--inject: every block starts from the decode residual of its rows: errors are per block ALONE)\n");
      std::printf("  block   median-rms   p90-rms    mean-rms   p99-rms   worst-rms  worst-max-rel  rows>1e-3  rows>1e-2\n");
      int bad_blocks = 0;
      for (int il = 0; il < 40; ++il) {
        std::vector<double> v;
        double worst_max = 0, sum = 0;
        int a3 = 0, a2 = 0;
        for (size_t p = 0; p < N; ++p) {
          Err e = compare(pfr[p * 40 + il].data(), dec[p * 40 + il].data(), 8192);
          v.push_back(e.rms_rel);
          worst_max = std::max(worst_max, e.max_rel);
          sum += e.rms_rel;
          a3 += e.rms_rel > 1e-3;
          a2 += e.rms_rel > 1e-2;
        }
        std::sort(v.begin(), v.end());
        std::printf("  %3d%c   %.3e   %.3e  %.3e  %.3e  %.3e  %.3e   %5d      %5d\n", il, core.model().find(strf("blk.%d.ssm_out.weight", il)) ? 'G' : 'A', v[v.size() / 2], v[size_t(v.size() * 0.9)], sum / N,
                    v[std::min(v.size() - 1, size_t(v.size() * 0.99))], v.back(), worst_max, a3, a2);
        if (v[v.size() / 2] > tol * 10) ++bad_blocks;
      }
      compare_snaps(sp, sd, "prefill vs decode", 1e-3);
      std::printf("blocks whose MEDIAN row error exceeds %.0e: %d\n", tol * 10, bad_blocks);
      if (bad_blocks) ++g_fail;
    } else if (mode == "handover") {
      const size_t N = static_cast<size_t>(n);
      if (ids.size() < N + 1) fail("only %zu ids", ids.size());
      std::printf("handover: prefill %zu tokens then %d greedy decode tokens, against decode-only (%s)\n", N, gen, src.c_str());
      auto run_path = [&](bool use_prefill, std::vector<float>& first_logits, std::vector<uint32_t>& stream) {
        core.reset_state();
        if (use_prefill) prefill_range(ids, 0, N);
        else feed_decode(ids, 0, N);
        first_logits = logits_step(ids[N]);
        uint32_t cur = static_cast<uint32_t>(ids[N]);
        // the first generated token = argmax of the logits just read; continue greedily from there
        size_t a = 0;
        for (size_t i = 1; i < first_logits.size(); ++i)
          if (first_logits[i] > first_logits[a]) a = i;
        stream.clear();
        stream.push_back(static_cast<uint32_t>(a));
        cur = static_cast<uint32_t>(a);
        for (int i = 1; i < gen; ++i) {
          cur = core.step(cur, HeadMode::Greedy).token;
          stream.push_back(cur);
        }
      };
      std::vector<float> la, lb;
      std::vector<uint32_t> sa, sb;
      run_path(false, la, sa);
      double t0 = now_s();
      run_path(true, lb, sb);
      (void)t0;
      LogitCmp c = compare_logits(la, lb);
      std::printf("  first decode step: top-1 %s (decode %ld, prefill %ld), KL(decode||prefill) %.3e, max|logit diff| %.4f, decode top1-top2 margin %.3f\n", c.top1 ? "equal" : "DIFFERENT", c.top_a, c.top_b, c.kl, c.max_diff, c.margin);
      size_t dv = 0;
      while (dv < sa.size() && sa[dv] == sb[dv]) ++dv;
      std::printf("  token streams: %zu of %d identical%s\n", dv, gen, dv == sa.size() ? " (identical)" : "");
      if (dv < sa.size()) {
        // margin at the divergence in the decode-only run
        core.reset_state();
        feed_decode(ids, 0, N);
        std::vector<float> l = logits_step(ids[N]);
        for (size_t i = 1; i <= dv && i < sa.size(); ++i) {
          if (i > dv) break;
          l = logits_step(sa[i - 1]);
        }
        if (dv == 0) l = la;
        std::vector<float> top = l;
        std::sort(top.begin(), top.end(), std::greater<float>());
        std::printf("  first difference at generated token %zu: decode %u, prefill %u; decode-run logit margin top1-top2 there %.3f\n", dv, sa[dv], sb[dv], double(top[0] - top[1]));
        // the same position in the batched-read run (its own stream up to dv, which equals the decode stream there): both runs' logits of the two competing tokens
        core.reset_state();
        prefill_range(ids, 0, N);
        std::vector<float> lp = logits_step(ids[N]);
        for (size_t i = 1; i <= dv && i < sb.size(); ++i) lp = logits_step(sb[i - 1]);
        std::printf("  at that position: decode run logit(decode token) - logit(prefill token) = %.3f; prefill run logit(prefill token) - logit(decode token) = %.3f; max |logit difference| between the two runs %.3f\n",
                    double(l[sa[dv]]) - double(l[sb[dv]]), double(lp[sb[dv]]) - double(lp[sa[dv]]), compare_logits(l, lp).max_diff);
      }
      if (c.kl > 0.05) ++g_fail;
    } else if (mode == "chunks") {
      const std::vector<long> ids2 = src == "mixed512" ? load_ids("long2100") : ids;
      const size_t N = std::min<size_t>(ids2.size() - 1, size_t(n > 64 ? n : 2099));
      std::printf("chunks: %s, %zu tokens prefilled then a logits step on token %zu\n", src == "mixed512" ? "long2100" : src.c_str(), N, N);
      struct Res { std::string name; std::vector<float> lg; Snap snap; };
      std::vector<Res> res;
      auto fin = [&](const char* name) {
        Res r;
        r.name = name;
        r.snap = snapshot(core, static_cast<uint32_t>(N));
        r.lg = logits_step(ids2[N]);
        res.push_back(std::move(r));
      };
      core.reset_state();
      feed_decode(ids2, 0, N);
      fin("decode-only");
      auto variant = [&](const char* name, std::vector<size_t> cuts) {
        core.reset_state();
        size_t a = 0;
        for (size_t c : cuts) {
          prefill_range(ids2, a, c);
          a = c;
        }
        prefill_range(ids2, a, N);
        fin(name);
      };
      variant("one feed (chunks of the capacity)", {});
      variant("two halves", {N / 2});
      variant("N-37 + a 37-token tail", {N - 37});
      variant("prefix reused (1,500 tokens, or N/3 of a shorter prompt), then the rest", {N >= 1600 ? size_t(1500) : N / 3});   // a cut of its own: not the one of "two halves"
      variant("37 + middle + 14", {37, N - 14});
      for (size_t i = 1; i < res.size(); ++i) {
        LogitCmp c = compare_logits(res[0].lg, res[i].lg);
        std::printf("\n[%s] vs decode-only: last-row logits top-1 %s (%ld/%ld), KL %.3e, max|logit diff| %.4f\n", res[i].name.c_str(), c.top1 ? "equal" : "DIFFERENT", c.top_a, c.top_b, c.kl, c.max_diff);
        compare_snaps(res[i].snap, res[0].snap, "vs decode-only", 2e-3);
        if (i >= 2) {
          LogitCmp d = compare_logits(res[1].lg, res[i].lg);
          std::printf("  vs the one feed (printed, not judged): top-1 %s, KL %.3e, max|logit diff| %.4f\n", d.top1 ? "equal" : "DIFFERENT", d.kl, d.max_diff);
          compare_snaps(res[i].snap, res[1].snap, "vs the one feed (not judged)", 1e-4);
        }
        if (c.kl > 0.05) ++g_fail;
      }
    } else if (mode == "bench") {
      // prefill speed without the server: N tokens (the id file cycled when N exceeds it), `--reps` repetitions from the empty sequence; RUE_PREFILL_PROFILE=1 prints the stage-group table
      const size_t N = static_cast<size_t>(n);
      if (N + 8 > core.capacity()) fail("--kv must be at least %zu", N + 8);
      std::vector<long> v(N);
      for (size_t i = 0; i < N; ++i) v[i] = ids[i % ids.size()];
      std::vector<int32_t> t(v.begin(), v.end());
      for (int rep = 0; rep < std::max(gen, 1); ++rep) {
        core.reset_state();
        const double t0 = now_s();
        pfp->feed(t, 0, static_cast<uint32_t>(N));
        const double dt = now_s() - t0;
        const PrefillStats& st = pfp->stats();
        std::printf("bench rep %d: %zu tokens in %.1f ms = %.0f tok/s  (%u chunks; gpu wait %.1f ms, blocked on gather %.2f ms, plan+record %.1f ms)\n", rep, N, dt * 1e3, N / dt, st.chunks, st.gpu_s * 1e3,
                    st.host_wait_s * 1e3, st.build_s * 1e3);
      }
      for (const GpuPrefill::Tap& tp : pfp->taps()) {   // drafter inputs kept after the last chunk (RUE_PREFILL_TAPS=1): finite and non-trivial?
        std::vector<float> f = to_floats(pfp->workspace().read(tp.name == "R" ? "R2" : tp.name));
        const size_t per = tp.name == "R" ? 8192 : 2048;
        double ss = 0;
        size_t bad = 0;
        const size_t last = size_t(tp.rows - 1) * per;
        for (size_t i = 0; i < per; ++i) { ss += double(f[last + i]) * f[last + i]; bad += !std::isfinite(f[last + i]); }
        std::printf("tap %-8s %u rows x %zu floats at 0x%llx: last row rms %.4f, non-finite %zu\n", tp.name.c_str(), tp.rows, per, (unsigned long long)tp.address, std::sqrt(ss / per), bad);
      }
    } else if (mode == "oracle" || mode == "kl") {
      const std::string root = env_str("RUE_ORACLE");
      struct Set { std::string label; std::vector<long> feed; std::vector<Top64> rows; long first; };
      std::vector<Set> sets;
      sets.push_back({"mixed512", parse_ints(slurp(root + "/logits/mixed512/ids.json")), read_top64(root + "/logits/mixed512/top64.tsv"), 0});
      for (const char* g : {"code", "think"}) {
        std::string js = slurp(strf("%s/gen/%s/gen.json", root.c_str(), g));
        std::vector<long> prompt = json_array(js, "prompt_ids"), genv = json_array(js, "generated_ids");
        std::vector<long> f = prompt;
        f.insert(f.end(), genv.begin(), genv.end());
        sets.push_back({strf("gen/%s", g), f, read_top64(strf("%s/gen/%s/top64.tsv", root.c_str(), g)), static_cast<long>(prompt.size()) - 1});
      }
      for (const Set& s : sets) {
        // positions: every `stride`-th row of the oracle (teacher forced)
        std::vector<long> pos;
        for (size_t r = 0; r < s.rows.size(); r += static_cast<size_t>(stride)) pos.push_back(s.first + static_cast<long>(r));
        if (s.feed.size() > 0 && pos.back() != s.first + static_cast<long>(s.rows.size()) - 1 && s.first + static_cast<long>(s.rows.size()) - 1 < static_cast<long>(s.feed.size())) pos.push_back(s.first + static_cast<long>(s.rows.size()) - 1);
        int np = 0, okp = 0, okd = 0, agree = 0;
        double klp = 0, kld = 0, klpd = 0;
        // decode-only baseline at the same positions: one pass
        std::vector<std::vector<float>> dec_lg;
        core.reset_state();
        {
          size_t pi = 0;
          for (size_t p = 0; p < s.feed.size() && pi < pos.size(); ++p) {
            if (static_cast<long>(p) == pos[pi]) {
              dec_lg.push_back(logits_step(s.feed[p]));
              ++pi;
            } else {
              core.step(static_cast<uint32_t>(s.feed[p]), HeadMode::None);
            }
          }
        }
        if (!dump_file.empty() || !vs_file.empty()) {   // decode-only logits of this set to / against a file: the band between two valid decode evaluations (RUE_ROUTER=f32 in the second run)
          std::string raw;
          for (auto& l : dec_lg) raw.append(reinterpret_cast<const char*>(l.data()), l.size() * 4);
          const std::string fn = (dump_file.empty() ? vs_file : dump_file) + "." + (s.label.find('/') == std::string::npos ? s.label : s.label.substr(s.label.find('/') + 1));
          if (!dump_file.empty()) {
            FILE* f = std::fopen(fn.c_str(), "wb");
            if (f) { std::fwrite(raw.data(), 1, raw.size(), f); std::fclose(f); }
          } else {
            const std::string old = slurp(fn);
            double kls = 0; int eq = 0;
            for (size_t k = 0; k < dec_lg.size() && (k + 1) * dec_lg[k].size() * 4 <= old.size(); ++k) {
              std::vector<float> o(dec_lg[k].size());
              std::memcpy(o.data(), old.data() + k * o.size() * 4, o.size() * 4);
              LogitCmp c = compare_logits(o, dec_lg[k]);
              kls += c.kl; eq += c.top1;
            }
            std::printf("%-10s decode (this run) against decode (file): top-1 equal %d/%zu, mean KL %.4e\n", s.label.c_str(), eq, dec_lg.size(), kls / std::max<size_t>(dec_lg.size(), 1));
          }
          continue;
        }
        for (size_t k = 0; k < pos.size(); ++k) {
          const long p = pos[k];
          core.reset_state();
          prefill_range(s.feed, 0, static_cast<size_t>(p));
          std::vector<float> lg = logits_step(s.feed[static_cast<size_t>(p)]);
          const Top64& row = s.rows[static_cast<size_t>(p - s.first)];
          OracleCmp cp = compare_oracle(lg, row), cd = compare_oracle(dec_lg[k], row);
          LogitCmp pd = compare_logits(dec_lg[k], lg);
          ++np;
          okp += cp.top1;
          okd += cd.top1;
          klp += cp.kl;
          kld += cd.kl;
          klpd += pd.kl;
          agree += pd.top1;
        }
        std::printf("%-10s %2d sampled positions: prefill top-1 vs oracle %d/%d, mean KL %.4f | decode-only %d/%d, KL %.4f | prefill vs decode logits: top-1 equal %d/%d, mean KL %.4e\n", s.label.c_str(), np, okp, np,
                    klp / np, okd, np, kld / np, agree, np, klpd / np);
        // criterion: not worse than plain decode on the SAME positions (the sample is arbitrary: decode itself is 0.05 - 0.08 on it): KL within +0.03 and at most one top-1 miss more
        if (klp / np > kld / np + 0.03 || okp + 1 < okd) ++g_fail;
      }
    } else {
      fail("unknown mode %s", mode.c_str());
    }
    std::printf("\n%s\n", g_fail ? "RESULT: FAIL" : "RESULT: ok");
    return g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-prefillparity: %s\n", e.what());
    return 2;
  }
}
