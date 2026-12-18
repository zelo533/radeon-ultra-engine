// act32_pack: float vectors [COLS][N] -> act32 on the GPU (glsl/act32_pack.comp, built on act32_block() of glsl/include/act32.glsl).
//
// Checks (all in p.validate, with the act32.hpp contract):
//   * every block is a valid act32 encoding of its input (act32_valid) with the POLICY of act32.glsl: all-zero, +-Inf-containing and
//     tiny (maxabs < 2^-118) blocks must be the exact zero block; a NaN input element must give q = 0;
//   * row-exactness: the output words of column c (q, d, s) are recorded per (data kind, N, c) and must be identical in every
//     variant and every COLS of the same process (column c holds the same input whatever COLS is);
//   * the GPU result is compared with the CPU act32_quantize on all blocks the CPU handles per its own contract (finite, no NaN,
//     maxabs >= 2^-118): the fractions of identical q bytes, d words and s words are printed at exit (stderr, "act32_pack stats"),
//     together with an FNV digest of every output word produced (two runs of the same command must print the same digest).
// Data kinds: random, ties (exact half steps), sparse (zero blocks, a single non-zero), extreme (denormals, the 2^-118 boundary,
// huge, all-negative, huge next to tiny), nonfinite (NaN / Inf), adversarial (all block types mixed), real (oracle activations,
// only when RUE_ORACLE is set).
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <tuple>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t x, oq, od, os;
  uint32_t n, pad;
};

const float kMinMaxabs = 0x1p-118f;   // 2^-118

float bits_f(uint32_t b) {
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
uint32_t f_bits(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return b;
}
float next_up(float f) { return std::nextafter(f, INFINITY); }
float next_down(float f) { return std::nextafter(f, -INFINITY); }

enum BlockType { kNormal, kTies, kZero, kSingle, kDenormal, kBoundary, kHuge, kNegative, kTiny, kHugeTiny, kInf, kNan, kNanOnly, kInfNan, kNTypes };

void make_block(BlockType t, Rng& r, float* x) {
  auto sign = [&] { return (r.u32() & 1) ? -1.0f : 1.0f; };
  auto pow10 = [&](double lo, double hi) { return static_cast<float>(std::pow(10.0, r.uniform(lo, hi))); };
  switch (t) {
    case kNormal: {
      const float sc = pow10(-3, 3);
      for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(r.normal()) * sc;
      break;
    }
    case kTies: {   // maxabs = 127 * 2^e, so inv = 2^-e exact and v * inv is exactly k + 0.5 (or one ulp beside it)
      const int e = r.range(-30, 30);
      const float u = std::ldexp(1.0f, e);
      for (int i = 0; i < 32; ++i) {
        const int k = r.range(0, 126);
        float v = (static_cast<float>(k) + 0.5f) * u;
        const uint32_t w = r.below(4);
        if (w == 0) v = next_up(v);
        else if (w == 1) v = next_down(v);
        x[i] = sign() * v;
      }
      x[r.below(32)] = sign() * 127.0f * u;
      break;
    }
    case kZero:
      for (int i = 0; i < 32; ++i) x[i] = (r.u32() & 1) ? 0.0f : -0.0f;
      break;
    case kSingle: {
      for (int i = 0; i < 32; ++i) x[i] = 0.0f;
      x[r.below(32)] = sign() * pow10(-8, 8);
      break;
    }
    case kDenormal:   // below 2^-126 everywhere: maxabs < 2^-118, zero block by policy
      for (int i = 0; i < 32; ++i) x[i] = sign() * bits_f(r.below(0x00800000u));
      break;
    case kBoundary: {   // maxabs just below, at and just above 2^-118
      const float base = (r.below(3) == 0) ? kMinMaxabs : (r.below(2) ? next_down(kMinMaxabs) : next_up(kMinMaxabs));
      for (int i = 0; i < 32; ++i) x[i] = sign() * base * static_cast<float>(r.uniform(0.0, 1.0));
      x[r.below(32)] = sign() * base;
      break;
    }
    case kHuge: {
      const float top = (r.below(4) == 0) ? 3.4028234663852886e38f : std::ldexp(static_cast<float>(r.uniform(1.0, 2.0)), r.range(90, 127));
      for (int i = 0; i < 32; ++i) x[i] = sign() * top * static_cast<float>(r.uniform(0.0, 1.0));
      x[r.below(32)] = sign() * top;
      break;
    }
    case kNegative: {
      const float sc = pow10(-4, 4);
      for (int i = 0; i < 32; ++i) x[i] = -std::fabs(static_cast<float>(r.normal())) * sc;
      break;
    }
    case kTiny: {
      const float sc = pow10(-34, -21);
      for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(r.normal()) * sc;
      break;
    }
    case kHugeTiny:
      for (int i = 0; i < 32; ++i) x[i] = sign() * pow10(-38, -30);
      x[r.below(32)] = sign() * pow10(28, 38);
      break;
    case kInf: {
      for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(r.normal());
      x[r.below(32)] = (r.u32() & 1) ? INFINITY : -INFINITY;
      break;
    }
    case kNan: {   // a finite block with NaN elements: the NaNs quantise to 0, the rest as if the NaNs were absent
      for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(r.normal()) * 3.0f;
      const uint32_t cnt = 1 + r.below(3);
      for (uint32_t j = 0; j < cnt; ++j) x[r.below(32)] = (r.u32() & 1) ? NAN : -NAN;
      break;
    }
    case kNanOnly:
      for (int i = 0; i < 32; ++i) x[i] = NAN;
      break;
    case kInfNan:
      for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(r.normal());
      x[r.below(32)] = NAN;
      x[r.below(32)] = (r.u32() & 1) ? INFINITY : -INFINITY;
      break;
    default:
      break;
  }
}

std::vector<BlockType> types_of(const std::string& kind) {
  if (kind == "random") return {kNormal};
  if (kind == "ties") return {kTies};
  if (kind == "sparse") return {kZero, kSingle};
  if (kind == "extreme") return {kDenormal, kBoundary, kHuge, kNegative, kTiny, kHugeTiny};
  if (kind == "nonfinite") return {kInf, kNan, kNanOnly, kInfNan};
  std::vector<BlockType> all;   // adversarial
  for (int i = 0; i < kNTypes; ++i) all.push_back(static_cast<BlockType>(i));
  return all;
}

uint64_t hash_str(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

// Real activations of the oracle dumps (f32 nodes whose length is a multiple of 32), concatenated; empty when RUE_ORACLE is unset.
const std::vector<float>& real_pool() {
  static std::vector<float> pool;
  static bool done = false;
  if (done) return pool;
  done = true;
  if (oracle_root().empty()) return pool;
  try {
    OracleSet set(oracle_root() + "/acts/short24");
    static const char* prefixes[] = {"hc_mixed", "final_output", "l_last", "attn_output", "hc_norm", "ffn_moe_swiglu", "result_norm"};
    for (const OracleNode& nd : set.nodes()) {
      if (!nd.has_data() || nd.dtype != "f32" || nd.n_elements() % 32 != 0 || nd.n_elements() < 256 || nd.n_elements() > 16384) continue;
      bool want = false;
      for (const char* p : prefixes) want = want || nd.name.rfind(p, 0) == 0;
      if (!want || (nd.pos != 0 && nd.pos != 7 && nd.pos != 23)) continue;
      std::vector<float> v = set.load_f32(nd);
      pool.insert(pool.end(), v.begin(), v.end());
      if (pool.size() > (1u << 22)) break;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "act32_pack: oracle activations not available: %s\n", e.what());
    pool.clear();
  }
  return pool;
}

// The input of column `c` (n floats), a pure function of (kind, n, c): independent of COLS and of the variant.
std::vector<float> make_column(const std::string& kind, uint32_t n, uint32_t c) {
  std::vector<float> x(n);
  if (kind == "real") {
    const std::vector<float>& pool = real_pool();
    const size_t off = (static_cast<size_t>(c) * 7919u * 32u) % pool.size();
    for (uint32_t i = 0; i < n; ++i) x[i] = pool[(off + i) % pool.size()];
    return x;
  }
  Rng rng(hash_str(kind) ^ (0x9E3779B97F4A7C15ull * (n + 1)) ^ (0xC2B2AE3D27D4EB4Full * (c + 1)));
  const std::vector<BlockType> types = types_of(kind);
  for (uint32_t b = 0; b < n / 32; ++b) make_block(types[rng.below(static_cast<uint32_t>(types.size()))], rng, x.data() + 32 * b);
  return x;
}

// ---- validation and statistics (process wide) -------------------------------------------------------------------------
struct Stats {
  uint64_t blocks = 0, policy_blocks = 0, nan_blocks = 0;
  uint64_t q_total = 0, q_same = 0, d_total = 0, d_same = 0, s_total = 0, s_same = 0, blocks_same = 0, blocks_cmp = 0;
  uint64_t digest = 1469598103934665603ull;
  uint64_t outputs = 0, d_mismatch_printed = 0, q_mismatch_printed = 0;
  std::map<std::tuple<std::string, uint32_t, uint32_t>, uint64_t> column_hash;   // (kind, n, column) -> hash of its output words
  std::map<std::string, std::array<uint64_t, 4>> per_kind;   // kind -> {q total, q same, d total, d same}
  ~Stats() {
    if (!outputs) return;
    auto pct = [](uint64_t a, uint64_t b) { return b ? 100.0 * static_cast<double>(a) / static_cast<double>(b) : 0.0; };
    std::fprintf(stderr,
                 "act32_pack stats: %llu outputs, %llu blocks (%llu by policy zero, %llu with NaN); vs CPU act32_quantize on %llu comparable blocks: "
                 "q bytes identical %.6f %% (%llu / %llu), d words %.6f %% (%llu / %llu), s words %.6f %%, whole blocks identical %.6f %%; "
                 "column cross-check entries %zu; digest %016llx\n",
                 (unsigned long long)outputs, (unsigned long long)blocks, (unsigned long long)policy_blocks, (unsigned long long)nan_blocks,
                 (unsigned long long)blocks_cmp, pct(q_same, q_total), (unsigned long long)q_same, (unsigned long long)q_total,
                 pct(d_same, d_total), (unsigned long long)d_same, (unsigned long long)d_total, pct(s_same, s_total), pct(blocks_same, blocks_cmp),
                 column_hash.size(), (unsigned long long)digest);
    for (auto& kv : per_kind)
      std::fprintf(stderr, "  kind %-10s q %.6f %% of %llu, d %.6f %% of %llu\n", kv.first.c_str(), pct(kv.second[1], kv.second[0]),
                   (unsigned long long)kv.second[0], pct(kv.second[3], kv.second[2]), (unsigned long long)kv.second[2]);
  }
};
Stats& stats() {
  static Stats s;
  return s;
}

void fnv(uint64_t& h, const void* p, size_t n) {
  const unsigned char* c = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ c[i]) * 1099511628211ull;
}

std::string validate_act32(const std::string& kind, uint32_t n, uint32_t cols, const Blobs& host, const Blobs& got) {
  const float* x = reinterpret_cast<const float*>(host[0].data());
  const int8_t* q = reinterpret_cast<const int8_t*>(got[1].data());
  const float* d = reinterpret_cast<const float*>(got[2].data());
  const int32_t* s = reinterpret_cast<const int32_t*>(got[3].data());
  Stats& st = stats();
  st.outputs++;
  fnv(st.digest, got[1].data(), got[1].size());
  fnv(st.digest, got[2].data(), got[2].size());
  fnv(st.digest, got[3].data(), got[3].size());
  const size_t total = static_cast<size_t>(n) * cols;
  for (size_t b = 0; b < total / 32; ++b) {
    const float* xb = x + 32 * b;
    const int8_t* qb = q + 32 * b;
    double m = 0;
    bool inf = false, nan = false;
    for (int i = 0; i < 32; ++i) {
      if (std::isnan(xb[i])) nan = true;
      else if (std::isinf(xb[i])) inf = true;
      else m = std::fmax(m, std::fabs(static_cast<double>(xb[i])));
    }
    st.blocks++;
    const bool policy = inf || m < static_cast<double>(kMinMaxabs);
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += qb[i];
    if (s[2 * b] != s0 || s[2 * b + 1] != s1) return strf("block %zu: stored sums (%d, %d) do not match q (%d, %d)", b, s[2 * b], s[2 * b + 1], s0, s1);
    if (policy) {
      st.policy_blocks++;
      if (d[b] != 0.0f || s0 != 0 || s1 != 0) return strf("block %zu: policy zero block expected (m = %g, inf = %d), d = %g s = (%d, %d)", b, m, inf, d[b], s0, s1);
      for (int i = 0; i < 32; ++i)
        if (qb[i] != 0) return strf("block %zu element %d: policy zero block expected, q = %d", b, i, qb[i]);
      continue;
    }
    if (nan) {
      st.nan_blocks++;
      for (int i = 0; i < 32; ++i)
        if (std::isnan(xb[i]) && qb[i] != 0) return strf("block %zu element %d: NaN input must give q = 0, got %d", b, i, qb[i]);
    }
    // act32_valid on the finite part: NaN elements compare as "no error" in it, so it can be applied to the block as is
    std::string why;
    if (!act32_valid(xb, 32, qb, d + b, s + 2 * b, &why)) {
      std::string dump = strf("block %zu (nan=%d m=%.9g d=%.9g): %s | x/q:", b, nan, m, d[b], why.c_str());
      for (int i = 0; i < 32; ++i) dump += strf(" %.9g/%d", xb[i], qb[i]);
      return dump;
    }
    if (!nan) {   // statistics against the CPU reference quantiser
      Act32 cpu = act32_quantize(xb, 32);
      uint64_t same = 0;
      for (int i = 0; i < 32; ++i) same += cpu.q[i] == qb[i];
      const bool dsame = f_bits(cpu.d[0]) == f_bits(d[b]);
      const bool ssame = cpu.s[0] == s[2 * b] && cpu.s[1] == s[2 * b + 1];
      if (!dsame && st.d_mismatch_printed < 12) {
        st.d_mismatch_printed++;
        std::fprintf(stderr, "d differs from CPU: kind %s maxabs %.9g (bits %08x) cpu d %.9g (%08x) gpu d %.9g (%08x)\n", kind.c_str(), m, f_bits(static_cast<float>(m)),
                     cpu.d[0], f_bits(cpu.d[0]), d[b], f_bits(d[b]));
      }
      if (same != 32 && st.q_mismatch_printed < 12) {
        for (int i = 0; i < 32; ++i)
          if (cpu.q[i] != qb[i] && st.q_mismatch_printed++ < 12) {
            const float inv = 127.0f / static_cast<float>(m);
            std::fprintf(stderr, "q differs from CPU: kind %s x %.9g (%08x) maxabs %.9g (%08x) inv %.9g (%08x) x*inv %.9g (%08x) exact t %.12g cpu q %d gpu q %d\n", kind.c_str(),
                         xb[i], f_bits(xb[i]), m, f_bits(static_cast<float>(m)), inv, f_bits(inv), xb[i] * inv, f_bits(xb[i] * inv),
                         static_cast<double>(xb[i]) * 127.0 / m, cpu.q[i], qb[i]);
          }
      }
      st.q_total += 32;
      st.q_same += same;
      st.d_total += 1;
      st.d_same += dsame;
      st.s_total += 2;
      st.s_same += ssame ? 2 : (cpu.s[0] == s[2 * b] || cpu.s[1] == s[2 * b + 1] ? 1 : 0);
      st.blocks_cmp++;
      st.blocks_same += same == 32 && dsame;
      auto& pk = st.per_kind[kind];
      pk[0] += 32;
      pk[1] += same;
      pk[2] += 1;
      pk[3] += dsame;
    }
  }
  // row-exactness: the words of column c are the same in every variant (every COLS) of this process
  for (uint32_t c = 0; c < cols; ++c) {
    uint64_t h = 1469598103934665603ull;
    const size_t nb = n / 32;
    fnv(h, q + static_cast<size_t>(c) * n, n);
    fnv(h, d + c * nb, nb * 4);
    fnv(h, s + c * (n / 16), (n / 16) * 4);
    auto key = std::make_tuple(kind, n, c);
    auto it = st.column_hash.find(key);
    if (it == st.column_hash.end()) st.column_hash[key] = h;
    else if (it->second != h) return strf("row-exactness: column %u of kind %s n %u differs from an earlier run with another variant / COLS", c, kind.c_str(), n);
  }
  return "";
}
}  // namespace

RUE_KERNEL(act32_pack) {
  k.doc = "float vector(s) [COLS][N] -> act32 (q int8, d float per 32, s int32 per 16), built on act32_block(); validated, row-exact across COLS";
  k.spec_axis("wg", 0, {64, 128, 256, 512}, 128);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("path", 2, {0, 1}, 0);   // 0 = values in registers, 1 = through shared memory first
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params&) { return v.get("wg") % v.get("wave") == 0; };
  k.kinds = {"random", "ties", "sparse", "extreme", "nonfinite", "adversarial"};
  if (!env_str("RUE_ORACLE").empty()) k.kinds.push_back("real");
  k.parity_shapes = {Params{{"n", 32}}, Params{{"n", 64}}, Params{{"n", 96}}, Params{{"n", 224}}, Params{{"n", 2048}}, Params{{"n", 8192 + 64}}};
  k.bench_shapes = {Params{{"n", 2048}}, Params{{"n", 4096}}, Params{{"n", 8192}}, Params{{"n", 512}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n"), cols = c.variant.u32("cols"), wg = c.variant.u32("wg");
    const size_t total = static_cast<size_t>(n) * cols;
    Problem p;
    BufferSpec x;
    x.name = "x";
    x.role = Role::Input;
    x.bytes = total * 4;
    x.init.resize(x.bytes);
    for (uint32_t col = 0; col < cols; ++col) {
      std::vector<float> v = make_column(c.kind, n, col);
      std::memcpy(x.init.data() + static_cast<size_t>(col) * n * 4, v.data(), n * 4);
    }
    p.bufs.push_back(std::move(x));
    BufferSpec oq, od, os;
    oq.name = "q";
    oq.role = Role::Output;
    oq.bytes = total;
    od.name = "d";
    od.role = Role::Output;
    od.bytes = total / 32 * 4;
    os.name = "s";
    os.role = Role::Output;
    os.bytes = total / 16 * 4;
    p.bufs.push_back(std::move(oq));
    p.bufs.push_back(std::move(od));
    p.bufs.push_back(std::move(os));
    const uint32_t groups = static_cast<uint32_t>((total + wg - 1) / wg);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], a[2], a[3], n, 0}, groups)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};   // nothing to compare byte for byte: p.validate decides
    const std::string kind = c.kind;
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) { return validate_act32(kind, n, cols, host, got); };
    p.note = strf("%u column(s) of %u", cols, n);
    return p;
  };
}
