// nc_hostmoe: host expert kernels (scalar form + ISA dispatch) and the worker pool. See nc_hostmoe.hpp.
// Compiled with -ffp-contract=off: every float step is the one written (std::fma where the card fuses).
#include "nc/nc_hostmoe.hpp"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "common/common.hpp"
#include "kernels/defs/nc_host.hpp"
#include "quant/quant.hpp"
#include "quant/tables.hpp"

namespace rue::nc::hostmoe {

namespace detail {
void up_rows_avx512(int t, const uint8_t* up, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid);
void down_rows_avx512(int t, const uint8_t* down, const Hidden& hid, uint32_t r0, uint32_t r1, float* y);
}  // namespace detail

uint32_t tile_bytes(int t) { return t == 0 ? 544u : t == 1 ? 440u : t == 2 ? 328u : 264u; }

const char* type_name(int t) { return t == 0 ? "MXFP4" : t == 1 ? "IQ3_S" : t == 2 ? "IQ2_S" : t == 3 ? "IQ2_XXS" : "?"; }

int type_from_name(const std::string& s0) {
  std::string s;
  for (char c : s0) s += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (s == "0" || s == "mxfp4") return 0;
  if (s == "1" || s == "iq3_s" || s == "iq3s") return 1;
  if (s == "2" || s == "iq2_s" || s == "iq2s") return 2;
  if (s == "3" || s == "iq2_xxs" || s == "iq2xxs") return 3;
  return -1;
}

bool avx512_available() {
#if defined(__x86_64__) && defined(RUE_NC_HOSTMOE_AVX512)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("f16c") &&
         __builtin_cpu_supports("fma") && __builtin_cpu_supports("bmi2");
#else
  return false;
#endif
}

Isa best_isa() {
  const std::string e = env_str("RUE_M5N_HOST_ISA");
  if (e == "scalar") return Isa::Scalar;
  if (e == "avx512") {
    if (!avx512_available()) fail("RUE_M5N_HOST_ISA=avx512: this CPU (or this build) has no AVX-512 VNNI");
    return Isa::Avx512;
  }
  if (!e.empty()) fail("RUE_M5N_HOST_ISA=%s: expected scalar or avx512", e.c_str());
  return avx512_available() ? Isa::Avx512 : Isa::Scalar;
}

const char* isa_name(Isa isa) { return isa == Isa::Avx512 ? "avx512" : "scalar"; }

void prep_latent(const int8_t* aq, const float* ad, LatentPrep& lp) {
  for (int ph = 0; ph < 3; ++ph)
    for (int l = 0; l < 32; ++l) {
      const int kb = (8 * ph + l) % 24;
      std::memcpy(lp.q[ph] + 32 * l, aq + 32 * kb, 32);
      lp.d[ph][l] = ad[kb];
    }
}

// ---- scalar form -----------------------------------------------------------------------------------------------------------
namespace {

namespace qt = rue::quant::tables;
namespace nh = rue::kernels::nc;

// One tile decoded: signed weights (without the integer multiplier), multiplier per half block, block scale.
struct TileInts {
  int8_t w[32][32];
  int32_t mult[32][2];
  uint8_t e[32];     // MXFP4: scale = ldexp(act_d, e - 128)
  float ds[32];      // IQ: scale = ds * act_d
};

void decode_tile(int t, const uint8_t* tile, TileInts& ti) {
  static constexpr int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
  auto half_at = [](const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return quant::f16_to_f32(h); };
  for (int l = 0; l < 32; ++l) {
    if (t == 0) {
      for (int j = 0; j < 16; ++j) {
        ti.w[l][j] = kv[tile[16 * l + j] & 15];
        ti.w[l][j + 16] = kv[tile[16 * l + j] >> 4];
      }
      ti.mult[l][0] = ti.mult[l][1] = 1;
      ti.e[l] = tile[512 + l];
      continue;
    }
    if (t == 1) {   // IQ3_S
      const uint8_t* qs = tile + 8 * l;
      const uint32_t sg = ld32(tile + 256 + 4 * l), qh = tile[392 + l];
      for (int i = 0; i < 8; ++i) {
        const uint32_t g = qt::iq3s_grid[qs[i] | (((qh >> i) & 1u) << 8)];
        for (int j = 0; j < 4; ++j) {
          const int k = 4 * i + j;
          const int m = static_cast<int>((g >> (8 * j)) & 255u);
          ti.w[l][k] = static_cast<int8_t>(((sg >> k) & 1u) ? -m : m);
        }
      }
      const uint32_t n = (tile[424 + (l >> 3) * 4 + ((l & 7) >> 1)] >> (4 * (l & 1))) & 15u;
      ti.mult[l][0] = ti.mult[l][1] = static_cast<int32_t>(1 + 2 * n);
      ti.ds[l] = half_at(tile + 384 + 2 * (l >> 3));
    } else if (t == 2) {   // IQ2_S
      const uint8_t* qs = tile + 4 * l;
      const uint32_t sg = ld32(tile + 128 + 4 * l), qh = tile[256 + l], sc = tile[288 + l];
      for (int i = 0; i < 4; ++i) {
        const uint64_t g = qt::iq2s_grid[qs[i] | (((qh >> (2 * i)) & 3u) << 8)];
        for (int j = 0; j < 8; ++j) {
          const int k = 8 * i + j;
          const int m = static_cast<int>((g >> (8 * j)) & 255u);
          ti.w[l][k] = static_cast<int8_t>(((sg >> k) & 1u) ? -m : m);
        }
      }
      ti.mult[l][0] = static_cast<int32_t>(1 + 2 * (sc & 15u));
      ti.mult[l][1] = static_cast<int32_t>(1 + 2 * (sc >> 4));
      ti.ds[l] = half_at(tile + 320 + 2 * (l >> 3)) * 0.125f;
    } else {   // IQ2_XXS
      const uint8_t* rec = tile + 8 * l;
      const uint32_t a = ld32(rec + 4);
      for (int i = 0; i < 4; ++i) {
        const uint64_t g = qt::iq2xxs_grid[rec[i]];
        const uint32_t s = qt::ksigns_iq2xs[(a >> (7 * i)) & 127u];
        for (int j = 0; j < 8; ++j) {
          const int m = static_cast<int>((g >> (8 * j)) & 255u);
          ti.w[l][8 * i + j] = static_cast<int8_t>(((s >> j) & 1u) ? -m : m);
        }
      }
      ti.mult[l][0] = ti.mult[l][1] = static_cast<int32_t>(1 + 2 * (a >> 28));
      ti.ds[l] = half_at(tile + 256 + 2 * (l >> 3)) * 0.125f;
    }
  }
}

// block sums (as float, exact) and scales of one tile against the activation blocks act[32][32], actd[32]
void tile_dots_scalar(int t, const uint8_t* tile, const int8_t* act, const float* actd, float* isf, float* fsc) {
  TileInts ti;
  decode_tile(t, tile, ti);
  for (int l = 0; l < 32; ++l) {
    int32_t h0 = 0, h1 = 0;
    for (int i = 0; i < 16; ++i) {
      h0 += static_cast<int32_t>(ti.w[l][i]) * act[32 * l + i];
      h1 += static_cast<int32_t>(ti.w[l][i + 16]) * act[32 * l + i + 16];
    }
    isf[l] = static_cast<float>(ti.mult[l][0] * h0 + ti.mult[l][1] * h1);
    fsc[l] = t == 0 ? nh::ftz(std::ldexp(actd[l], static_cast<int>(ti.e[l]) - 128)) : nh::ftz(ti.ds[l] * actd[l]);
  }
}

// ref::a32::quantize of one block
void quant32_scalar(const float* x, int8_t* q, float* d) {
  float maxabs = 0.0f;
  bool has_inf = false;
  for (int i = 0; i < 32; ++i) {
    if (std::isnan(x[i])) continue;
    if (std::isinf(x[i])) has_inf = true;
    maxabs = std::fmax(maxabs, std::fabs(x[i]));
  }
  if (has_inf || maxabs < 0x1p-118f || maxabs == 0.0f) {
    std::memset(q, 0, 32);
    *d = 0.0f;
    return;
  }
  const float inv = 127.0f / maxabs;
  *d = maxabs / 127.0f;
  for (int i = 0; i < 32; ++i) {
    float r = std::isnan(x[i]) ? 0.0f : std::nearbyintf(x[i] * inv);
    r = std::min(std::max(r, -127.0f), 127.0f);
    q[i] = static_cast<int8_t>(r);
  }
}

void up_rows_scalar(int t, const uint8_t* up, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid) {
  const uint32_t tb = tile_bytes(t);
  float isf[768], fsc[768], h[32];
  for (uint32_t u = r0 / 32; u < r1 / 32; ++u) {
    for (uint32_t tt = 0; tt < 24; ++tt)
      tile_dots_scalar(t, up + static_cast<size_t>(24 * u + tt) * tb, lp.q[tt % 3], lp.d[tt % 3], isf + 32 * tt, fsc + 32 * tt);
    for (int i = 0; i < 32; ++i) {
      float acc = 0.0f;
      for (int kb = 0; kb < 24; ++kb) acc = std::fma(isf[24 * i + kb], fsc[24 * i + kb], acc);
      h[i] = nh::nc_relu2(acc);
    }
    quant32_scalar(h, hid.q + 32 * u, hid.d + u);
  }
}

void down_rows_scalar(int t, const uint8_t* down, const Hidden& hid, uint32_t r0, uint32_t r1, float* y) {
  const uint32_t tb = tile_bytes(t);
  float isf[32], fsc[32], v[32], w[32];
  for (uint32_t r = r0; r < r1; ++r) {
    for (int l = 0; l < 32; ++l) v[l] = 0.0f;
    for (uint32_t tt = 0; tt < 4; ++tt) {
      tile_dots_scalar(t, down + static_cast<size_t>(4 * r + tt) * tb, hid.q + 1024 * tt, hid.d + 32 * tt, isf, fsc);
      for (int l = 0; l < 32; ++l) v[l] = std::fma(isf[l], fsc[l], v[l]);
    }
    for (int o = 16; o > 0; o >>= 1) {
      for (int l = 0; l < 32; ++l) w[l] = v[l] + v[l ^ o];
      std::memcpy(v, w, sizeof v);
    }
    y[r - r0] = v[0];
  }
}

}  // namespace

void up_rows(Isa isa, int t, const uint8_t* up_tiles, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid) {
  if (isa == Isa::Avx512) detail::up_rows_avx512(t, up_tiles, lp, r0, r1, hid);
  else up_rows_scalar(t, up_tiles, lp, r0, r1, hid);
}

void down_rows(Isa isa, int t, const uint8_t* down_tiles, const Hidden& hid, uint32_t r0, uint32_t r1, float* y) {
  if (isa == Isa::Avx512) detail::down_rows_avx512(t, down_tiles, hid, r0, r1, y);
  else down_rows_scalar(t, down_tiles, hid, r0, r1, y);
}

void expert_partial(Isa isa, int t, const uint8_t* expert, uint32_t down_off, const int8_t* aq, const float* ad, float* y, Hidden& hid) {
  LatentPrep lp;
  prep_latent(aq, ad, lp);
  up_rows(isa, t, expert, lp, 0, kHidden, hid);
  down_rows(isa, t, expert + down_off, hid, 0, kLatent, y);
}

// ---- CPU placement -----------------------------------------------------------------------------------------------------------

std::vector<int> parse_cpu_list(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, ',')) {
    if (part.empty()) continue;
    const size_t dash = part.find('-');
    char* end = nullptr;
    const long a = std::strtol(part.c_str(), &end, 10);
    if (end == part.c_str() || a < 0) fail("cpu list '%s': bad entry '%s'", s.c_str(), part.c_str());
    long b = a;
    if (dash != std::string::npos) {
      const char* p = part.c_str() + dash + 1;
      b = std::strtol(p, &end, 10);
      if (end == p || b < a) fail("cpu list '%s': bad range '%s'", s.c_str(), part.c_str());
    } else if (*end != '\0') {
      fail("cpu list '%s': bad entry '%s'", s.c_str(), part.c_str());
    }
    for (long c = a; c <= b; ++c) out.push_back(static_cast<int>(c));
  }
  return out;
}

namespace {
std::string read_line(const std::string& path) {
  std::ifstream f(path);
  std::string s;
  if (!f || !std::getline(f, s)) return "";
  return s;
}
}  // namespace

std::vector<int> auto_cpus(int n) {
  std::vector<int> fallback;
  for (int i = 0; i < n; ++i) fallback.push_back(i);
  const std::string online = read_line("/sys/devices/system/cpu/online");
  if (online.empty()) return fallback;
  std::vector<int> cpus;
  try {
    cpus = parse_cpu_list(online);
  } catch (const Error&) {
    return fallback;
  }
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  const bool have_mask = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
  std::map<int, std::vector<int>> domains;   // L3 domain (lowest cpu sharing it) -> physical cores (first sibling)
  std::set<int> seen;
  for (int c : cpus) {
    if (have_mask && !CPU_ISSET(c, &allowed)) continue;
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c);
    std::vector<int> sib;
    try {
      sib = parse_cpu_list(read_line(base + "/topology/thread_siblings_list"));
    } catch (const Error&) {
    }
    const int first = sib.empty() ? c : *std::min_element(sib.begin(), sib.end());
    if (first != c || seen.count(c)) continue;
    seen.insert(c);
    std::vector<int> l3;
    try {
      l3 = parse_cpu_list(read_line(base + "/cache/index3/shared_cpu_list"));
    } catch (const Error&) {
    }
    domains[l3.empty() ? 0 : *std::min_element(l3.begin(), l3.end())].push_back(c);
  }
  if (domains.empty()) return fallback;
  std::vector<std::vector<int>> d;
  for (auto& [k, v] : domains) {
    std::sort(v.rbegin(), v.rend());   // highest-numbered cores first
    d.push_back(v);
  }
  std::vector<int> out;
  std::vector<size_t> pos(d.size(), 0);
  // round robin over the domains; a domain that runs out of physical cores is skipped
  while (static_cast<int>(out.size()) < n) {
    bool any = false;
    for (size_t i = 0; i < d.size() && static_cast<int>(out.size()) < n; ++i)
      if (pos[i] < d[i].size()) {
        out.push_back(d[i][pos[i]++]);
        any = true;
      }
    if (!any) break;
  }
  // more workers than physical cores: reuse the list (SMT siblings are left to the scheduler)
  for (size_t i = 0; static_cast<int>(out.size()) < n; ++i) out.push_back(out[i]);
  std::sort(out.begin(), out.end());
  return out;
}

HostMoeConfig HostMoeConfig::from_env() {
  HostMoeConfig c;
  c.threads = static_cast<int>(env_long("RUE_M5N_HOST_THREADS", 6));
  if (c.threads < 1 || c.threads > 64) fail("RUE_M5N_HOST_THREADS=%d: expected 1..64", c.threads);
  const std::string cl = env_str("RUE_M5N_HOST_CPUS");
  if (!cl.empty()) {
    c.cpus = parse_cpu_list(cl);
    if (static_cast<int>(c.cpus.size()) < c.threads)
      fail("RUE_M5N_HOST_CPUS=%s names %zu cpus for %d threads", cl.c_str(), c.cpus.size(), c.threads);
    c.cpus.resize(c.threads);
  }
  const long w = env_long("RUE_M5N_WAIT_US", 2000);
  if (w < 10 || w > 1000000) fail("RUE_M5N_WAIT_US=%ld: expected 10..1000000", w);
  c.wait_us = static_cast<uint32_t>(w);
  c.isa = best_isa();
  return c;
}

// ---- workers -----------------------------------------------------------------------------------------------------------------

namespace {

constexpr uint32_t kRing = 64;
enum : uint32_t { kPending = 0, kRunning = 1, kTimedOut = 2, kCancel = 3 };

using Clock = std::chrono::steady_clock;
inline double us_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

inline void cpu_relax() {
#if defined(__x86_64__)
  _mm_pause();
#endif
}

struct alignas(64) Slot {
  HostMoeJob job;
  alignas(64) std::atomic<uint32_t> state{kPending};
  alignas(64) std::atomic<uint32_t> bar{0};
  alignas(64) std::atomic<uint32_t> fin{0};
  double wait_us = 0;           // written by the thread that moved the job to RUNNING (before its CAS)
  Clock::time_point t_seen{};
};

}  // namespace

struct HostExpertWorkers::Impl {
  HostMoeConfig cfg;
  int n = 0;
  std::vector<int> cpu_of;
  Slot ring[kRing];
  alignas(64) std::atomic<uint64_t> posted{0};
  alignas(64) std::atomic<uint64_t> completed{0};
  alignas(64) std::atomic<uint32_t> wake{0};
  std::atomic<uint32_t> sleepers{0};
  std::atomic<bool> stop{false};
  // Hidden vectors, two sets by job parity: job k writes hid[k & 1] in its up phase and reads it in its down phase. A thread
  // that finished job k-1 may start job k while others still run job k-1's down rows (jobs posted back to back), so job k
  // uses the other set, and before writing it waits until every thread is past job k-2 (prog[t] >= k-1), the last reader of
  // that set. (One set raced: verify windows got wrong partials when their column jobs were posted together.)
  Hidden hid[2][kUsed];
  std::atomic<uint64_t> prog[64];  // per thread: jobs it has finished (monotonic)
  std::vector<LatentPrep> lprep;   // one per thread
  std::vector<std::thread> th;
  // stats (written by the finishing thread of each job)
  std::atomic<uint64_t> s_jobs{0}, s_ok{0}, s_to{0}, s_cancel{0}, s_exp{0};
  std::atomic<uint64_t> s_comp_ns{0}, s_wait_ns{0};

  void run(int tid);
  Hidden* I_hid(uint64_t job) { return hid[job & 1u]; }
  void finish(uint64_t k, Slot& s, uint32_t status, uint32_t bits, uint32_t m);
};

void HostExpertWorkers::Impl::finish(uint64_t k, Slot& s, uint32_t status, uint32_t bits, uint32_t m) {
  const HostMoeJob& j = s.job;
  if (j.hstat) __atomic_store_n(j.hstat, bits, __ATOMIC_RELEASE);
  HostMoeResult r;
  r.status = status;
  r.hstat = bits;
  r.misses = m;
  r.wait_us = s.wait_us;
  r.compute_us = status == kOk ? us_between(s.t_seen, Clock::now()) : 0.0;
  s_jobs.fetch_add(1, std::memory_order_relaxed);
  (status == kOk ? s_ok : status == kTimeout ? s_to : s_cancel).fetch_add(1, std::memory_order_relaxed);
  s_exp.fetch_add(m, std::memory_order_relaxed);
  s_comp_ns.fetch_add(static_cast<uint64_t>(r.compute_us * 1e3), std::memory_order_relaxed);
  s_wait_ns.fetch_add(static_cast<uint64_t>(r.wait_us * 1e3), std::memory_order_relaxed);
  if (j.done) j.done(j.ctx, j, r);
  completed.store(k + 1, std::memory_order_release);
}

void HostExpertWorkers::Impl::run(int tid) {
#if defined(__x86_64__)
  _mm_setcsr(0x1F80);   // round to nearest, exceptions masked, no FTZ / DAZ: the kernels' float steps assume it
#endif
  if (cfg.pin && cpu_of[tid] >= 0) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_of[tid], &cs);
    if (pthread_setaffinity_np(pthread_self(), sizeof cs, &cs) != 0) RUE_WARN("nc_hostmoe: worker %d: cannot pin to cpu %d", tid, cpu_of[tid]);
  }
  char name[16];
  std::snprintf(name, sizeof name, "rue-hmoe-%d", tid);
  pthread_setname_np(pthread_self(), name);
  LatentPrep& lp = lprep[tid];
  uint64_t next = 0;
  for (;;) {
    // ---- wait for job `next` to be posted (spin, then sleep) ----
    if (posted.load(std::memory_order_acquire) <= next) {
      const Clock::time_point t0 = Clock::now();
      uint32_t it = 0;
      while (posted.load(std::memory_order_acquire) <= next && !stop.load(std::memory_order_relaxed)) {
        cpu_relax();
        if ((++it & 255u) == 0 && us_between(t0, Clock::now()) > cfg.idle_spin_us) {
          const uint32_t w = wake.load(std::memory_order_seq_cst);
          sleepers.fetch_add(1, std::memory_order_seq_cst);
          if (posted.load(std::memory_order_seq_cst) <= next && !stop.load(std::memory_order_seq_cst)) wake.wait(w, std::memory_order_seq_cst);
          sleepers.fetch_sub(1, std::memory_order_seq_cst);
        }
      }
      if (posted.load(std::memory_order_acquire) <= next) return;   // stop with an empty queue
    }
    Slot& s = ring[next % kRing];
    const HostMoeJob& j = s.job;
    // ---- wait for the mail ----
    const Clock::time_point tw = Clock::now();
    uint32_t st = s.state.load(std::memory_order_acquire);
    uint32_t it = 0;
    while (st == kPending) {
      // the thread whose CAS succeeds owns t_seen / wait_us (read only by the finisher, after the fin counter)
      if (__atomic_load_n(j.seq, __ATOMIC_ACQUIRE) == j.seq_value) {
        const Clock::time_point now = Clock::now();
        uint32_t exp = kPending;
        if (s.state.compare_exchange_strong(exp, kRunning, std::memory_order_acq_rel)) {
          s.t_seen = now;
          s.wait_us = us_between(tw, now);
        }
      } else if ((++it & 63u) == 0) {
        if (stop.load(std::memory_order_relaxed)) {
          uint32_t exp = kPending;
          s.state.compare_exchange_strong(exp, kCancel, std::memory_order_acq_rel);
        } else if (tid == 0) {
          const double w = us_between(tw, Clock::now());
          uint32_t exp = kPending;
          if (w > cfg.wait_us && s.state.compare_exchange_strong(exp, kTimedOut, std::memory_order_acq_rel)) s.wait_us = w;
        }
      } else {
        cpu_relax();
      }
      st = s.state.load(std::memory_order_acquire);
    }
    // ---- the work list: missed, allowed slots with a valid id, in slot order ----
    uint32_t bits = 0, m = 0;
    int slot_of[kUsed];
    uint32_t id_of[kUsed];
    if (st == kRunning) {
      const uint32_t miss = __atomic_load_n(j.mail + kMailMissMask, __ATOMIC_RELAXED) & j.allow & 0x3FFu;
      for (int js = 0; js < kUsed; ++js) {
        const uint32_t id = __atomic_load_n(j.mail + js, __ATOMIC_RELAXED);
        if (((miss >> js) & 1u) && id < j.n_experts) {
          bits |= 1u << js;
          slot_of[m] = js;
          id_of[m++] = id;
        }
      }
    }
    if (m > 0) {
      Hidden* hid = I_hid(next);
      for (int t = 0; t < n; ++t)
        for (uint32_t spins = 0; next >= 2 && prog[t].load(std::memory_order_acquire) + 1 < next;) {
          if (++spins < (1u << 20)) cpu_relax();
          else sched_yield();
        }
      prep_latent(j.aq, j.ad, lp);
      auto expert = [&](uint32_t i) { return j.host + static_cast<uint64_t>(id_of[i]) * j.host_stride; };
      // up: m * 128 units of 32 rows
      {
        const uint32_t U = m * 128u, a = static_cast<uint32_t>(static_cast<uint64_t>(U) * tid / n),
                       b = static_cast<uint32_t>(static_cast<uint64_t>(U) * (tid + 1) / n);
        for (uint32_t u = a; u < b;) {
          const uint32_t i = u / 128u, e = std::min(b, (i + 1) * 128u);
          up_rows(cfg.isa, j.type, expert(i), lp, (u % 128u) * 32u, (e - 128u * i) * 32u, hid[i]);
          u = e;
        }
      }
      s.bar.fetch_add(1, std::memory_order_acq_rel);
      for (uint32_t spins = 0; s.bar.load(std::memory_order_acquire) < static_cast<uint32_t>(n);) {
        if (++spins < (1u << 20)) cpu_relax();
        else sched_yield();   // a worker was descheduled
      }
      // down: m * 48 units of 16 rows
      {
        const uint32_t U = m * 48u, a = static_cast<uint32_t>(static_cast<uint64_t>(U) * tid / n),
                       b = static_cast<uint32_t>(static_cast<uint64_t>(U) * (tid + 1) / n);
        for (uint32_t u = a; u < b;) {
          const uint32_t i = u / 48u, e = std::min(b, (i + 1) * 48u);
          const uint32_t r0 = (u % 48u) * 16u, r1 = (e - 48u * i) * 16u;
          down_rows(cfg.isa, j.type, expert(i) + j.down_off, hid[i], r0, r1, j.hp + static_cast<size_t>(slot_of[i]) * kLatent + r0);
          u = e;
        }
      }
    }
    if (s.fin.fetch_add(1, std::memory_order_acq_rel) + 1 == static_cast<uint32_t>(n)) {
      const uint32_t status = st == kRunning ? kOk : st == kTimedOut ? kTimeout : kCancelled;
      finish(next, s, status, status == kOk ? bits : 0u, status == kOk ? m : 0u);
    }
    ++next;
    prog[tid].store(next, std::memory_order_release);
  }
}

HostExpertWorkers::HostExpertWorkers(const HostMoeConfig& cfg) : impl_(std::make_unique<Impl>()) {
  Impl& I = *impl_;
  I.cfg = cfg;
  I.n = cfg.threads;
  if (I.n < 1 || I.n > 64) fail("HostExpertWorkers: %d threads (1..64)", I.n);
  if (cfg.isa == Isa::Avx512 && !avx512_available()) fail("HostExpertWorkers: AVX-512 requested, not available");
  if (!cfg.pin) I.cpu_of.assign(I.n, -1);
  else if (!cfg.cpus.empty()) {
    if (static_cast<int>(cfg.cpus.size()) < I.n) fail("HostExpertWorkers: %zu cpus for %d threads", cfg.cpus.size(), I.n);
    I.cpu_of.assign(cfg.cpus.begin(), cfg.cpus.begin() + I.n);
  } else {
    I.cpu_of = auto_cpus(I.n);
  }
  I.lprep.resize(I.n);
  for (auto& p : I.prog) p.store(0, std::memory_order_relaxed);
  for (int i = 0; i < I.n; ++i) I.th.emplace_back([this, i] { impl_->run(i); });
}

HostExpertWorkers::~HostExpertWorkers() {
  Impl& I = *impl_;
  I.stop.store(true, std::memory_order_seq_cst);
  I.wake.fetch_add(1, std::memory_order_seq_cst);
  I.wake.notify_all();
  for (auto& t : I.th) t.join();
}

bool HostExpertWorkers::post(const HostMoeJob& job, uint64_t* index) {
  Impl& I = *impl_;
  if (!job.seq || !job.mail || !job.aq || !job.ad || !job.host || !job.hp || job.type < 0 || job.type > 3)
    fail("HostExpertWorkers::post: incomplete job");
  const uint64_t k = I.posted.load(std::memory_order_relaxed);
  if (k - I.completed.load(std::memory_order_acquire) >= kRing) return false;
  Slot& s = I.ring[k % kRing];
  s.job = job;
  s.state.store(kPending, std::memory_order_relaxed);
  s.bar.store(0, std::memory_order_relaxed);
  s.fin.store(0, std::memory_order_relaxed);
  s.wait_us = 0;
  I.posted.store(k + 1, std::memory_order_seq_cst);
  if (I.sleepers.load(std::memory_order_seq_cst) > 0) {
    I.wake.fetch_add(1, std::memory_order_seq_cst);
    I.wake.notify_all();
  }
  if (index) *index = k;
  return true;
}

uint64_t HostExpertWorkers::posted() const { return impl_->posted.load(std::memory_order_acquire); }
uint64_t HostExpertWorkers::completed() const { return impl_->completed.load(std::memory_order_acquire); }

bool HostExpertWorkers::wait_completed(uint64_t n, uint32_t timeout_ms) {
  const Clock::time_point t0 = Clock::now();
  while (impl_->completed.load(std::memory_order_acquire) < n) {
    if (us_between(t0, Clock::now()) > 1000.0 * timeout_ms) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}

HostMoeStats HostExpertWorkers::stats() const {
  const Impl& I = *impl_;
  HostMoeStats s;
  s.jobs = I.s_jobs.load();
  s.ok = I.s_ok.load();
  s.timeouts = I.s_to.load();
  s.cancelled = I.s_cancel.load();
  s.experts = I.s_exp.load();
  s.compute_us_sum = 1e-3 * static_cast<double>(I.s_comp_ns.load());
  s.wait_us_sum = 1e-3 * static_cast<double>(I.s_wait_ns.load());
  return s;
}

int HostExpertWorkers::threads() const { return impl_->n; }
const std::vector<int>& HostExpertWorkers::cpus() const { return impl_->cpu_of; }
Isa HostExpertWorkers::isa() const { return impl_->cfg.isa; }

}  // namespace rue::nc::hostmoe
