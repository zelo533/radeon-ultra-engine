// rue-nc-hostbench: throughput of the host expert path (nc_hostmoe.hpp), the way the engine drives it: one job per
// layer, m = 1..10 missed experts, the mail word written right after the post. Experts come from a pool larger than any
// L3 (default 1 GiB, ids cycled) so every expert is read from DRAM. Reports, per thread count and m: wall time per job
// (post -> done), us per expert and GB/s of expert weights (m x 2 tensors / wall time); median and p90 over the runs.
//   rue-nc-hostbench [--type mxfp4|iq3_s|iq2_s|iq2_xxs|all] [--threads 1,3,6] [--m 1-10] [--ms 300] [--pool-mb 1024]
//                    [--cpus LIST] [--isa scalar|avx512] [--bw] [--no-pin]
// --bw first measures a plain read of the pool with the same threads (the DRAM ceiling for comparison).
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common/common.hpp"
#include "nc/nc_hostmoe.hpp"

using namespace rue;
namespace hm = rue::nc::hostmoe;

namespace {

using Clock = std::chrono::steady_clock;

struct Pool {
  uint8_t* p = nullptr;
  size_t bytes = 0;
  ~Pool() {
    if (p) munmap(p, bytes);
  }
};

void fill_pool(Pool& pool, size_t bytes) {
  pool.bytes = bytes;
  void* m = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) fail("mmap %zu bytes failed", bytes);
  madvise(m, bytes, MADV_HUGEPAGE);
  pool.p = static_cast<uint8_t*>(m);
  // random bytes; any byte pattern is a valid tile for timing (the kernels have no data-dependent branches)
  std::mt19937_64 rng(1);
  uint64_t* w = reinterpret_cast<uint64_t*>(pool.p);
  for (size_t i = 0; i < bytes / 8; ++i) w[i] = rng();
}

double read_bw(const uint8_t* p, size_t bytes, const std::vector<int>& cpus, bool pin, double ms) {
  const int n = static_cast<int>(cpus.size());
  std::atomic<int> ready{0};
  std::atomic<bool> go{false}, stop{false};
  std::vector<uint64_t> got(n * 8, 0);
  std::vector<std::thread> th;
  for (int i = 0; i < n; ++i)
    th.emplace_back([&, i] {
      if (pin) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpus[i], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
      }
      const size_t a = bytes / n * i / 64 * 64, b = bytes / n * (i + 1) / 64 * 64;
      ready.fetch_add(1);
      while (!go.load()) {
      }
      uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, rd = 0;
      while (!stop.load(std::memory_order_relaxed)) {
        for (size_t o = a; o < b; o += 64) {
          const uint64_t* q = reinterpret_cast<const uint64_t*>(p + o);
          s0 += q[0] ^ q[4];
          s1 += q[1] ^ q[5];
          s2 += q[2] ^ q[6];
          s3 += q[3] ^ q[7];
        }
        rd += b - a;
      }
      got[8 * i] = rd;
      got[8 * i + 1] = s0 + s1 + s2 + s3;
    });
  while (ready.load() < n) {
  }
  const Clock::time_point t0 = Clock::now();
  go.store(true);
  std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
  stop.store(true);
  for (auto& t : th) t.join();
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  uint64_t total = 0;
  for (int i = 0; i < n; ++i) total += got[8 * i];
  return static_cast<double>(total) / s / 1e9;
}

std::vector<int> parse_list(const std::string& s) { return hm::parse_cpu_list(s); }

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t a = 0;
  for (size_t b; (b = s.find(sep, a)) != std::string::npos; a = b + 1) out.push_back(s.substr(a, b - a));
  out.push_back(s.substr(a));
  return out;
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5))];
}

void done_cb(void* ctx, const hm::HostMoeJob&, const hm::HostMoeResult& r) {
  *static_cast<hm::HostMoeResult*>(ctx) = r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::vector<int> types = {0}, threads = {1, 3, 6}, ms = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    double run_ms = 300;
    size_t pool_mb = 1024;
    std::string cpus_s;
    bool bw = false, pin = true;
    hm::Isa isa = hm::best_isa();
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--type") {
        const std::string v = val();
        types.clear();
        if (v == "all") types = {0, 1, 2, 3};
        else
          for (const std::string& p : split(v, ',')) {
            const int t = hm::type_from_name(p);
            if (t < 0) fail("unknown type %s", p.c_str());
            types.push_back(t);
          }
      } else if (a == "--threads") threads = parse_list(val());
      else if (a == "--m") ms = parse_list(val());
      else if (a == "--ms") run_ms = std::stod(val());
      else if (a == "--pool-mb") pool_mb = std::stoul(val());
      else if (a == "--cpus") cpus_s = val();
      else if (a == "--isa") {
        const std::string v = val();
        isa = v == "scalar" ? hm::Isa::Scalar : hm::Isa::Avx512;
        if (isa == hm::Isa::Avx512 && !hm::avx512_available()) fail("no AVX-512 VNNI here");
      } else if (a == "--bw") bw = true;
      else if (a == "--no-pin") pin = false;
      else if (a == "-h" || a == "--help") {
        std::printf("rue-nc-hostbench [--type T|all] [--threads 1,3,6] [--m 1-10] [--ms 300] [--pool-mb 1024] [--cpus LIST] [--isa scalar|avx512] [--bw] [--no-pin]\n");
        return 0;
      } else fail("unknown option %s", a.c_str());
    }
    for (int m : ms)
      if (m < 1 || m > 10) fail("--m: 1..10");
    Pool pool;
    fill_pool(pool, pool_mb << 20);
    std::printf("rue-nc-hostbench: isa %s, pool %zu MiB, %.0f ms per point, pin %s\n", hm::isa_name(isa), pool_mb, run_ms, pin ? "yes" : "no");
    for (int nt : threads) {
      std::vector<int> cpus = cpus_s.empty() ? hm::auto_cpus(nt) : parse_list(cpus_s);
      if (static_cast<int>(cpus.size()) < nt) fail("--cpus names fewer cpus than %d threads", nt);
      cpus.resize(nt);
      std::string cl;
      for (int c : cpus) cl += (cl.empty() ? "" : ",") + std::to_string(c);
      if (bw) std::printf("threads %2d cpus %-24s plain read of the pool: %.1f GB/s\n", nt, cl.c_str(), read_bw(pool.p, pool.bytes, cpus, pin, 400));
      for (int t : types) {
        const uint64_t eb = 2ull * hm::tensor_bytes(t);
        const uint32_t n_exp = static_cast<uint32_t>(pool.bytes / eb);
        if (n_exp < 20) fail("pool too small for %s", hm::type_name(t));
        hm::HostMoeConfig cfg;
        cfg.threads = nt;
        cfg.cpus = cpus;
        cfg.pin = pin;
        cfg.isa = isa;
        cfg.wait_us = 100000;
        hm::HostExpertWorkers w(cfg);
        std::vector<int8_t> aq(hm::kLatent);
        std::vector<float> ad(hm::kLatent / 32, 0.01f), hp(10 * hm::kLatent);
        std::mt19937 rng(7);
        for (auto& q : aq) q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        uint32_t mail[64] = {}, seq = 0, hstat = 0, next_id = 0;
        hm::HostMoeResult res;
        std::printf("%-8s threads %2d (cpus %s), expert %.2f MB\n", hm::type_name(t), nt, cl.c_str(), eb / 1e6);
        std::printf("   m   jobs   wall p50 us   p90 us   us/expert   GB/s p50   compute p50 us   GB/s (compute)\n");
        for (int m : ms) {
          std::vector<double> wall, comp;
          const Clock::time_point t_end = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double, std::milli>(run_ms));
          for (int it = 0; Clock::now() < t_end || it < 5; ++it) {
            for (int j = 0; j < 10; ++j) {
              mail[j] = 0;
              mail[20 + j] = j < m ? hm::kMiss : static_cast<uint32_t>(j);
            }
            for (int j = 0; j < m; ++j) {
              mail[j] = next_id;
              next_id = (next_id + 1) % n_exp;
            }
            mail[hm::kMailMissMask] = (1u << m) - 1u;
            hm::HostMoeJob job;
            job.mail = mail;
            job.seq = &seq;
            job.seq_value = seq + 1;
            job.aq = aq.data();
            job.ad = ad.data();
            job.host = pool.p;
            job.host_stride = eb;
            job.down_off = hm::tensor_bytes(t);
            job.n_experts = n_exp;
            job.type = t;
            job.hp = hp.data();
            job.hstat = &hstat;
            job.done = done_cb;
            job.ctx = &res;
            const uint64_t k = w.posted();
            if (!w.post(job)) fail("ring full");
            std::this_thread::sleep_for(std::chrono::microseconds(20));   // workers are waiting on the mail, as between layers
            const Clock::time_point t0 = Clock::now();
            __atomic_store_n(&seq, job.seq_value, __ATOMIC_RELEASE);
            while (w.completed() <= k) {
            }
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            if (res.status != hm::kOk || res.misses != static_cast<uint32_t>(m)) fail("job status %u misses %u", res.status, res.misses);
            if (it > 0) {   // the first job of a point warms the workers up
              wall.push_back(us);
              comp.push_back(res.compute_us);
            }
          }
          const double w50 = pct(wall, 0.5), w90 = pct(wall, 0.9), c50 = pct(comp, 0.5);
          std::printf("  %2d %6zu %13.1f %8.1f %11.1f %10.1f %16.1f %16.1f\n", m, wall.size(), w50, w90, w50 / m, m * eb / w50 / 1e3, c50,
                      m * eb / c50 / 1e3);
          std::fflush(stdout);
        }
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-nc-hostbench: %s\n", e.what());
    return 1;
  }
  return 0;
}
