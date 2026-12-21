// nc_hostmoe unit test (label unit, CPU only).
//  1. Kernels, every type (MXFP4, IQ3_S, IQ2_S, IQ2_XXS) and every ISA this CPU has: random and adversarial experts (GGUF
//     bytes -> card tiles: nc::mx_to_card / quant LTL repack) and latents; the hidden act32 (q bytes, d words) and the 768
//     partials must equal the card twin bit for bit: nc::block_ints from the GGUF bytes (so the tile permutation is tested
//     too), nc::up_rows_card, ref::a32::quantize, nc::down_row_card. Row ranges split at every unit boundary must agree.
//  2. Workers: jobs with mails (random hit / miss patterns, a disallowed slot, an out-of-range id) on 1, 3, 6 and 16
//     threads: hp rows of answered slots bit-identical to the twin and to each other, other rows untouched, hstat = the
//     answered bits, done() once per job in order; no misses; timeout (hstat 0, kTimeout); cancel at destruction; 150 jobs
//     through the 64-entry ring.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "common/common.hpp"
#include "kernels/defs/nc_host.hpp"
#include "nc/nc_hostmoe.hpp"
#include "quant/ltl.hpp"
#include "ref/a32.hpp"

using namespace rue;
namespace hm = rue::nc::hostmoe;
namespace nh = rue::kernels::nc;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                  \
      std::printf("\n");                         \
      ++g_fail;                                  \
    }                                            \
  } while (0)

constexpr size_t kW = static_cast<size_t>(hm::kHidden) * hm::kLatent;   // weights per tensor

uint16_t f16_bits(float f) {   // round to nearest f16 (normal range only, used for test scales)
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t s = (b >> 16) & 0x8000u;
  const int e = static_cast<int>((b >> 23) & 255) - 127 + 15;
  const uint32_t m = (b >> 13) & 0x3FFu;
  return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | m);
}

std::vector<uint8_t> random_tensor(int t, std::mt19937_64& rng, bool adv) {
  if (t == 0) {
    const size_t nb = kW / 32;
    std::vector<uint8_t> g(nb * 17);
    for (auto& x : g) x = static_cast<uint8_t>(rng());
    static const uint8_t adv_e[] = {0, 1, 255, 127, 100, 140, 254, 121};
    for (size_t b = 0; b < nb; ++b) {
      uint8_t* blk = g.data() + b * 17;
      if (adv) {
        blk[0] = adv_e[(b + b / 7) % 8];
        if (b % 5 == 0) std::memset(blk + 1, 0x77, 16);
        else if (b % 5 == 1) std::memset(blk + 1, 0xFF, 16);
        else if (b % 5 == 2) std::memset(blk + 1, 0x88, 16);
      } else {
        blk[0] = static_cast<uint8_t>(119 + rng() % 6);
      }
    }
    return g;
  }
  const uint32_t bb = nh::nc_gguf_block_bytes(t);
  const size_t nb = kW / 256;
  std::vector<uint8_t> g(nb * bb);
  for (auto& x : g) x = static_cast<uint8_t>(rng());
  static const uint16_t adv_d[] = {0x0000, 0x8000, 0x0001, 0x7BFF, 0x03FF, 0xFBFF, 0x3C00, 0x0400};
  std::uniform_real_distribution<float> ud(0.5f, 2.0f);
  for (size_t b = 0; b < nb; ++b) {
    uint8_t* blk = g.data() + b * bb;
    uint16_t d = f16_bits(ud(rng) * 1.0e-3f * ((rng() & 7) == 0 ? -1.0f : 1.0f));
    if (adv && b % 3 == 0) d = adv_d[(b / 3) % 8];
    if (adv && b % 11 == 1) std::memset(blk + 2, 0xFF, bb - 2);
    if (adv && b % 11 == 2) std::memset(blk + 2, 0x00, bb - 2);
    std::memcpy(blk, &d, 2);
  }
  return g;
}

std::vector<uint8_t> to_card(int t, const std::vector<uint8_t>& g) {
  if (t == 0) return nh::mx_to_card(g.data(), kW / 32);
  const quant::LtlCodec* c = quant::ltl_codec(nh::nc_type(t));
  if (!c || c->tile_bytes != hm::tile_bytes(t)) fail("no LTL codec / tile size mismatch for %s", hm::type_name(t));
  std::vector<uint8_t> out(kW / 1024 * c->tile_bytes);
  c->repack(g.data(), out.data(), kW / 1024);
  return out;
}

struct Expert {
  std::vector<uint8_t> card;   // [up tiles][down tiles], down at tensor_bytes(t)
  nh::BlockInts U, D;
};

Expert make_expert(int t, std::mt19937_64& rng, bool adv, bool adv_down = true) {
  Expert e;
  const std::vector<uint8_t> gu = random_tensor(t, rng, adv), gd = random_tensor(t, rng, adv && adv_down);
  const std::vector<uint8_t> cu = to_card(t, gu), cd = to_card(t, gd);
  e.card = cu;
  e.card.insert(e.card.end(), cd.begin(), cd.end());
  e.U = nh::block_ints(t, gu.data(), kW);
  e.D = nh::block_ints(t, gd.data(), kW);
  return e;
}

struct Latent {
  std::vector<int8_t> q = std::vector<int8_t>(hm::kLatent);
  std::vector<float> d = std::vector<float>(hm::kLatent / 32);
};

Latent make_latent(std::mt19937_64& rng, bool adv) {
  std::normal_distribution<double> nd;
  std::vector<float> x(hm::kLatent);
  for (int i = 0; i < hm::kLatent; ++i) {
    double v = nd(rng);
    if (adv) v = (i / 32) % 4 == 0 ? 0.0 : (i / 32) % 4 == 1 ? v * 1e4 : v * ((i & 63) == 0 ? 60.0 : 1.0);
    x[i] = static_cast<float>(v);
  }
  Latent l;
  std::vector<int32_t> s(hm::kLatent / 16);
  ref::a32::quantize(x.data(), hm::kLatent, l.d.data(), l.q.data(), s.data());
  return l;
}

struct Twin {
  std::vector<int8_t> hq = std::vector<int8_t>(hm::kHidden);
  std::vector<float> hd = std::vector<float>(hm::kHidden / 32);
  std::vector<float> y = std::vector<float>(hm::kLatent);
};

Twin twin(const Expert& e, const Latent& l) {
  Twin w;
  std::vector<float> h(hm::kHidden);
  std::vector<int32_t> s(hm::kHidden / 16);
  nh::up_rows_card(e.U, l.q.data(), l.d.data(), h.data());
  ref::a32::quantize(h.data(), hm::kHidden, w.hd.data(), w.hq.data(), s.data());
  for (int r = 0; r < hm::kLatent; ++r) w.y[r] = nh::down_row_card(e.D, static_cast<uint32_t>(r), w.hq.data(), w.hd.data());
  return w;
}

uint32_t fbits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

int count_diff_f(const float* a, const float* b, size_t n, int* first = nullptr) {
  int d = 0;
  for (size_t i = 0; i < n; ++i)
    if (fbits(a[i]) != fbits(b[i])) {
      if (first && d == 0) *first = static_cast<int>(i);
      ++d;
    }
  return d;
}

// ---- 1. kernels -------------------------------------------------------------------------------------------------------------
void test_kernels(int t, std::vector<hm::Isa> isas, std::mt19937_64& rng) {
  // adversarial: extreme scales (zero, denormal, max, inf/NaN-producing), saturated codes, extreme latents; "adv-up" keeps
  // the down tensor ordinary so the partials stay finite after extreme hidden blocks
  const char* kinds[] = {"random", "random", "adversarial", "adv-up"};
  for (int c = 0; c < 4; ++c) {
    const bool adv = c >= 2;
    const Expert e = make_expert(t, rng, adv, c == 2);
    for (int li = 0; li < 2; ++li) {
      const Latent l = make_latent(rng, adv && li == 1);
      const Twin w = twin(e, l);
      size_t nonzero = 0, nonfinite = 0;
      for (float v : w.y) {
        nonzero += v != 0.0f;
        nonfinite += !std::isfinite(v);
      }
      for (hm::Isa isa : isas) {
        hm::Hidden hid;
        std::vector<float> y(hm::kLatent, std::nanf(""));
        hm::expert_partial(isa, t, e.card.data(), hm::tensor_bytes(t), l.q.data(), l.d.data(), y.data(), hid);
        int dq = 0, dd = 0, first = -1;
        for (int i = 0; i < hm::kHidden; ++i) dq += hid.q[i] != w.hq[i];
        dd = count_diff_f(hid.d, w.hd.data(), hm::kHidden / 32);
        const int dy = count_diff_f(y.data(), w.y.data(), hm::kLatent, &first);
        std::printf("%-8s %-7s %-11s latent %d: hidden q %d/4096 d %d/128 differ, partial %d/768 differ (%zu nonzero, %zu non-finite)\n",
                    hm::type_name(t), hm::isa_name(isa), kinds[c], li, dq, dd, dy, nonzero, nonfinite);
        CHECK(dq == 0 && dd == 0 && dy == 0, "%s %s %s: first partial diff at %d: %.9g vs twin %.9g", hm::type_name(t), hm::isa_name(isa), kinds[c], first,
              first >= 0 ? y[first] : 0.0f, first >= 0 ? w.y[first] : 0.0f);
        // split row ranges (what the workers do) give the same bits
        if (c == 0 && li == 0) {
          hm::LatentPrep lp;
          hm::prep_latent(l.q.data(), l.d.data(), lp);
          hm::Hidden h2;
          std::memset(&h2, 0x5A, sizeof h2);
          for (uint32_t r = 0; r < hm::kHidden;) {
            const uint32_t n = 32u * (1u + static_cast<uint32_t>(rng() % 9));
            const uint32_t e1 = std::min<uint32_t>(hm::kHidden, r + n);
            hm::up_rows(isa, t, e.card.data(), lp, r, e1, h2);
            r = e1;
          }
          std::vector<float> y2(hm::kLatent, std::nanf(""));
          for (uint32_t r = 0; r < hm::kLatent;) {
            const uint32_t e1 = std::min<uint32_t>(hm::kLatent, r + 1u + static_cast<uint32_t>(rng() % 40));
            hm::down_rows(isa, t, e.card.data() + hm::tensor_bytes(t), h2, r, e1, y2.data() + r);
            r = e1;
          }
          CHECK(std::memcmp(h2.q, hid.q, sizeof hid.q) == 0 && std::memcmp(h2.d, hid.d, sizeof hid.d) == 0, "%s %s: split up rows differ", hm::type_name(t),
                hm::isa_name(isa));
          CHECK(count_diff_f(y2.data(), y.data(), hm::kLatent) == 0, "%s %s: split down rows differ", hm::type_name(t), hm::isa_name(isa));
        }
      }
    }
  }
}

// ---- 2. workers -------------------------------------------------------------------------------------------------------------
struct DoneLog {
  std::atomic<int> calls{0};
  std::atomic<uint64_t> last_tag{0};
  std::atomic<int> order_errors{0};
  hm::HostMoeResult last;
};

void on_done(void* ctx, const hm::HostMoeJob& job, const hm::HostMoeResult& r) {
  DoneLog* d = static_cast<DoneLog*>(ctx);
  if (d->calls.load() > 0 && job.tag != d->last_tag.load() + 1) d->order_errors.fetch_add(1);
  d->last_tag.store(job.tag);
  d->last = r;
  d->calls.fetch_add(1);
}

void test_workers(int t, hm::Isa isa, std::mt19937_64& rng) {
  constexpr uint32_t kE = 6;
  std::vector<Expert> ex;
  for (uint32_t i = 0; i < kE; ++i) ex.push_back(make_expert(t, rng, false));
  const uint64_t stride = 2ull * hm::tensor_bytes(t) + 4096;   // a stride larger than the expert, as a slot pool may have
  std::vector<uint8_t> host(kE * stride, 0xEE);
  for (uint32_t i = 0; i < kE; ++i) std::memcpy(host.data() + i * stride, ex[i].card.data(), ex[i].card.size());
  const Latent l = make_latent(rng, false);
  std::vector<std::vector<float>> ty;
  for (uint32_t i = 0; i < kE; ++i) ty.push_back(twin(ex[i], l).y);

  // mail: ids (some >= kE in hit slots, one out-of-range id in a miss slot), slots, miss mask
  std::vector<uint32_t> mail(64, 0);
  uint32_t miss = 0;
  const uint32_t pattern[10] = {1, 0, 1, 1, 0, 0, 1, 0, 1, 1};   // 1 = miss
  std::vector<uint32_t> perm = {0, 1, 2, 3, 4, 5};
  std::shuffle(perm.begin(), perm.end(), rng);
  int pi = 0;
  for (int j = 0; j < 10; ++j) {
    const bool m = pattern[j] != 0;
    mail[j] = m ? perm[pi++ % kE] : 100u + j;
    mail[20 + j] = m ? hm::kMiss : static_cast<uint32_t>(j);
    if (m) miss |= 1u << j;
    mail[10 + j] = nh::f_bits(0.1f);
  }
  mail[9] = 4000;              // slot 9 misses with an id beyond n_experts: not answered
  mail[hm::kMailMissMask] = miss;
  const uint32_t allow = 0x3FFu & ~(1u << 3);   // slot 3 is not ours
  const uint32_t want = miss & allow & ~(1u << 9);
  uint32_t seq_word = 0;

  std::vector<std::vector<float>> ref_hp;
  for (int nt : {1, 3, 6, 16}) {
    hm::HostMoeConfig cfg;
    cfg.threads = nt;
    cfg.pin = false;
    cfg.isa = isa;
    cfg.wait_us = 200000;
    std::vector<float> hp(10 * hm::kLatent);
    const uint32_t poison = 0x7FC0BEEFu;
    for (auto& v : hp) std::memcpy(&v, &poison, 4);
    uint32_t hstat = 0xDEADu;
    DoneLog log;
    {
      hm::HostExpertWorkers w(cfg);
      hm::HostMoeJob j;
      j.mail = mail.data();
      j.seq = &seq_word;
      j.seq_value = 1000u + static_cast<uint32_t>(nt);
      j.aq = l.q.data();
      j.ad = l.d.data();
      j.host = host.data();
      j.host_stride = stride;
      j.down_off = hm::tensor_bytes(t);
      j.n_experts = kE;
      j.type = t;
      j.allow = allow;
      j.hp = hp.data();
      j.hstat = &hstat;
      j.done = on_done;
      j.ctx = &log;
      j.tag = 1;
      CHECK(w.post(j), "post");
      std::this_thread::sleep_for(std::chrono::microseconds(300));   // the workers wait for the serial word
      CHECK(log.calls.load() == 0, "done before the mail");
      __atomic_store_n(&seq_word, j.seq_value, __ATOMIC_RELEASE);
      CHECK(w.wait_completed(1, 20000), "job not completed (%d threads)", nt);
      CHECK(log.calls.load() == 1 && log.last.status == hm::kOk && log.last.hstat == want && log.last.misses == static_cast<uint32_t>(__builtin_popcount(want)),
            "%d threads: calls %d status %u hstat 0x%x (want 0x%x) misses %u", nt, log.calls.load(), log.last.status, log.last.hstat, want, log.last.misses);
      CHECK(hstat == want, "hstat word 0x%x, want 0x%x", hstat, want);
      int bad = 0, touched = 0;
      for (int js = 0; js < 10; ++js) {
        const float* row = hp.data() + js * hm::kLatent;
        if ((want >> js) & 1u) bad += count_diff_f(row, ty[mail[js]].data(), hm::kLatent);
        else
          for (int r = 0; r < hm::kLatent; ++r) touched += fbits(row[r]) != poison;
      }
      std::printf("workers %-8s %-7s %2d threads (cpus", hm::type_name(t), hm::isa_name(isa), nt);
      for (int c : w.cpus()) std::printf(" %d", c);
      std::printf("): answered 0x%03x, %d rows differ from the twin, %d foreign rows written, compute %.0f us\n", log.last.hstat, bad, touched, log.last.compute_us);
      CHECK(bad == 0 && touched == 0, "%d threads: %d differing, %d foreign", nt, bad, touched);
      if (!ref_hp.empty()) CHECK(count_diff_f(hp.data(), ref_hp[0].data(), hp.size()) == 0, "%d threads: hp differs from 1 thread", nt);
      ref_hp.push_back(hp);

      // no misses: answered at once with hstat 0
      std::vector<uint32_t> mail0 = mail;
      mail0[hm::kMailMissMask] = 0;
      hm::HostMoeJob j0 = j;
      j0.mail = mail0.data();
      j0.tag = 2;
      hstat = 0xDEADu;
      CHECK(w.post(j0), "post");
      CHECK(w.wait_completed(2, 5000) && hstat == 0 && log.last.status == hm::kOk && log.last.misses == 0, "no-miss job: hstat 0x%x status %u", hstat,
            log.last.status);
      CHECK(log.order_errors.load() == 0, "done() out of order");
    }
  }
}

void test_protocol(std::mt19937_64& rng) {
  // timeout, ring wrap, cancel at destruction (MXFP4, one expert, latent zero: cheap)
  const int t = 0;
  const Expert e = make_expert(t, rng, false);
  const Latent l = make_latent(rng, false);
  std::vector<uint32_t> mail(64, 0);
  for (int j = 0; j < 10; ++j) mail[20 + j] = static_cast<uint32_t>(j);
  mail[20] = hm::kMiss;
  mail[0] = 0;
  mail[hm::kMailMissMask] = 1;
  std::vector<float> hp(10 * hm::kLatent);
  uint32_t hstat = 0, seq = 0;
  const std::vector<float> y = twin(e, l).y;
  hm::HostMoeConfig cfg;
  cfg.threads = 3;
  cfg.pin = true;   // auto_cpus: physical cores in the allowed set, spread over L3 domains
  cfg.isa = hm::best_isa();
  cfg.wait_us = 2000;
  {
    DoneLog log;
    hm::HostExpertWorkers w(cfg);
    hm::HostMoeJob j;
    j.mail = mail.data();
    j.seq = &seq;
    j.seq_value = 77;   // never written: timeout
    j.aq = l.q.data();
    j.ad = l.d.data();
    j.host = e.card.data();
    j.host_stride = e.card.size();
    j.down_off = hm::tensor_bytes(t);
    j.n_experts = 1;
    j.type = t;
    j.hp = hp.data();
    j.hstat = &hstat;
    j.done = on_done;
    j.ctx = &log;
    j.tag = 1;
    hstat = 0xDEADu;
    const double t0 = now_s();
    CHECK(w.post(j), "post");
    CHECK(w.wait_completed(1, 5000), "timeout job never completed");
    const double ms = 1e3 * (now_s() - t0);
    std::printf("protocol: timeout job answered after %.2f ms (deadline 2 ms): status %u, hstat 0x%x\n", ms, log.last.status, hstat);
    CHECK(log.last.status == hm::kTimeout && hstat == 0 && ms < 1000, "timeout: status %u hstat 0x%x after %.1f ms", log.last.status, hstat, ms);
    // 150 jobs through the ring (64 entries): post as fast as the ring takes them, serial word already there
    seq = 5;
    uint64_t posted = 1;
    for (int k = 0; k < 150; ++k) {
      j.seq_value = 5;
      j.tag = 2 + k;
      while (!w.post(j)) std::this_thread::yield();
      ++posted;
    }
    CHECK(w.wait_completed(posted, 20000), "ring jobs not completed (%llu of %llu)", static_cast<unsigned long long>(w.completed()),
          static_cast<unsigned long long>(posted));
    CHECK(log.calls.load() == 151 && log.order_errors.load() == 0 && log.last.status == hm::kOk && hstat == 1, "ring: calls %d order errors %d", log.calls.load(),
          log.order_errors.load());
    CHECK(count_diff_f(hp.data(), y.data(), hm::kLatent) == 0, "ring: partial differs");
    // back to back with DIFFERENT latents and outputs (a verify window's column jobs): job k + 1 must not overwrite the hidden
    // vectors that slower threads still read for job k (one shared set raced). Two missed slots per job (expert 0 twice).
    {
      constexpr int kB = 48;
      std::vector<Latent> lb;
      std::vector<std::vector<float>> yb, hb(kB, std::vector<float>(10 * hm::kLatent));
      std::vector<uint32_t> hsb(kB, 0);
      for (int k = 0; k < kB; ++k) {
        lb.push_back(make_latent(rng, false));
        yb.push_back(twin(e, lb.back()).y);
      }
      std::vector<uint32_t> mail2 = mail;
      mail2[1] = 0;
      mail2[21] = hm::kMiss;
      mail2[hm::kMailMissMask] = 3;
      for (int rnd = 0; rnd < 4; ++rnd) {
        for (int k = 0; k < kB; ++k) {
          j.mail = mail2.data();
          j.seq_value = 5;
          j.aq = lb[k].q.data();
          j.ad = lb[k].d.data();
          j.hp = hb[k].data();
          j.hstat = &hsb[k];
          j.tag = posted + 1;
          while (!w.post(j)) std::this_thread::yield();
          ++posted;
        }
        CHECK(w.wait_completed(posted, 20000), "back-to-back jobs not completed");
        int bad = 0;
        for (int k = 0; k < kB; ++k)
          bad += (hsb[k] != 3u) + count_diff_f(hb[k].data(), yb[k].data(), hm::kLatent) + count_diff_f(hb[k].data() + hm::kLatent, yb[k].data(), hm::kLatent);
        if (rnd == 0) std::printf("protocol: %d back-to-back jobs with different latents (x4 rounds): ", kB);
        std::printf("%d wrong%s", bad, rnd == 3 ? "\n" : ", ");
        CHECK(bad == 0, "back to back: %d wrong values (round %d)", bad, rnd);
      }
      j.aq = l.q.data();
      j.ad = l.d.data();
      j.hp = hp.data();
      j.hstat = &hstat;
      j.mail = mail.data();
    }
    const hm::HostMoeStats st = w.stats();
    std::printf("protocol: %llu jobs (%llu ok, %llu timeouts), %llu experts, mean compute %.0f us per job (1 MXFP4 expert, 3 threads)\n",
                static_cast<unsigned long long>(st.jobs), static_cast<unsigned long long>(st.ok), static_cast<unsigned long long>(st.timeouts),
                static_cast<unsigned long long>(st.experts), st.compute_us_sum / std::max<uint64_t>(1, st.ok));
  }
  {
    DoneLog log;
    hm::HostMoeConfig c2 = cfg;
    c2.wait_us = 1000000;
    hm::HostMoeJob j;
    {
      hm::HostExpertWorkers w(c2);
      j.mail = mail.data();
      j.seq = &seq;
      j.seq_value = 999;   // never
      j.aq = l.q.data();
      j.ad = l.d.data();
      j.host = e.card.data();
      j.host_stride = e.card.size();
      j.down_off = hm::tensor_bytes(t);
      j.n_experts = 1;
      j.type = t;
      j.hp = hp.data();
      j.hstat = &hstat;
      j.done = on_done;
      j.ctx = &log;
      j.tag = 1;
      hstat = 0xDEADu;
      w.post(j);
      j.tag = 2;
      w.post(j);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }   // destruction cancels both
    std::printf("protocol: destruction with 2 pending jobs: %d done() calls, last status %u, hstat 0x%x\n", log.calls.load(), log.last.status, hstat);
    CHECK(log.calls.load() == 2 && log.last.status == hm::kCancelled && hstat == 0, "cancel: calls %d status %u", log.calls.load(), log.last.status);
  }
}

}  // namespace

int main() {
  try {
    std::vector<hm::Isa> isas = {hm::Isa::Scalar};
    if (hm::avx512_available()) isas.push_back(hm::Isa::Avx512);
    else std::printf("note: no AVX-512 VNNI on this CPU (or build): scalar path only\n");
    std::printf("cpus for 6 workers: ");
    for (int c : hm::auto_cpus(6)) std::printf("%d ", c);
    std::printf("\n");
    std::mt19937_64 rng(0x6e63686fu);
    for (int t = 0; t < 4; ++t) test_kernels(t, isas, rng);
    test_workers(0, isas.back(), rng);
    test_workers(2, isas.back(), rng);
    test_protocol(rng);
    CHECK(hm::parse_cpu_list("3,4,5,11-13") == (std::vector<int>{3, 4, 5, 11, 12, 13}), "parse_cpu_list");
  } catch (const std::exception& e) {
    std::printf("FAIL: exception %s\n", e.what());
    return 1;
  }
  std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}
