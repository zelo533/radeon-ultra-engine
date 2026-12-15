// Unit tests of the shortlist head model (no model files).
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "draft/mtp_shortlist.hpp"

using namespace rue::draft;
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL line %d: %s  ", __LINE__, #c); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

int main() {
  const int V = 1000;
  // static list: ranked first, then ascending fillers
  auto st = make_static_list(V, 10, {500, 7, 500, 2000, -3, 9});
  CHECK(st.size() == 10 && st[0] == 500 && st[1] == 7 && st[2] == 9 && st[3] == 0 && st[4] == 1 && st[5] == 2 && st[9] == 6, "static list order");

  Shortlist sl(V, st, 4);
  CHECK(sl.static_size() == 10 && sl.size() == 10, "sizes");
  CHECK(sl.contains(500) && sl.contains(9) && !sl.contains(10) && !sl.contains(999), "membership");
  // ring: FIFO of unseen non-static tokens, static tokens never enter, repeated tokens do not refresh
  sl.observe(500); sl.observe(10); sl.observe(10);
  CHECK(sl.ring_size() == 1 && sl.contains(10), "ring 1");
  sl.observe(11); sl.observe(12); sl.observe(13);
  CHECK(sl.ring_size() == 4 && sl.contains(10) && sl.contains(13), "ring full");
  sl.observe(14);   // overwrites the oldest (10)
  CHECK(sl.ring_size() == 4 && !sl.contains(10) && sl.contains(14) && sl.contains(11), "ring evicts the oldest");
  sl.reset_ring();
  CHECK(sl.ring_size() == 0 && !sl.contains(14) && sl.contains(500), "reset keeps the static list");

  // top over members vs brute force
  std::mt19937 rng(3);
  std::vector<float> lg(V);
  for (int trial = 0; trial < 50; ++trial) {
    for (auto& v : lg) v = static_cast<float>(static_cast<int>(rng() % 2000) - 1000) / 100.0f;   // many ties on purpose
    sl.reset_ring();
    for (int k = 0; k < 6; ++k) sl.observe(static_cast<int32_t>(rng() % V));
    HeadTop t = sl.top(lg.data());
    int best = -1, second = -1;
    for (int i = 0; i < V; ++i) {
      if (!sl.contains(i)) continue;
      if (best < 0 || lg[i] > lg[best]) { second = best; best = i; }
      else if (second < 0 || lg[i] > lg[second]) second = i;
    }
    CHECK(t.id == best && t.id2 == second, "trial %d: top %d/%d vs brute %d/%d", trial, t.id, t.id2, best, second);
    double s = 0;
    for (int i = 0; i < V; ++i) if (sl.contains(i)) s += std::exp(static_cast<double>(lg[i]) - lg[best]);
    CHECK(std::fabs(t.lse - (lg[best] + std::log(s))) < 1e-9, "lse");
    HeadTop f = head_top_full(lg.data(), V);
    int fb = 0;
    for (int i = 1; i < V; ++i) if (lg[i] > lg[fb]) fb = i;
    CHECK(f.id == fb && f.margin() >= 0, "full head");
  }
  if (g_fail) { std::fprintf(stderr, "mtp_shortlist_test: %d failures\n", g_fail); return 1; }
  std::printf("mtp_shortlist_test: ok\n");
  return 0;
}
