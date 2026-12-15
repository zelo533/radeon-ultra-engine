// Tests of the shared kernel-test helpers: the act32 activation format and the oracle fixture reader.
#include <sys/stat.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"

using namespace rue;
using namespace rue::kernels;

static int g_bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_bad;
  }
}

int main() {
  // act32: quantise, validate, reconstruct
  std::mt19937 rng(1234);
  std::normal_distribution<float> dist(0.0f, 3.0f);
  std::vector<float> v(32 * 9);
  for (float& x : v) x = dist(rng);
  for (int i = 32; i < 64; ++i) v[i] = 0.0f;            // an all-zero block
  v[64] = 1e-30f;                                        // a block with a tiny maximum
  for (int i = 65; i < 96; ++i) v[i] = 0.0f;
  Act32 a = act32_quantize(v.data(), v.size());
  check(a.q.size() == v.size() && a.d.size() == v.size() / 32 && a.s.size() == v.size() / 16, "act32 array sizes");
  std::string why;
  check(act32_valid(v.data(), v.size(), a.q.data(), a.d.data(), a.s.data(), &why), ("act32 self-valid: " + why).c_str());
  check(a.d[1] == 0.0f, "zero block has d = 0");
  std::vector<float> back(v.size());
  act32_dequantize(a, back.data());
  double worst = 0.0;
  for (size_t i = 0; i < v.size(); ++i) worst = std::fmax(worst, std::fabs(back[i] - v[i]) / (a.d[i / 32] > 0 ? a.d[i / 32] : 1.0));
  check(worst <= 0.5001, "reconstruction within half a step");
  bool any127 = false;
  for (size_t b = 0; b < v.size() / 32; ++b) {
    if (a.d[b] == 0.0f) continue;
    int m = 0;
    for (int i = 0; i < 32; ++i) m = std::max(m, std::abs(static_cast<int>(a.q[32 * b + i])));
    any127 = any127 || m == 127;
    check(m == 127, "the largest magnitude of a block quantises to 127");
  }
  check(any127, "some block is non-zero");
  // a corrupted encoding is rejected
  Act32 c = a;
  c.q[5] = static_cast<int8_t>(c.q[5] > 0 ? c.q[5] - 3 : c.q[5] + 3);
  check(!act32_valid(v.data(), v.size(), c.q.data(), c.d.data(), c.s.data(), nullptr), "corrupted q is rejected");
  Act32 e = a;
  e.s[0] += 1;
  check(!act32_valid(v.data(), v.size(), e.q.data(), e.d.data(), e.s.data(), nullptr), "corrupted sum is rejected");
  bool threw = false;
  try {
    act32_quantize(v.data(), 33);
  } catch (const Error&) {
    threw = true;
  }
  check(threw, "length not a multiple of 32 throws");

  // oracle fixtures (only where the dumps exist)
  const std::string root = oracle_root();
  struct stat st;
  const std::string dir = root + "/acts/short24";
  if (!root.empty() && ::stat((dir + "/index.tsv").c_str(), &st) == 0) {
    OracleSet set(dir);
    check(set.nodes().size() > 1000, "oracle index has rows");
    const OracleNode& n = set.get(0, "ple_embd");
    check(n.n_elements() == 2048, "ple_embd has 2048 elements");
    if (n.has_data()) {
      std::vector<float> x = set.load_f32(n);
      double sum = 0.0;
      for (float f : x) sum += f;
      check(std::isfinite(sum) && x.size() == 2048, "ple_embd data loads");
      std::printf("oracle: %zu nodes, ple_embd sum %.6f\n", set.nodes().size(), sum);
    } else {
      std::printf("oracle: ple_embd indexed without data (%s)\n", n.note.c_str());
    }
    threw = false;
    try {
      set.get(0, "no_such_node_name");
    } catch (const Error&) {
      threw = true;
    }
    check(threw, "missing node throws");
  } else {
    std::printf("oracle fixtures not present: skipped that part\n");
  }

  if (g_bad) return 1;
  std::puts("kernels support: ok");
  return 0;
}
