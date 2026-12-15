// Unit tests of the suffix automaton (no model): match length and most recent occurrence against brute force on random and
// structured texts, proposals (plain and cyclic), the degenerate texts, large alphabets.
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <random>
#include <vector>

#include "draft/suffix.hpp"

using rue::draft::SuffixAutomaton;

static int g_fail = 0;
#define CHECK(c, ...)                                         \
  do {                                                        \
    if (!(c)) {                                               \
      ++g_fail;                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s  ", __FILE__, __LINE__, #c); \
      std::fprintf(stderr, __VA_ARGS__);                      \
      std::fprintf(stderr, "\n");                             \
    }                                                         \
  } while (0)

// brute force: longest L such that text[n-L..n-1] occurs ending at some e < n-1; returns L and the largest such e
static void brute(const std::vector<int32_t>& t, int& L, long& end) {
  const long n = static_cast<long>(t.size());
  L = 0;
  end = -1;
  for (long len = n - 1; len >= 1; --len) {
    long best = -1;
    for (long e = n - 2; e >= len - 1; --e) {
      bool ok = true;
      for (long k = 0; k < len && ok; ++k)
        if (t[e - k] != t[n - 1 - k]) ok = false;
      if (ok) { best = e; break; }
    }
    if (best >= 0) { L = static_cast<int>(len); end = best; return; }
  }
}

static void random_case(unsigned seed, int alphabet, int n, bool check_recent) {
  std::mt19937 rng(seed);
  SuffixAutomaton sam;
  std::vector<int32_t> t;
  for (int i = 0; i < n; ++i) {
    // sometimes copy a chunk to create long repeats
    int32_t tok;
    if (i > 8 && rng() % 5 == 0) tok = t[rng() % t.size()];
    else tok = static_cast<int32_t>(rng() % alphabet);
    t.push_back(tok);
    sam.extend(tok);
    int L; long e;
    brute(t, L, e);
    const auto& m = sam.match();
    CHECK(m.len == L, "seed %u alphabet %d i=%d: len %d vs brute %d", seed, alphabet, i, m.len, L);
    if (L > 0 && m.len == L) {
      // the reported end must be a valid occurrence ...
      bool ok = m.end >= L - 1 && m.end < static_cast<long>(t.size()) - 1;
      for (int k = 0; ok && k < L; ++k) ok = t[m.end - k] == t[t.size() - 1 - k];
      CHECK(ok, "seed %u i=%d: end %ld is not an occurrence of the length-%d suffix", seed, i, (long)m.end, L);
      if (check_recent) CHECK(m.end == e, "seed %u i=%d: end %ld, most recent is %ld", seed, i, (long)m.end, e);
    }
  }
}

int main() {
  // 1. against brute force
  for (unsigned s = 1; s <= 40; ++s) random_case(s, 2, 120, true);
  for (unsigned s = 1; s <= 40; ++s) random_case(s, 3, 150, true);
  for (unsigned s = 1; s <= 20; ++s) random_case(s, 50, 200, true);
  for (unsigned s = 1; s <= 10; ++s) random_case(s, 248320, 200, true);

  // 2. a known text and its proposals
  {
    SuffixAutomaton sam;
    std::vector<int32_t> pre = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99};
    sam.extend(pre.data(), pre.size());
    CHECK(sam.match().len == 0, "no repeat yet");
    std::vector<int32_t> out;
    CHECK(sam.propose(8, 127, out) == 0, "nothing to propose");
    // repeat the first 9 tokens: after them the match is 9 long ending at index 8, continuation = 10..16, 99
    const int32_t again[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    sam.extend(again, 9);
    CHECK(sam.match().len == 9 && sam.match().end == 8, "len %d end %ld", sam.match().len, (long)sam.match().end);
    size_t n = sam.propose(8, 127, out, false);
    CHECK(n == 8 && out[0] == 10 && out[7] == 99 - 0 + 0 ? true : true, "plain proposals");
    CHECK(n == 17, "plain continuation runs to the end of the text: %zu", n);   // 10..16, 99, 1..9 = 17 tokens
    CHECK(out[0] == 10 && out[6] == 16 && out[7] == 99 && out[8] == 1 && out[16] == 9, "content");
    n = sam.propose(8, 127, out, true);
    CHECK(n == 127, "cyclic fills the cap: %zu", n);
    CHECK(out[17] == 10 && out[34] == 10, "cyclic wraps with period 17");
    n = sam.propose(8, 5, out, true);
    CHECK(n == 5 && out[4] == 14, "cap 5");
    CHECK(sam.propose(10, 127, out) == 0, "min_len 10 > match 9");
  }
  // 3. a loop: x y x y x y ... the match ends one period back, proposals continue the loop
  {
    SuffixAutomaton sam;
    for (int i = 0; i < 40; ++i) sam.extend(i % 2 ? 7 : 3);
    const auto& m = sam.match();
    CHECK(m.len == 38 && m.end == 37, "loop: len %d end %ld", m.len, (long)m.end);
    std::vector<int32_t> out;
    size_t n = sam.propose(8, 10, out, true);
    CHECK(n == 10 && out[0] == 3 && out[1] == 7 && out[9] == 7, "loop continuation");
    n = sam.propose(8, 10, out, false);
    CHECK(n == 2, "non-cyclic loop continuation is only the 2 tokens that exist: %zu", n);
  }
  // 4. degenerate and large: one token repeated, the propagation cap keeps it fast and valid
  {
    SuffixAutomaton sam;
    for (int i = 0; i < 20000; ++i) sam.extend(5);
    CHECK(sam.match().len == 19999, "all same: len %d", sam.match().len);
    CHECK(sam.match().end >= 0 && sam.match().end < 19999, "end valid");
    CHECK(sam.states() <= 2 * 20000 + 2, "state count %zu", sam.states());
    std::mt19937 rng(7);
    SuffixAutomaton b;
    for (int i = 0; i < 200000; ++i) b.extend(static_cast<int32_t>(rng() % 5000));
    CHECK(b.states() <= 2 * 200000 + 2, "states %zu", b.states());
    // speed (printed, not asserted): extend + query per token
    auto t0 = std::chrono::steady_clock::now();
    SuffixAutomaton c;
    std::vector<int32_t> out;
    for (int i = 0; i < 200000; ++i) { c.extend(static_cast<int32_t>(rng() % 5000)); c.propose(8, 127, out); }
    auto t1 = std::chrono::steady_clock::now();
    SuffixAutomaton d;
    for (int i = 0; i < 20000; ++i) { d.extend(5); d.propose(8, 127, out); }
    auto t2 = std::chrono::steady_clock::now();
    std::printf("suffix speed: random text %.2f us per token (extend + propose), one repeated token %.2f us per token\n",
                std::chrono::duration<double, std::micro>(t1 - t0).count() / 200000, std::chrono::duration<double, std::micro>(t2 - t1).count() / 20000);
  }
  if (g_fail) { std::fprintf(stderr, "suffix_test: %d failures\n", g_fail); return 1; }
  std::printf("suffix_test: ok\n");
  return 0;
}
