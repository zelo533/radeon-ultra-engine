// CkptTable (nc_ckpt.hpp): which checkpoint a new prompt restores, which one a new checkpoint replaces.
#include <algorithm>
#include <cstdio>
#include <vector>

#include "nc/nc_ckpt.hpp"

using rue::nc::CkptTable;

static int failures = 0;
#define CHECK(c, ...)                                  \
  do {                                                 \
    if (!(c)) {                                        \
      ++failures;                                      \
      std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

static std::vector<int> positions(const CkptTable& t) {
  std::vector<int> v;
  for (int i = 0; i < t.slots(); ++i)
    if (t.pos(i) >= 0) v.push_back(t.pos(i));
  std::sort(v.begin(), v.end());
  return v;
}

int main() {
  {   // no slots: nothing is ever kept
    CkptTable t(0);
    CHECK(t.acquire(100) == -1 && t.find(1000) == -1 && t.count() == 0, "empty table");
  }
  {   // find: deepest at or below the limit
    CkptTable t(4);
    t.acquire(100), t.acquire(500), t.acquire(900);
    CHECK(t.pos(t.find(1000)) == 900, "deepest");
    CHECK(t.pos(t.find(899)) == 500, "below 900");
    CHECK(t.pos(t.find(500)) == 500, "limit is inclusive");
    CHECK(t.find(99) == -1, "nothing below 100");
    CHECK(t.find(0) == -1, "limit 0");
  }
  {   // the same position takes the same slot; a free slot before an eviction; position 0 is refused
    CkptTable t(3);
    const int a = t.acquire(10), b = t.acquire(20);
    CHECK(a != b && t.acquire(10) == a && t.count() == 2, "same position, same slot");
    CHECK(t.acquire(0) == -1 && t.acquire(-5) == -1, "positions below 1");
    t.acquire(30);
    CHECK(t.count() == 3, "full");
  }
  {   // drop_above: a restore to q forgets the checkpoints above it
    CkptTable t(4);
    t.acquire(100), t.acquire(200), t.acquire(300);
    t.drop_above(250);
    CHECK((positions(t) == std::vector<int>{100, 200}), "dropped 300");
    t.drop_above(200);
    CHECK((positions(t) == std::vector<int>{100, 200}), "200 stays at q = 200");
    t.clear();
    CHECK(t.count() == 0, "cleared");
  }
  {   // eviction, 4 slots (one anchor, one recent): the checkpoint whose removal opens the smallest gap goes, the higher one on a tie
    CkptTable t(4);
    for (int p : {4096, 8192, 12288, 12400}) t.acquire(p);
    t.acquire(16384);   // 8192 -> merged gap 8192, 12288 -> 4208 (12400 is recent): 12288 goes
    CHECK((positions(t) == std::vector<int>{4096, 8192, 12400, 16384}), "evicted 12288");
    t.acquire(16500);   // 8192 -> 8304, 12400 -> 8192 (16384 is recent): 12400 goes
    CHECK((positions(t) == std::vector<int>{4096, 8192, 16384, 16500}), "evicted 12400");
    t.acquire(30000);   // 8192 -> 12288, 16384 -> 8308: 16384 goes; the anchor 4096 and the recent 16500 stay
    CHECK((positions(t) == std::vector<int>{4096, 8192, 16500, 30000}), "evicted 16384");
  }
  {   // a long read with a checkpoint every 4096 tokens and 8 slots: two anchors, two recent, an even spread between
    CkptTable t(8);
    for (int k = 1; k <= 30; ++k) t.acquire(4096 * k);
    CHECK((positions(t) == std::vector<int>{1 * 4096, 2 * 4096, 10 * 4096, 15 * 4096, 23 * 4096, 28 * 4096, 29 * 4096, 30 * 4096}), "spread");
  }
  {   // a chat: turn ends ~1,100 tokens apart after a 10k system prompt + first prompt, 8 slots: the anchors and the last three turn ends
    CkptTable t(8);
    for (int p : {4096, 8192, 10000}) t.acquire(p);
    std::vector<int> ends{10000};
    int last = 10000;
    for (int i = 0; i < 14; ++i) {
      last += 1100 + i * 37;
      ends.push_back(last);
      t.acquire(last);
    }
    const size_t n = ends.size();
    CHECK(t.pos(t.find(ends[n - 1])) == ends[n - 1], "the newest turn end is kept");
    CHECK(t.pos(t.find(ends[n - 1] - 1)) == ends[n - 2], "and the one before");
    CHECK(t.pos(t.find(ends[n - 2] - 1)) == ends[n - 3], "and the one before that");
    CHECK(t.pos(t.find(5000)) == 4096 && t.pos(t.find(9000)) == 8192, "the anchors are kept");
    CHECK(t.count() == 8, "full");
  }
  {   // fewer than 4 slots: no anchor; 3 slots keep the last one
    CkptTable t(3);
    for (int p : {10761, 10848, 10984, 11012}) t.acquire(p);
    CHECK((positions(t) == std::vector<int>{10761, 10984, 11012}), "3 slots: 10848 goes (smallest merged gap)");
    CHECK(t.pos(t.find(11011)) == 10984 && t.pos(t.find(20000)) == 11012, "latest tips");
    CkptTable one(1);
    one.acquire(100), one.acquire(200);
    CHECK((positions(one) == std::vector<int>{200}), "one slot holds the newest");
  }
  {   // common_prefix
    std::vector<int32_t> a{1, 2, 3, 4, 5};
    const int32_t b[] = {1, 2, 3, 9, 5, 6};
    CHECK(rue::nc::common_prefix(a, b, 6, 100) == 3, "diverges at 3");
    CHECK(rue::nc::common_prefix(a, b, 6, 2) == 2, "limit");
    CHECK(rue::nc::common_prefix(a, b, 2, 100) == 2, "shorter new prompt");
    CHECK(rue::nc::common_prefix({}, b, 6, 100) == 0, "empty card");
  }
  std::printf(failures ? "nc_ckpt: %d FAILED\n" : "nc_ckpt: all passed\n", failures);
  return failures ? 1 : 0;
}
