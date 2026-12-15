#include "draft/dflash2_trace.hpp"

#include <cstdio>
#include <cstring>

#include "common/common.hpp"

namespace rue::draft {

namespace {
struct Hdr {
  char magic[8];
  uint32_t n_tok, n_prompt, n_rows, flags, n_tap, d, r0, r1;
};
void wr(FILE* f, const void* p, size_t n) {
  if (n && std::fwrite(p, 1, n, f) != n) fail("d2cap: write failed");
}
void rd(FILE* f, void* p, size_t n) {
  if (n && std::fread(p, 1, n, f) != n) fail("d2cap: truncated file");
}
}  // namespace

void write_capture(const std::string& path, const Capture& c) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) fail("d2cap: cannot write %s", path.c_str());
  Hdr h{};
  std::memcpy(h.magic, "D2CAP001", 8);
  h.n_tok = static_cast<uint32_t>(c.tokens.size());
  h.n_prompt = c.n_prompt;
  h.n_rows = c.n_rows;
  h.flags = (c.has_a ? 1u : 0u) | (c.has_b ? 2u : 0u);
  h.n_tap = kTapLayers;
  h.d = kTapDim;
  wr(f, &h, sizeof h);
  wr(f, c.tokens.data(), c.tokens.size() * 4);
  wr(f, c.greedy.data(), c.greedy.size() * 4);
  wr(f, c.margin.data(), c.margin.size() * 4);
  if (c.has_a) wr(f, c.tap_a.data(), c.tap_a.size() * 4);
  if (c.has_b) wr(f, c.tap_b.data(), c.tap_b.size() * 4);
  std::fclose(f);
}

Capture read_capture(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("d2cap: cannot read %s", path.c_str());
  Hdr h;
  rd(f, &h, sizeof h);
  if (std::memcmp(h.magic, "D2CAP001", 8) != 0 || h.n_tap != kTapLayers || h.d != kTapDim) fail("d2cap: %s is not a capture file", path.c_str());
  Capture c;
  c.n_prompt = h.n_prompt;
  c.n_rows = h.n_rows;
  c.has_a = h.flags & 1u;
  c.has_b = h.flags & 2u;
  c.tokens.resize(h.n_tok);
  c.greedy.resize(h.n_rows);
  c.margin.resize(h.n_rows);
  rd(f, c.tokens.data(), c.tokens.size() * 4);
  rd(f, c.greedy.data(), c.greedy.size() * 4);
  rd(f, c.margin.data(), c.margin.size() * 4);
  const size_t n = static_cast<size_t>(h.n_rows) * kTapLayers * kTapDim;
  if (c.has_a) { c.tap_a.resize(n); rd(f, c.tap_a.data(), n * 4); }
  if (c.has_b) { c.tap_b.resize(n); rd(f, c.tap_b.data(), n * 4); }
  std::fclose(f);
  return c;
}

}  // namespace rue::draft
