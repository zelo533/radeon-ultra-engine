#include "engine/kv_cache.hpp"

#include <cstring>

#include "common/common.hpp"

namespace rue::engine {

using namespace kernels::kvf;

const char* kv_fmt_name(Fmt f) { return f == F16 ? "f16" : f == Q8 ? "q8" : f == Q4 ? "q4" : "nvfp4"; }

KvFmt parse_kv_format(const std::string& text) {
  std::string s = text;
  if (s == "auto" || s.empty()) {
    s = env_str("RUE_KV");   // a malformed value fails below, at start
    if (s == "auto" || s.empty()) return KvFmt{};
  }
  int rot = -1;   // -1: the default of the format
  auto strip = [&](const char* suf, int v) {
    const std::string x = suf;
    if (s.size() > x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0) { s.resize(s.size() - x.size()); rot = v; }
  };
  strip("-norot", 0);
  strip("-rot", 1);
  KvFmt f;
  if (s == "f16") f = {F16, F16, false};
  else if (s == "q8") f = {Q8, Q8, true};
  else if (s == "q8q4") f = {Q8, Q4, true};
  else if (s == "nvfp4") f = {NVFP4, NVFP4, true};
  else fail("kv cache format '%s': expected f16, q8, q8q4, nvfp4 (optionally with -norot / -rot) or auto", text.c_str());
  if (rot >= 0) f.rot = rot != 0;
  return f;
}

std::string kv_format_name(const KvFmt& f) {
  const char* base = f.k == F16 && f.v == F16 ? "f16" : f.k == Q8 && f.v == Q8 ? "q8" : f.k == Q8 && f.v == Q4 ? "q8q4" : f.k == NVFP4 && f.v == NVFP4 ? "nvfp4" : "custom";
  const bool def = f.k == F16 && f.v == F16 ? false : true;   // the default rotation of the format
  std::string s = base;
  if (f.rot != def) s += f.rot ? "-rot" : "-norot";
  return s;
}

void kv_check_cells(uint32_t cells) {
  if (cells > kMaxCells) fail("context of %u tokens is not supported: at most %u cells (idx_select with 32 scores per thread covers 32,768 blocks)", cells, kMaxCells);
}

std::vector<uint16_t> kv_read_f16(const vk::Allocation& a, Fmt f, uint64_t cell0, uint64_t n) {
  std::vector<uint16_t> out(static_cast<size_t>(n) * 512);
  if (!n) return out;
  if (f == F16) {
    a.download(out.data(), out.size() * 2, static_cast<size_t>(cell0) * 1024);
    return out;
  }
  const uint64_t b0 = cell0 / 4, b1 = (cell0 + n + 3) / 4;
  std::vector<uint8_t> blocks(static_cast<size_t>(b1 - b0) * block_bytes(f));
  a.download(blocks.data(), blocks.size(), static_cast<size_t>(b0 * block_bytes(f)));
  for (uint64_t c = 0; c < n; ++c)
    for (uint32_t h = 0; h < 2; ++h)
      for (uint32_t i = 0; i < 256; ++i) out[(static_cast<size_t>(c) * 2 + h) * 256 + i] = dequant_f16(f, blocks.data(), (cell0 - b0 * 4) + c, h, i);
  return out;
}

std::vector<uint8_t> kv_read_raw(const vk::Allocation& a, Fmt f, uint64_t cell0, uint64_t n) {
  if (f == F16) {
    std::vector<uint8_t> out(static_cast<size_t>(n) * 1024);
    if (n) a.download(out.data(), out.size(), static_cast<size_t>(cell0) * 1024);
    return out;
  }
  std::vector<uint8_t> out(static_cast<size_t>(n) * record_bytes(f));
  if (!n) return out;
  const uint64_t b0 = cell0 / 4, b1 = (cell0 + n + 3) / 4;
  std::vector<uint8_t> blocks(static_cast<size_t>(b1 - b0) * block_bytes(f));
  a.download(blocks.data(), blocks.size(), static_cast<size_t>(b0 * block_bytes(f)));
  const uint8_t* base = blocks.data();
  const uint32_t vb = value_bytes(f);
  for (uint64_t c = 0; c < n; ++c) {
    uint8_t* o = &out[static_cast<size_t>(c) * record_bytes(f)];
    for (uint32_t h = 0; h < 2; ++h) {
      std::memcpy(o + h * vb, base + value_offset(f, cell0 - b0 * 4 + c, h), vb);
      std::memcpy(o + 2 * vb + h * 16, base + scale_offset(f, cell0 - b0 * 4 + c, h), 16);
    }
  }
  return out;
}

}  // namespace rue::engine
