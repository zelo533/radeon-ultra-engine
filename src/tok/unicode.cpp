// See unicode.hpp. Ported from llama.cpp src/unicode.cpp (MIT, commit b344b48).
#include "tok/unicode.hpp"

#include <array>
#include <cstring>
#include <mutex>

#include "tok/unicode_tables.inc"

namespace rue::tok::uni {

namespace {

constexpr uint32_t kMaxCpt = 0x110000;

struct ClassTable {
  std::vector<uint8_t> t;
  ClassTable() : t(kMaxCpt, 0) {
    constexpr size_t n = sizeof(kUnicodeClassRanges) / sizeof(kUnicodeClassRanges[0]);
    for (size_t i = 0; i < n; i++) {
      uint32_t first = kUnicodeClassRanges[i] & 0xFFFFFF;
      uint8_t bits = static_cast<uint8_t>(kUnicodeClassRanges[i] >> 24);
      uint32_t last = i + 1 < n ? (kUnicodeClassRanges[i + 1] & 0xFFFFFF) : kMaxCpt;
      for (uint32_t c = first; c < last; c++) t[c] = bits;
    }
  }
};

const ClassTable& class_table() {
  static const ClassTable table;
  return table;
}

struct ByteMap {
  std::array<uint32_t, 256> to_cpt;
  std::vector<int16_t> from_cpt;   // indexed by codepoint, -1 = none
  ByteMap() {
    int n = 0;
    for (int b = 0; b < 256; b++) {
      bool direct = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
      to_cpt[b] = direct ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + n++);
    }
    from_cpt.assign(512, -1);
    for (int b = 0; b < 256; b++) from_cpt[to_cpt[b]] = static_cast<int16_t>(b);
  }
};

const ByteMap& byte_map() {
  static const ByteMap m;
  return m;
}

}  // namespace

uint8_t classes(uint32_t cpt) { return cpt < kMaxCpt ? class_table().t[cpt] : 0; }

uint32_t byte_cpt(uint8_t b) { return byte_map().to_cpt[b]; }
int cpt_byte(uint32_t cpt) { return cpt < 512 ? byte_map().from_cpt[cpt] : -1; }

void append_utf8(std::string& out, uint32_t cpt) {
  if (cpt <= 0x7F) {
    out.push_back(static_cast<char>(cpt));
  } else if (cpt <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | ((cpt >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  } else if (cpt <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | ((cpt >> 12) & 0x0F)));
    out.push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | ((cpt >> 18) & 0x07)));
    out.push_back(static_cast<char>(0x80 | ((cpt >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cpt >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cpt & 0x3F)));
  }
}

void decode_utf8(std::string_view text, std::vector<uint32_t>& out) {
  out.clear();
  out.reserve(text.size());
  const uint8_t* s = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  size_t i = 0;
  while (i < n) {
    const uint8_t c = s[i];
    if (c < 0x80) {
      out.push_back(c);
      i += 1;
      continue;
    }
    auto cont = [&](size_t k) { return (s[i + k] & 0xC0) == 0x80; };
    uint32_t r = 0;
    size_t len = 0;
    if ((c & 0x40) == 0) {
      len = 0;   // a continuation byte where a character should start
    } else if ((c & 0x20) == 0) {
      if (i + 1 < n && cont(1)) {
        r = ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu);
        if (r >= 0x80) len = 2;
      }
    } else if ((c & 0x10) == 0) {
      if (i + 2 < n && cont(1) && cont(2)) {
        r = ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu);
        if (r >= 0x800) len = 3;
      }
    } else if ((c & 0x08) == 0) {
      if (i + 3 < n && cont(1) && cont(2) && cont(3)) {
        r = ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu);
        if (r >= 0x10000 && r <= 0x10FFFF) len = 4;
      }
    }
    if (len == 0) {
      out.push_back(0xFFFD);
      i += 1;
    } else {
      out.push_back(r);
      i += len;
    }
  }
}

void pretokenize_qwen35(const uint32_t* cp, size_t n, std::vector<uint32_t>& lengths) {
  lengths.clear();
  if (n == 0) return;
  const uint8_t* tab = class_table().t.data();
  constexpr uint8_t kValid = 16;   // "this position exists" (llama.cpp: as_uint() != 0)
  auto cls = [&](size_t pos) -> uint8_t { return pos < n ? static_cast<uint8_t>(tab[cp[pos]] | kValid) : 0; };
  auto lower = [](uint32_t c) -> uint32_t { return (c >= 'A' && c <= 'Z') ? c + 32 : c; };   // all that matters here
  constexpr uint32_t kOut = 0xFFFFFFFF;
  auto get = [&](size_t pos) -> uint32_t { return pos < n ? cp[pos] : kOut; };

  size_t prev_end = 0;
  auto add = [&](size_t end) -> size_t {
    size_t len = end - prev_end;
    if (len > 0) lengths.push_back(static_cast<uint32_t>(len));
    prev_end = end;
    return len;
  };
  constexpr uint8_t kLM = kLetter | kMark;
  constexpr uint8_t kNotSym = kSpace | kLetter | kMark | kNumber;

  size_t pos = 0;
  while (pos < n) {
    const uint32_t cpt = cp[pos];
    const uint8_t fl = cls(pos);

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cpt == '\'' && pos + 1 < n) {
      uint32_t c1 = lower(get(pos + 1));
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        pos += add(pos + 2);
        continue;
      }
      if (pos + 2 < n) {
        uint32_t c2 = lower(get(pos + 2));
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          pos += add(pos + 3);
          continue;
        }
      }
    }

    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (!(cpt == '\r' || cpt == '\n' || (fl & kNumber))) {
      if ((fl & kLM) || (cls(pos + 1) & kLM)) {
        pos++;
        while (cls(pos) & kLM) pos++;
        add(pos);
        continue;
      }
    }

    // \p{N}
    if (fl & kNumber) {
      pos++;
      add(pos);
      continue;
    }

    // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    uint8_t fl2 = (cpt == ' ') ? cls(pos + 1) : fl;
    if (!(fl2 & kNotSym) && (fl & kValid)) {
      pos += (cpt == ' ');
      while (!(fl2 & kNotSym) && fl2 != 0) fl2 = cls(++pos);
      uint32_t c2 = get(pos);
      while (c2 == '\r' || c2 == '\n') c2 = get(++pos);
      add(pos);
      continue;
    }

    size_t num_ws = 0;
    size_t last_end_rn = 0;
    while (cls(pos + num_ws) & kSpace) {
      uint32_t c2 = get(pos + num_ws);
      if (c2 == '\r' || c2 == '\n') last_end_rn = pos + num_ws + 1;
      num_ws++;
    }

    // \s*[\r\n]+
    if (last_end_rn > 0) {
      pos = last_end_rn;
      add(pos);
      continue;
    }
    // \s+(?!\S)
    if (num_ws > 1 && get(pos + num_ws) != kOut) {
      pos += num_ws - 1;
      add(pos);
      continue;
    }
    // \s+
    if (num_ws > 0) {
      pos += num_ws;
      add(pos);
      continue;
    }
    add(++pos);
  }
}

}  // namespace rue::tok::uni
