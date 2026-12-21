// Radeon Ultra Engine: the pre-tokenizer of tokenizer.ggml.pre = "tekken" / "pixtral" / "tekken-num3" (Mistral's tekken
// vocabularies: Mistral Nemo, Pixtral, Mistral 5 Nano).
//
// Source: llama.cpp (MIT), src/llama-vocab.cpp (LLAMA_VOCAB_PRE_TYPE_TEKKEN, _TEKKEN_NUM3) and src/unicode.cpp
// (unicode_regex_split, unicode_regex_split_stl, unicode_regex_split_custom_digit), commit 77ea610b2 (the unicode code is
// byte-identical to b344b48). llama.cpp has no hand-written scanner for these expressions: it runs std::regex
// (ECMAScript, backtracking, first alternative that matches wins) over a "collapsed" copy of the text in which every
// codepoint >= 128 is replaced by one byte for its class. This file is our own scanner that gives the same pieces.
//
// The expression llama.cpp uses (tokenizer.json's, with the case classes rewritten as lookaheads):
//
//   P? U* W+ | P? U+ W* | [num3: N{1,3}(?=(?:N{3})*(?!N)) | N{1,2} |]  ?Q+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//
//   P = [^\r\n\p{L}\p{N}]      U = (?=[\p{L}\p{M}])[^a-z]      W = (?=[\p{L}\p{M}])[^A-Z]      Q = [^\s\p{L}\p{N}]
//
// What the collapsed text keeps (and so all that matters here): a codepoint below 128 is itself; above it is white space
// (byte 0x0B, so \s), a letter (any case: the collapsed bytes of Lu, Ll and Lo are all outside a-z and A-Z, so a non-ASCII
// letter is both U and W), a number, a mark (U and W, and P and Q as well), or anything else. Only letters carry case
// flags in llama.cpp's table, so the class bits of unicode_tables.inc decide every case. \s on bytes below 128 is the C
// locale's isspace: \t \n \v \f \r and space.
//
// "tekken" (and "pixtral") have no number alternatives: digits match nothing, so they are left between the matches,
// and a second expression (\p{N}, llama.cpp's unicode_regex_split_custom_digit) then cuts every number out on its own.
#include <cstdint>
#include <vector>

#include "tok/unicode.hpp"

namespace rue::tok::uni {

namespace {

// per-codepoint bits of the collapsed text
enum : uint8_t {
  kcL = 1,      // \p{L}
  kcM = 2,      // \p{M}
  kcN = 4,      // \p{N}
  kcS = 8,      // \s
  kcAU = 16,    // A-Z
  kcAL = 32,    // a-z
  kcRN = 64,    // \r or \n
  kcNL = 128,   // [\r\n/]
};

inline uint8_t tekken_class(uint32_t c) {
  if (c < 128) {
    if (c >= 'A' && c <= 'Z') return kcL | kcAU;
    if (c >= 'a' && c <= 'z') return kcL | kcAL;
    if (c >= '0' && c <= '9') return kcN;
    if (c == '\r' || c == '\n') return kcS | kcRN | kcNL;
    if (c == ' ' || (c >= 9 && c <= 13)) return kcS;
    if (c == '/') return kcNL;
    return 0;
  }
  const uint8_t b = classes(c);
  if (b & kSpace) return kcS;   // white space wins over the category (byte 0x0B)
  if (b & kLetter) return kcL;
  if (b & kNumber) return kcN;
  if (b & kMark) return kcM;
  return 0;
}

inline bool is_P(uint8_t k) { return !(k & (kcRN | kcL | kcN)); }
inline bool is_U(uint8_t k) { return (k & (kcL | kcM)) && !(k & kcAL); }
inline bool is_W(uint8_t k) { return (k & (kcL | kcM)) && !(k & kcAU); }
inline bool is_Q(uint8_t k) { return !(k & (kcS | kcL | kcN)); }
inline bool is_S(uint8_t k) { return k & kcS; }

}  // namespace

void pretokenize_tekken(const uint32_t* cp, size_t n, bool num3, std::vector<uint32_t>& lengths) {
  lengths.clear();
  if (n == 0) return;
  thread_local std::vector<uint8_t> kv;
  kv.resize(n);
  for (size_t i = 0; i < n; i++) kv[i] = tekken_class(cp[i]);
  const uint8_t* k = kv.data();

  auto run = [&](size_t p, bool (*pred)(uint8_t)) {
    size_t q = p;
    while (q < n && pred(k[q])) q++;
    return q - p;
  };

  size_t num_end = 0;   // end of the number run that `pos` is in (cached: the num3 lookahead would be quadratic)

  // The end of the match at p, or p when nothing matches there. Alternatives in order, each with ECMAScript's
  // backtracking order (greedy counts tried from the largest down).
  auto match = [&](size_t p) -> size_t {
    // P? U* W+   and   P? U+ W*
    for (int alt = 0; alt < 2; alt++) {
      for (int take_p = 1; take_p >= 0; take_p--) {
        if (take_p && !is_P(k[p])) continue;
        const size_t q = p + take_p;
        const size_t ku = run(q, is_U);
        if (alt == 0) {
          for (size_t j = ku + 1; j-- > 0;) {
            const size_t w = run(q + j, is_W);
            if (w >= 1) return q + j + w;
          }
        } else if (ku >= 1) {
          return q + ku + run(q + ku, is_W);
        }
      }
    }
    // \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))  |  \p{N}{1,2}
    if (num3 && (k[p] & kcN)) {
      if (num_end <= p) num_end = p + run(p, [](uint8_t x) { return (x & kcN) != 0; });
      const size_t r = num_end - p;
      for (size_t c = r < 3 ? r : 3; c >= 1; c--)
        if ((r - c) % 3 == 0) return p + c;
      return p + (r < 2 ? r : 2);   // not reached: one of 1..3 always leaves a multiple of 3
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
      size_t q = p;
      if (cp[q] == ' ' && q + 1 < n && is_Q(k[q + 1])) q++;
      if (is_Q(k[q])) {
        q += run(q, is_Q);
        while (q < n && (k[q] & kcNL)) q++;
        return q;
      }
    }
    if (is_S(k[p])) {
      const size_t e = p + run(p, is_S);
      // \s*[\r\n]+ : up to the last \r or \n of the white-space run
      for (size_t j = e; j-- > p;)
        if (k[j] & kcRN) return j + 1;
      // \s+(?!\S)
      if (e == n) return e;
      if (e - p >= 2) return e - 1;
      // \s+
      return e;
    }
    return p;
  };

  size_t pos = 0, gap = 0;
  while (pos < n) {
    const size_t end = match(pos);
    if (end == pos) {
      pos++;
      continue;
    }
    if (pos > gap) lengths.push_back(static_cast<uint32_t>(pos - gap));
    lengths.push_back(static_cast<uint32_t>(end - pos));
    pos = gap = end;
  }
  if (n > gap) lengths.push_back(static_cast<uint32_t>(n - gap));

  if (!num3) {
    // second expression \p{N}: every number codepoint becomes a piece of its own (llama.cpp tests the flag, not the
    // collapsed byte; for numbers both agree)
    std::vector<uint32_t> out;
    out.reserve(lengths.size());
    size_t start = 0;
    for (uint32_t len : lengths) {
      size_t prev = start;
      for (size_t i = start; i < start + len; i++) {
        if (classes(cp[i]) & kNumber) {
          if (i > prev) out.push_back(static_cast<uint32_t>(i - prev));
          out.push_back(1);
          prev = i + 1;
        }
      }
      if (start + len > prev) out.push_back(static_cast<uint32_t>(start + len - prev));
      start += len;
    }
    lengths.swap(out);
  }
}

}  // namespace rue::tok::uni
