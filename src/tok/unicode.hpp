// Radeon Ultra Engine: the Unicode pieces of the tokenizer (UTF-8 decoding the way llama.cpp does it, the four
// character classes of the pre-tokenizer, the GPT-2 byte <-> character map, the pre-tokenizer itself).
//
// Everything here reproduces llama.cpp (MIT, src/unicode.cpp at b344b48) including its quirks, because the goal is
// the same token ids as llama.cpp for every input, valid UTF-8 or not.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rue::tok::uni {

// Class bits of a codepoint (table: unicode_tables.inc, Unicode 15.1 as llama.cpp has it).
enum : uint8_t { kNumber = 1, kLetter = 2, kMark = 4, kSpace = 8 };
uint8_t classes(uint32_t cpt);   // 0 for any other codepoint (and for cpt >= 0x110000)

// llama.cpp's unicode_cpts_from_utf8: valid sequences decode to their codepoint (surrogates are accepted, overlong
// forms and values above 0x10FFFF are not); every byte that does not start a valid sequence becomes U+FFFD
// and decoding resumes at the next byte.
void decode_utf8(std::string_view text, std::vector<uint32_t>& out);
inline std::vector<uint32_t> decode_utf8(std::string_view text) {
  std::vector<uint32_t> v;
  decode_utf8(text, v);
  return v;
}
void append_utf8(std::string& out, uint32_t cpt);   // 1..4 bytes; cpt <= 0x10FFFF

// GPT-2 byte <-> character map: byte b is written as the codepoint byte_cpt(b) (printable bytes map to
// themselves, the others to 256, 257, ...).
uint32_t byte_cpt(uint8_t b);
int cpt_byte(uint32_t cpt);   // -1 when cpt is not one of the 256 characters

// The pre-tokenizer of tokenizer.ggml.pre = "qwen4" / "qwen35" (llama.cpp unicode_regex_split_custom_qwen35):
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// cpts in, lengths (in codepoints) of the successive pieces out; they add up to cpts.size().
void pretokenize_qwen35(const uint32_t* cpts, size_t n, std::vector<uint32_t>& lengths);

// The pre-tokenizer of tokenizer.ggml.pre = "tekken" / "pixtral" (num3 = false: every digit alone) and "tekken-num3"
// (num3 = true: digit runs in right-aligned groups of three), in pretok_tekken.cpp. Same contract as above.
void pretokenize_tekken(const uint32_t* cpts, size_t n, bool num3, std::vector<uint32_t>& lengths);

}  // namespace rue::tok::uni
