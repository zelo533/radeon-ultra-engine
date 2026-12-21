// Radeon Ultra Engine: byte-level BPE tokenizer for Qwen4 (GGUF tokenizer.ggml.model = "gpt2", pre = "qwen4") and for
// Mistral's tekken vocabularies (pre = "tekken", "pixtral", "tekken-num3"; Mistral 5 Nano is "tekken-num3").
//
// Behaves like llama.cpp's llama_vocab (src/llama-vocab.cpp, b344b48): the same ids for every input, including
// invalid UTF-8. See src/tok/README.md for what is and is not reproduced.
//
//   rue::tok::Tokenizer tk = rue::tok::Tokenizer::load(gguf_file);
//   std::vector<int32_t> ids = tk.encode("Hello, world", /*parse_special=*/false);
//   std::string text = tk.decode(ids);
//
// Thread safety: every const method may be called from several threads at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "gguf/gguf.hpp"

namespace rue::tok {

using Id = int32_t;
constexpr Id kNoToken = -1;

// Token types as stored in tokenizer.ggml.token_type (llama.cpp LLAMA_TOKEN_TYPE_*).
enum class TokenType : int32_t { Undefined = 0, Normal = 1, Unknown = 2, Control = 3, UserDefined = 4, Unused = 5, Byte = 6 };

// What a tokenizer is built from. The GGUF loader fills this from the file; the unit tests write it by hand.
struct Spec {
  std::vector<std::string> tokens;
  std::vector<int32_t> types;            // empty = all Normal
  std::vector<std::string> merges;       // "left right" in byte-encoded (GPT-2) spelling, in rank order
  bool ignore_merges = true;             // a pre-token that is a vocabulary entry is emitted without merging
  std::string pre = "qwen4";             // "qwen4" (ignore_merges), "qwen35", "tekken" / "pixtral" / "tekken-num3" (ignore_merges, BOS)
  Id eos = kNoToken;
  Id pad = kNoToken;
  bool add_bos = false;
  Id bos = kNoToken;
  bool add_eos = false;
};

class Tokenizer {
 public:
  static Tokenizer load(const gguf::File& file);   // throws rue::Error
  static Tokenizer build(const Spec& spec);        // throws rue::Error
  Tokenizer(Tokenizer&&) noexcept;
  Tokenizer& operator=(Tokenizer&&) noexcept;
  ~Tokenizer();

  size_t n_vocab() const;
  Id find(std::string_view token_text) const;      // exact vocabulary spelling (byte-encoded form), kNoToken if absent
  std::string_view text(Id id) const;              // the vocabulary spelling (GPT-2 byte-encoded for normal tokens)
  TokenType type(Id id) const;
  bool is_control(Id id) const;                    // control, unknown or user-defined: matched in text when parse_special
  bool is_eog(Id id) const;                        // end of generation: EOS, and by text <|im_end|>, <|endoftext|> (qwen) or </s> (tekken)
  Id eos() const;
  Id pad() const;
  Id bos() const;
  bool add_bos() const;
  bool add_eos() const;

  // Text -> ids. parse_special: control tokens written in the text ("<|im_start|>") become their id (user-defined
  // tokens are always parsed). add_special: add BOS/EOS when the model says so (Qwen4: never; tekken: BOS).
  // The append form adds to `out`.
  std::vector<Id> encode(std::string_view text, bool parse_special, bool add_special = false) const;
  void encode(std::string_view text, bool parse_special, std::vector<Id>& out, bool add_special = false) const;

  // Ids -> bytes. special=true writes control tokens as their text, false skips them (llama.cpp token_to_piece).
  // The bytes are what the tokens stand for: a lone token can end inside a UTF-8 character; use Detokenizer
  // when the pieces are shown to somebody one by one.
  std::string decode(const Id* ids, size_t n, bool special = true) const;
  std::string decode(const std::vector<Id>& ids, bool special = true) const { return decode(ids.data(), ids.size(), special); }
  void decode_to(std::string& out, Id id, bool special = true) const;   // appends the piece of one token
  std::string_view piece(Id id) const;                                   // the bytes of a token, specials as text

 private:
  Tokenizer();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Streaming detokenizer: push() takes generated ids and returns the text that is complete so far, always valid
// UTF-8: bytes of an unfinished character are held back until the next push; bytes that cannot be part of any valid
// sequence come out as U+FFFD. finish() releases what is still held back (as U+FFFD).
class Detokenizer {
 public:
  explicit Detokenizer(const Tokenizer& tk, bool special = false) : tk_(&tk), special_(special) {}
  std::string push(Id id);
  std::string push(const Id* ids, size_t n);
  std::string finish();
  size_t pending_bytes() const { return pending_.size(); }
  void reset() { pending_.clear(); }

 private:
  std::string take_complete();
  const Tokenizer* tk_;
  bool special_;
  std::string pending_;
};

// UTF-8 helpers shared with the chat code.
// Length of the longest prefix of s made of whole valid characters, and in `incomplete` the number of trailing bytes
// that are the start of a valid character (0..3) rather than an error.
size_t utf8_valid_prefix(std::string_view s, size_t* incomplete = nullptr);

}  // namespace rue::tok
