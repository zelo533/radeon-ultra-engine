// Byte-level BPE tokenizer. The algorithm and its quirks follow llama.cpp (MIT, src/llama-vocab.cpp at b344b48):
// special-token partition, pre-tokenizer, "ignore_merges", bigram merging by rank, byte fallback for symbols that
// are not vocabulary entries. The data structures are our own (flat hash tables, no per-word allocations).
// The tekken pre-tokenizer is in pretok_tekken.cpp (llama.cpp 77ea610b2, same tokenizer code as b344b48 otherwise).
#include "tok/tokenizer.hpp"

#include <algorithm>
#include <cstring>

#include "tok/unicode.hpp"

namespace rue::tok {

namespace {

// llama.cpp's token attributes (llama_token_attr), the subset that matters here
enum Attr : uint8_t { kAttrUnknown = 1, kAttrUnused = 2, kAttrNormal = 4, kAttrControl = 8, kAttrUser = 16, kAttrByte = 32 };

inline uint64_t mix64(uint64_t h) {
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ULL;
  h ^= h >> 32;
  return h;
}

inline uint64_t hash_bytes(const char* p, size_t n) {
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ (n * 0xC2B2AE3D27D4EB4FULL);
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    h = (h ^ v) * 0xFF51AFD7ED558CCDULL;
    h ^= h >> 29;
    p += 8;
    n -= 8;
  }
  uint64_t v = 0;
  if (n) std::memcpy(&v, p, n);
  h = (h ^ v) * 0xC4CEB9FE1A85EC53ULL;
  return mix64(h);
}

inline uint64_t hash_pair(const char* a, size_t an, const char* b, size_t bn) {
  return mix64(hash_bytes(a, an) * 0x9E3779B97F4A7C15ULL + hash_bytes(b, bn));
}

size_t pow2_at_least(size_t n) {
  size_t p = 16;
  while (p < n) p <<= 1;
  return p;
}

struct EncByte {   // the GPT-2 spelling of one byte: one or two UTF-8 bytes
  char s[2];
  uint8_t n;
};

const EncByte* enc_table() {
  static const std::vector<EncByte> t = [] {
    std::vector<EncByte> v(256);
    for (int b = 0; b < 256; b++) {
      std::string s;
      uni::append_utf8(s, uni::byte_cpt(static_cast<uint8_t>(b)));
      v[b].n = static_cast<uint8_t>(s.size());
      v[b].s[0] = s[0];
      v[b].s[1] = s.size() > 1 ? s[1] : 0;
    }
    return v;
  }();
  return t.data();
}

}  // namespace

struct Tokenizer::Impl {
  // vocabulary
  std::string pool;                 // all token texts back to back
  std::vector<uint32_t> off;        // n + 1 offsets into pool
  std::vector<uint8_t> attr;
  std::vector<Id> table;            // open addressing, kNoToken = empty
  size_t table_mask = 0;
  Id byte1[256];                    // ids of the one-byte token texts (llama.cpp's byte fallback looks these up)
  // merges
  std::string merge_pool;           // left + right of every merge, back to back
  struct Merge {
    uint32_t off;
    uint32_t left_len;
    uint32_t right_len;
    int32_t rank;
  };
  std::vector<Merge> merges;
  std::vector<uint32_t> mtable;     // index into merges + 1, 0 = empty
  size_t mtable_mask = 0;
  // specials, longest text first (llama.cpp cache_special_tokens)
  std::vector<Id> specials;
  // decoded pieces
  std::string piece_pool;
  std::vector<uint32_t> piece_off;
  // settings
  enum class Pre { Qwen35, Tekken, TekkenNum3 } pre = Pre::Qwen35;
  bool ignore_merges = true;
  Id eos = kNoToken, pad = kNoToken, bos = kNoToken;
  bool add_bos = false, add_eos = false;
  std::vector<uint8_t> eog;

  size_t n() const { return attr.size(); }
  std::string_view tok_text(Id id) const { return std::string_view(pool.data() + off[id], off[id + 1] - off[id]); }

  Id lookup(const char* p, size_t len) const {
    size_t i = hash_bytes(p, len) & table_mask;
    for (;; i = (i + 1) & table_mask) {
      Id id = table[i];
      if (id == kNoToken) return kNoToken;
      size_t l = off[id + 1] - off[id];
      if (l == len && std::memcmp(pool.data() + off[id], p, len) == 0) return id;
    }
  }

  int rank(const char* a, size_t an, const char* b, size_t bn) const {
    size_t i = hash_pair(a, an, b, bn) & mtable_mask;
    for (;; i = (i + 1) & mtable_mask) {
      uint32_t m = mtable[i];
      if (m == 0) return -1;
      const Merge& e = merges[m - 1];
      if (e.left_len == an && e.right_len == bn && std::memcmp(merge_pool.data() + e.off, a, an) == 0 &&
          std::memcmp(merge_pool.data() + e.off + an, b, bn) == 0)
        return e.rank;
    }
  }

  void build(const Spec& spec);
  void bpe_word(const char* enc, size_t len, const uint32_t* sym_ends, size_t nsym, std::vector<Id>& out) const;
  void encode_raw(const char* text, size_t len, std::vector<Id>& out) const;
  void encode_fragment_ids(std::string_view text, bool parse_special, std::vector<Id>& out) const;
};

void Tokenizer::Impl::build(const Spec& spec) {
  const size_t nt = spec.tokens.size();
  if (nt == 0) fail("tokenizer: empty vocabulary");
  if (!spec.types.empty() && spec.types.size() < nt) fail("tokenizer: token_type has %zu entries for %zu tokens", spec.types.size(), nt);
  if (spec.pre == "qwen4" || spec.pre == "qwen35") pre = Pre::Qwen35;
  else if (spec.pre == "tekken" || spec.pre == "pixtral") pre = Pre::Tekken;
  else if (spec.pre == "tekken-num3") pre = Pre::TekkenNum3;
  else fail("tokenizer: unsupported pre-tokenizer '%s' (supported: qwen4, qwen35, tekken, pixtral, tekken-num3)", spec.pre.c_str());
  ignore_merges = spec.ignore_merges;
  eos = spec.eos;
  pad = spec.pad;
  bos = spec.bos;
  add_bos = spec.add_bos;
  add_eos = spec.add_eos;

  size_t total = 0;
  for (const auto& t : spec.tokens) total += t.empty() ? 16 : t.size();
  pool.reserve(total);
  off.assign(nt + 1, 0);
  attr.assign(nt, 0);
  for (size_t i = 0; i < nt; i++) {
    off[i] = static_cast<uint32_t>(pool.size());
    if (spec.tokens[i].empty()) pool += "[EMPTY_" + std::to_string(i) + "]";   // llama.cpp renames empty tokens
    else pool += spec.tokens[i];
    int32_t ty = spec.types.empty() ? 1 : spec.types[i];
    switch (ty) {
      case 2: attr[i] = kAttrUnknown; break;
      case 5: attr[i] = kAttrUnused; break;
      case 1: attr[i] = kAttrNormal; break;
      case 3: attr[i] = kAttrControl; break;
      case 4: attr[i] = kAttrUser; break;
      case 6: attr[i] = kAttrByte; break;
      default: attr[i] = 0; break;
    }
  }
  off[nt] = static_cast<uint32_t>(pool.size());
  if (pool.size() >= 0xFFFFFFFFull) fail("tokenizer: vocabulary too large");

  table.assign(pow2_at_least(nt * 2), kNoToken);
  table_mask = table.size() - 1;
  for (size_t id = 0; id < nt; id++) {
    std::string_view t = tok_text(static_cast<Id>(id));
    size_t i = hash_bytes(t.data(), t.size()) & table_mask;
    bool dup = false;
    for (;; i = (i + 1) & table_mask) {
      Id other = table[i];
      if (other == kNoToken) break;
      if (tok_text(other) == t) { dup = true; break; }
    }
    if (dup) fail("tokenizer: duplicate token text at id %zu", id);   // llama.cpp refuses such a vocabulary too
    table[i] = static_cast<Id>(id);
  }
  for (int b = 0; b < 256; b++) {
    char c = static_cast<char>(b);
    byte1[b] = lookup(&c, 1);
  }

  // llama.cpp marks tokens whose text looks like end-of-turn / FIM / file separators as control tokens when the
  // converter did not (llama-vocab.cpp:3100-3330); the texts below are the ones that exist for Qwen-family models.
  static const char* const kControlLooking[] = {
      "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "<|end_of_text|>", "<|eom_id|>", "<end_of_turn>",
      "<|fim_pre|>", "<|fim_suf|>", "<|fim_mid|>", "<|fim_pad|>", "<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>",
      "<|repo_name|>", "<|file_sep|>"};
  eog.assign(nt, 0);
  for (const char* s : kControlLooking) {
    Id id = lookup(s, std::strlen(s));
    if (id != kNoToken) attr[id] |= kAttrControl;
  }
  // end-of-generation texts that exist in the vocabulary (llama.cpp's list, llama-vocab.cpp:3315-3345; Qwen4: docs/MODEL.md
  // section 10; tekken: "</s>", which is also the EOS)
  static const char* const kEogQwen[] = {"<|im_end|>", "<|endoftext|>"};
  static const char* const kEogTekken[] = {"</s>"};
  if (pre == Pre::Qwen35) {
    for (const char* s : kEogQwen) {
      Id id = lookup(s, std::strlen(s));
      if (id != kNoToken) eog[id] = 1;
    }
  } else {
    for (const char* s : kEogTekken) {
      Id id = lookup(s, std::strlen(s));
      if (id != kNoToken) {
        eog[id] = 1;
        attr[id] |= kAttrControl;
      }
    }
  }
  if (eos != kNoToken && static_cast<size_t>(eos) < nt) eog[eos] = 1;
  for (size_t i = 0; i < nt; i++) {   // control tokens that say "unused" are marked unused (they stay control)
    if ((attr[i] & kAttrControl) && !(attr[i] & kAttrUnused) && tok_text(static_cast<Id>(i)).find("unused") != std::string_view::npos)
      attr[i] |= kAttrUnused;
  }

  for (size_t i = 0; i < nt; i++)
    if (attr[i] & (kAttrControl | kAttrUser | kAttrUnknown)) specials.push_back(static_cast<Id>(i));
  std::stable_sort(specials.begin(), specials.end(),
                   [&](Id a, Id b) { return off[a + 1] - off[a] > off[b + 1] - off[b]; });

  // merges: "left right", split at the first space after the first byte (llama.cpp: strchr(word + 1, ' '))
  const size_t nm = spec.merges.size();
  size_t mtotal = 0;
  for (const auto& m : spec.merges) mtotal += m.size();
  merge_pool.reserve(mtotal);
  merges.reserve(nm);
  mtable.assign(pow2_at_least(nm * 2), 0);
  mtable_mask = mtable.size() - 1;
  for (size_t r = 0; r < nm; r++) {
    const std::string& w = spec.merges[r];
    size_t sp = w.empty() ? std::string::npos : w.find(' ', 1);
    std::string_view left, right;
    if (sp != std::string::npos) {
      left = std::string_view(w).substr(0, sp);
      right = std::string_view(w).substr(sp + 1);
    }
    uint64_t h = hash_pair(left.data(), left.size(), right.data(), right.size());
    size_t i = h & mtable_mask;
    bool dup = false;
    for (;; i = (i + 1) & mtable_mask) {
      uint32_t m = mtable[i];
      if (m == 0) break;
      const Merge& e = merges[m - 1];
      if (e.left_len == left.size() && e.right_len == right.size() &&
          std::memcmp(merge_pool.data() + e.off, left.data(), left.size()) == 0 &&
          std::memcmp(merge_pool.data() + e.off + left.size(), right.data(), right.size()) == 0) {
        dup = true;   // the first (lowest rank) wins, like unordered_map::emplace
        break;
      }
    }
    if (dup) continue;
    Merge e;
    e.off = static_cast<uint32_t>(merge_pool.size());
    e.left_len = static_cast<uint32_t>(left.size());
    e.right_len = static_cast<uint32_t>(right.size());
    e.rank = static_cast<int32_t>(r);
    merge_pool.append(left);
    merge_pool.append(right);
    merges.push_back(e);
    mtable[i] = static_cast<uint32_t>(merges.size());
  }

  // decoded pieces (llama.cpp token_to_piece with special = true): normal tokens are mapped back through the byte
  // table, control / user-defined / unknown tokens are their own text, everything else is empty
  piece_off.assign(nt + 1, 0);
  piece_pool.reserve(pool.size());
  std::vector<uint32_t> cpts;
  for (size_t i = 0; i < nt; i++) {
    piece_off[i] = static_cast<uint32_t>(piece_pool.size());
    std::string_view t = tok_text(static_cast<Id>(i));
    uint8_t a = attr[i];
    if (a & (kAttrControl | kAttrUnknown | kAttrUser)) {
      piece_pool.append(t);
    } else if (a & kAttrNormal) {
      uni::decode_utf8(t, cpts);
      for (uint32_t c : cpts) {
        int b = uni::cpt_byte(c);
        if (b >= 0) {
          piece_pool.push_back(static_cast<char>(b));
        } else {   // llama_decode_text: "[UNK_BYTE_0x" + hex bytes of the character + the whole token text + "]"
          std::string u;
          uni::append_utf8(u, c);
          piece_pool += "[UNK_BYTE_0x";
          for (unsigned char ch : u) piece_pool += strf("%02x", ch);
          piece_pool.append(t);
          piece_pool += "]";
        }
      }
    } else if (a & kAttrByte) {
      // <0xXX> style byte tokens: not used by byte-level BPE vocabularies; decode them anyway
      if (t.size() == 6 && t[0] == '<' && t[1] == '0' && t[2] == 'x' && t[5] == '>') {
        auto hex = [](char c) { return c >= '0' && c <= '9' ? c - '0' : (c | 32) - 'a' + 10; };
        piece_pool.push_back(static_cast<char>(hex(t[3]) * 16 + hex(t[4])));
      }
    }
  }
  piece_off[nt] = static_cast<uint32_t>(piece_pool.size());
}

// BPE over one pre-token. `enc` is its GPT-2 spelling, `sym_ends` the end offsets of its characters (one per original byte).
void Tokenizer::Impl::bpe_word(const char* enc, size_t len, const uint32_t* sym_ends, size_t nsym, std::vector<Id>& out) const {
  if (ignore_merges) {
    Id id = lookup(enc, len);
    if (id != kNoToken) {
      out.push_back(id);
      return;
    }
  }
  struct Sym {
    int32_t prev, next;
    uint32_t start, n;
  };
  struct Bigram {
    int32_t rank, left, right;
    uint32_t size;
  };
  // small words use the stack, long ones the heap
  thread_local std::vector<Sym> syms;
  thread_local std::vector<Bigram> heap;
  syms.resize(nsym);
  heap.clear();
  uint32_t start = 0;
  for (size_t i = 0; i < nsym; i++) {
    syms[i].prev = static_cast<int32_t>(i) - 1;
    syms[i].next = i + 1 == nsym ? -1 : static_cast<int32_t>(i) + 1;
    syms[i].start = start;
    syms[i].n = sym_ends[i] - start;
    start = sym_ends[i];
  }
  // llama.cpp: queue order is lowest rank first, then lowest left index
  auto cmp = [](const Bigram& l, const Bigram& r) { return l.rank > r.rank || (l.rank == r.rank && l.left > r.left); };
  auto add = [&](int32_t l, int32_t r) {
    if (l < 0 || r < 0) return;
    int rk = rank(enc + syms[l].start, syms[l].n, enc + syms[r].start, syms[r].n);
    if (rk < 0) return;
    heap.push_back(Bigram{rk, l, r, syms[l].n + syms[r].n});
    std::push_heap(heap.begin(), heap.end(), cmp);
  };
  for (size_t i = 1; i < nsym; i++) add(static_cast<int32_t>(i) - 1, static_cast<int32_t>(i));
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), cmp);
    Bigram b = heap.back();
    heap.pop_back();
    Sym& L = syms[b.left];
    Sym& R = syms[b.right];
    if (L.n == 0 || R.n == 0 || L.n + R.n != b.size) continue;
    L.n += R.n;
    R.n = 0;
    L.next = R.next;
    if (R.next >= 0) syms[R.next].prev = b.left;
    add(L.prev, b.left);
    add(b.left, L.next);
  }
  for (size_t i = 0; i < nsym; i++) {
    const Sym& s = syms[i];
    if (s.n == 0) continue;
    Id id = lookup(enc + s.start, s.n);
    if (id != kNoToken) {
      out.push_back(id);
    } else {
      // llama.cpp: every byte of the symbol's text looked up as a one-byte token; those without one are dropped
      for (uint32_t k = 0; k < s.n; k++) {
        Id bt = byte1[static_cast<uint8_t>(enc[s.start + k])];
        if (bt != kNoToken) out.push_back(bt);
      }
    }
  }
}

// Plain text (no special tokens inside): pre-tokenize, byte-encode, BPE.
void Tokenizer::Impl::encode_raw(const char* text, size_t len, std::vector<Id>& out) const {
  thread_local std::vector<uint32_t> cpts, lengths, ends;
  thread_local std::string enc;
  uni::decode_utf8(std::string_view(text, len), cpts);
  if (pre == Pre::Qwen35) uni::pretokenize_qwen35(cpts.data(), cpts.size(), lengths);
  else uni::pretokenize_tekken(cpts.data(), cpts.size(), pre == Pre::TekkenNum3, lengths);
  const EncByte* et = enc_table();
  size_t pos = 0;
  char u8[4];
  for (uint32_t piece_len : lengths) {
    enc.clear();
    ends.clear();
    for (uint32_t k = 0; k < piece_len; k++) {
      uint32_t c = cpts[pos + k];
      size_t nb;
      if (c < 0x80) {
        u8[0] = static_cast<char>(c);
        nb = 1;
      } else if (c < 0x800) {
        u8[0] = static_cast<char>(0xC0 | (c >> 6));
        u8[1] = static_cast<char>(0x80 | (c & 0x3F));
        nb = 2;
      } else if (c < 0x10000) {
        u8[0] = static_cast<char>(0xE0 | (c >> 12));
        u8[1] = static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        u8[2] = static_cast<char>(0x80 | (c & 0x3F));
        nb = 3;
      } else {
        u8[0] = static_cast<char>(0xF0 | (c >> 18));
        u8[1] = static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        u8[2] = static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        u8[3] = static_cast<char>(0x80 | (c & 0x3F));
        nb = 4;
      }
      for (size_t j = 0; j < nb; j++) {
        const EncByte& e = et[static_cast<uint8_t>(u8[j])];
        enc.push_back(e.s[0]);
        if (e.n > 1) enc.push_back(e.s[1]);
        ends.push_back(static_cast<uint32_t>(enc.size()));
      }
    }
    pos += piece_len;
    bpe_word(enc.data(), enc.size(), ends.data(), ends.size(), out);
  }
}

// ------------------------------------------------------------------------------------------------------------
// Special-token partition (llama.cpp tokenizer_st_partition): for each special token, longest text first, every
// not-yet-claimed raw fragment is searched for the token text and split around the matches.

void Tokenizer::Impl::encode_fragment_ids(std::string_view text, bool parse_special, std::vector<Id>& out) const {
  struct Frag {
    size_t off, len;
    Id id;   // kNoToken = raw text
  };
  std::vector<Frag> frags, next;
  frags.push_back({0, text.size(), kNoToken});
  bool any_special = false;
  for (Id sid : specials) {
    const uint8_t a = attr[sid];
    if (!parse_special && (a & (kAttrControl | kAttrUnknown))) continue;   // user-defined ones are always parsed
    std::string_view st = tok_text(sid);
    if (st.empty()) continue;
    if (text.find(st) == std::string_view::npos) continue;   // cheap rejection of the common case
    next.clear();
    for (const Frag& f : frags) {
      if (f.id != kNoToken) {
        next.push_back(f);
        continue;
      }
      size_t o = f.off, end = f.off + f.len;
      while (true) {
        size_t m = text.substr(0, end).find(st, o);
        if (m == std::string_view::npos) break;
        if (m > o) next.push_back({o, m - o, kNoToken});
        next.push_back({0, 0, sid});
        any_special = true;
        o = m + st.size();
        if (o >= end) break;
      }
      if (o < end) next.push_back({o, end - o, kNoToken});
    }
    frags.swap(next);
  }
  (void)any_special;
  for (const Frag& f : frags) {
    if (f.id != kNoToken) out.push_back(f.id);
    else if (f.len) encode_raw(text.data() + f.off, f.len, out);
  }
}

Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
Tokenizer::~Tokenizer() = default;

Tokenizer Tokenizer::build(const Spec& spec) {
  Tokenizer t;
  t.impl_->build(spec);
  return t;
}

Tokenizer Tokenizer::load(const gguf::File& f) {
  if (!f.has("tokenizer.ggml.model")) fail("tokenizer: %s has no tokenizer.ggml.model", f.path().c_str());
  std::string model(f.get_string("tokenizer.ggml.model"));
  if (model != "gpt2") fail("tokenizer: tokenizer.ggml.model is '%s', only 'gpt2' (byte-level BPE) is supported", model.c_str());
  Spec s;
  s.pre = f.has("tokenizer.ggml.pre") ? std::string(f.get_string("tokenizer.ggml.pre")) : "default";
  const bool tekken = s.pre == "tekken" || s.pre == "pixtral" || s.pre == "tekken-num3";
  s.ignore_merges = s.pre == "qwen4" || tekken;
  s.add_bos = tekken;   // llama.cpp sets add_bos for these pre-tokenizers; the file's add_bos_token key overrides it below
  auto toks = f.array_strings("tokenizer.ggml.tokens");
  s.tokens.reserve(toks.size());
  for (auto v : toks) s.tokens.emplace_back(v);
  if (f.has("tokenizer.ggml.token_type")) {
    for (int64_t v : f.array_ints("tokenizer.ggml.token_type")) s.types.push_back(static_cast<int32_t>(v));
  }
  auto mg = f.array_strings("tokenizer.ggml.merges");
  s.merges.reserve(mg.size());
  for (auto v : mg) s.merges.emplace_back(v);
  if (f.has("tokenizer.ggml.eos_token_id")) s.eos = static_cast<Id>(f.get_int("tokenizer.ggml.eos_token_id"));
  if (f.has("tokenizer.ggml.padding_token_id")) s.pad = static_cast<Id>(f.get_int("tokenizer.ggml.padding_token_id"));
  if (f.has("tokenizer.ggml.bos_token_id")) s.bos = static_cast<Id>(f.get_int("tokenizer.ggml.bos_token_id"));
  if (f.has("tokenizer.ggml.add_bos_token")) s.add_bos = f.get_bool("tokenizer.ggml.add_bos_token");
  if (f.has("tokenizer.ggml.add_eos_token")) s.add_eos = f.get_bool("tokenizer.ggml.add_eos_token");
  return build(s);
}

size_t Tokenizer::n_vocab() const { return impl_->n(); }
Id Tokenizer::find(std::string_view t) const { return impl_->lookup(t.data(), t.size()); }
std::string_view Tokenizer::text(Id id) const { return impl_->tok_text(id); }
TokenType Tokenizer::type(Id id) const {
  uint8_t a = impl_->attr.at(static_cast<size_t>(id));
  if (a & kAttrControl) return TokenType::Control;
  if (a & kAttrUser) return TokenType::UserDefined;
  if (a & kAttrUnknown) return TokenType::Unknown;
  if (a & kAttrUnused) return TokenType::Unused;
  if (a & kAttrByte) return TokenType::Byte;
  if (a & kAttrNormal) return TokenType::Normal;
  return TokenType::Undefined;
}
bool Tokenizer::is_control(Id id) const { return impl_->attr.at(static_cast<size_t>(id)) & (kAttrControl | kAttrUser | kAttrUnknown); }
bool Tokenizer::is_eog(Id id) const { return id >= 0 && static_cast<size_t>(id) < impl_->eog.size() && impl_->eog[id]; }
Id Tokenizer::eos() const { return impl_->eos; }
Id Tokenizer::pad() const { return impl_->pad; }
Id Tokenizer::bos() const { return impl_->bos; }
bool Tokenizer::add_bos() const { return impl_->add_bos; }
bool Tokenizer::add_eos() const { return impl_->add_eos; }

void Tokenizer::encode(std::string_view text, bool parse_special, std::vector<Id>& out, bool add_special) const {
  const Impl& m = *impl_;
  if (add_special && m.add_bos && m.bos != kNoToken) out.push_back(m.bos);
  if (!text.empty()) {
    if (m.specials.empty()) m.encode_raw(text.data(), text.size(), out);
    else m.encode_fragment_ids(text, parse_special, out);
  }
  if (add_special && m.add_eos && m.eos != kNoToken) out.push_back(m.eos);
}

std::vector<Id> Tokenizer::encode(std::string_view text, bool parse_special, bool add_special) const {
  std::vector<Id> out;
  out.reserve(text.size() / 3 + 8);
  encode(text, parse_special, out, add_special);
  return out;
}

std::string_view Tokenizer::piece(Id id) const {
  const Impl& m = *impl_;
  if (id < 0 || static_cast<size_t>(id) >= m.n()) return {};
  return std::string_view(m.piece_pool.data() + m.piece_off[id], m.piece_off[id + 1] - m.piece_off[id]);
}

void Tokenizer::decode_to(std::string& out, Id id, bool special) const {
  const Impl& m = *impl_;
  if (id < 0 || static_cast<size_t>(id) >= m.n()) return;
  if (!special && (m.attr[id] & (kAttrControl | kAttrUnknown))) return;
  out.append(piece(id));
}

std::string Tokenizer::decode(const Id* ids, size_t n, bool special) const {
  std::string out;
  out.reserve(n * 4);
  for (size_t i = 0; i < n; i++) decode_to(out, ids[i], special);
  return out;
}

// ------------------------------------------------------------------------------------------------------------

size_t utf8_valid_prefix(std::string_view str, size_t* incomplete) {
  const uint8_t* s = reinterpret_cast<const uint8_t*>(str.data());
  const size_t n = str.size();
  size_t i = 0;
  if (incomplete) *incomplete = 0;
  while (i < n) {
    uint8_t c = s[i];
    size_t len;
    uint8_t lo = 0x80, hi = 0xBF;   // allowed range of the second byte
    if (c < 0x80) { i++; continue; }
    else if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c == 0xE0) { len = 3; lo = 0xA0; }
    else if (c >= 0xE1 && c <= 0xEC) len = 3;
    else if (c == 0xED) { len = 3; hi = 0x9F; }
    else if (c >= 0xEE && c <= 0xEF) len = 3;
    else if (c == 0xF0) { len = 4; lo = 0x90; }
    else if (c >= 0xF1 && c <= 0xF3) len = 4;
    else if (c == 0xF4) { len = 4; hi = 0x8F; }
    else return i;   // invalid lead byte
    size_t have = n - i;
    // check the bytes that are there
    for (size_t k = 1; k < len && k < have; k++) {
      uint8_t b = s[i + k];
      uint8_t l = k == 1 ? lo : 0x80, h = k == 1 ? hi : 0xBF;
      if (b < l || b > h) return i;
    }
    if (have < len) {
      if (incomplete) *incomplete = have;
      return i;
    }
    i += len;
  }
  return i;
}

std::string Detokenizer::take_complete() {
  std::string out;
  size_t consumed = 0;
  while (consumed < pending_.size()) {
    std::string_view rest = std::string_view(pending_).substr(consumed);
    size_t incomplete = 0;
    size_t v = utf8_valid_prefix(rest, &incomplete);
    out.append(rest.substr(0, v));
    consumed += v;
    if (v == rest.size()) break;
    if (incomplete) break;   // a valid beginning of a character: wait for the rest
    out += "\xEF\xBF\xBD";   // a byte that cannot start or continue a character
    consumed += 1;
  }
  pending_.erase(0, consumed);
  return out;
}

std::string Detokenizer::push(Id id) {
  tk_->decode_to(pending_, id, special_);
  return take_complete();
}

std::string Detokenizer::push(const Id* ids, size_t n) {
  for (size_t i = 0; i < n; i++) tk_->decode_to(pending_, ids[i], special_);
  return take_complete();
}

std::string Detokenizer::finish() {
  std::string out = take_complete();
  for (size_t i = 0; i < pending_.size(); i++) out += "\xEF\xBF\xBD";
  pending_.clear();
  return out;
}

}  // namespace rue::tok
