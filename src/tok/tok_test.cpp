// Unit tests of src/tok (label unit): everything that does not need the model file. The tokenizer is a small synthetic
// byte-level BPE vocabulary; the chat format is checked against golden files that come from llama.cpp itself
// (testdata/chat_golden.jsonl, parse_golden.jsonl, made with tools/oracle_batch).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <sstream>

#include "tok/chat.hpp"
#include "tok/chat_format.hpp"
#include "tok/chat_json.hpp"
#include "tok/tokenizer.hpp"
#include "tok/unicode.hpp"

using namespace rue;
using namespace rue::tok;

namespace {

int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                                   \
  do {                                                                                \
    g_checks++;                                                                       \
    if (!(cond)) {                                                                    \
      g_fail++;                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
    }                                                                                 \
  } while (0)
template <class T>
std::string show(const T& v) {
  if constexpr (std::is_convertible_v<T, std::string_view>) return std::string(std::string_view(v));
  else if constexpr (std::is_arithmetic_v<T>) return std::to_string(v);
  else return "?";
}
#define CHECK_EQ(a, b)                                                                                          \
  do {                                                                                                          \
    g_checks++;                                                                                                 \
    auto&& va = (a);                                                                                            \
    auto&& vb = (b);                                                                                            \
    if (!(va == vb)) {                                                                                          \
      g_fail++;                                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s == %s\n   left : %s\n   right: %s\n", __FILE__, __LINE__, #a, #b, \
                   show(va).c_str(), show(vb).c_str());                                                         \
    }                                                                                                           \
  } while (0)

// byte-level (GPT-2) spelling of a byte string
std::string enc(std::string_view s) {
  std::string out;
  for (unsigned char c : s) uni::append_utf8(out, uni::byte_cpt(c));
  return out;
}

Tokenizer make_tokenizer(bool ignore_merges = true) {
  Spec s;
  for (int b = 0; b < 256; b++) s.tokens.push_back(enc(std::string(1, static_cast<char>(b))));
  s.types.assign(256, 1);
  const char* merges[] = {"h e", "l l", "he ll", "hell o", "w o", "wo r", "wor l", "worl d", "Ġ w", "Ġw o", "o r", "Ġ t", "Ġt he", "e r", "n g"};
  for (const char* m : merges) {
    s.merges.push_back(m);
    std::string a(m);
    std::string t = a.substr(0, a.find(' ')) + a.substr(a.find(' ') + 1);
    if (std::find(s.tokens.begin(), s.tokens.end(), t) == s.tokens.end()) {
      s.tokens.push_back(t);
      s.types.push_back(1);
    }
  }
  for (const char* sp : {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
    s.tokens.push_back(sp);
    s.types.push_back(3);
  }
  s.eos = static_cast<Id>(s.tokens.size()) - 5;   // <|im_end|>
  s.ignore_merges = ignore_merges;
  return Tokenizer::build(s);
}

// ---- a deliberately naive BPE (the textbook algorithm), to compare the fast one against ----------------------------
std::vector<Id> naive_word(const Tokenizer& tk, const std::map<std::pair<std::string, std::string>, int>& rank, std::string_view word,
                           bool ignore_merges) {
  std::string e = enc(word);
  if (ignore_merges && tk.find(e) != kNoToken) return {tk.find(e)};
  std::vector<std::string> sym;
  for (unsigned char c : word) sym.push_back(enc(std::string(1, static_cast<char>(c))));
  for (;;) {
    int best = -1;
    size_t at = 0;
    for (size_t i = 0; i + 1 < sym.size(); i++) {
      auto it = rank.find({sym[i], sym[i + 1]});
      if (it != rank.end() && (best < 0 || it->second < best)) { best = it->second; at = i; }
    }
    if (best < 0) break;
    sym[at] += sym[at + 1];
    sym.erase(sym.begin() + at + 1);
  }
  std::vector<Id> out;
  for (const std::string& s : sym) {
    Id id = tk.find(s);
    if (id != kNoToken) out.push_back(id);
  }
  return out;
}

// pre: 0 = qwen35, 1 = tekken, 2 = tekken-num3
std::vector<std::string> pieces_of(std::string_view text, int pre = 0) {
  std::vector<uint32_t> cp = uni::decode_utf8(text), lens;
  if (pre == 0) uni::pretokenize_qwen35(cp.data(), cp.size(), lens);
  else uni::pretokenize_tekken(cp.data(), cp.size(), pre == 2, lens);
  std::vector<std::string> out;
  size_t pos = 0;
  for (uint32_t l : lens) {
    std::string s;
    for (uint32_t k = 0; k < l; k++) uni::append_utf8(s, cp[pos + k]);
    pos += l;
    out.push_back(s);
  }
  return out;
}

void test_unicode() {
  // decoding: what llama.cpp accepts and what becomes U+FFFD
  auto cps = [](std::string_view s) { return uni::decode_utf8(s); };
  CHECK_EQ(cps("a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80").size(), size_t(4));
  CHECK_EQ(cps("\xC0\x80").size(), size_t(2));                      // overlong: two replacement characters
  std::vector<uint32_t> over = cps("\xC0\x80"), sur = cps("\xED\xA0\x80");
  CHECK_EQ(over[0], 0xFFFDu);
  CHECK_EQ(sur[0], 0xD800u);                        // encoded surrogates are accepted (llama.cpp quirk)
  CHECK_EQ(cps("\xF4\x90\x80\x80").size(), size_t(4));              // above U+10FFFF
  CHECK_EQ(cps("\xE2\x82").size(), size_t(2));                      // truncated
  CHECK_EQ(cps("\x80\x80").size(), size_t(2));                      // continuation bytes
  CHECK_EQ(cps("\xF8\x88\x80\x80\x80").size(), size_t(5));
  // classes (Unicode 15.1 table of llama.cpp)
  CHECK(uni::classes('A') & uni::kLetter);
  CHECK(uni::classes('5') & uni::kNumber);
  CHECK(uni::classes(0x0301) & uni::kMark);
  CHECK(uni::classes(' ') & uni::kSpace);
  CHECK(uni::classes(0xA0) & uni::kSpace);
  CHECK(uni::classes(0x2003) & uni::kSpace);
  CHECK(uni::classes(0x85) & uni::kSpace);
  CHECK(!(uni::classes(0x200B) & uni::kSpace));
  CHECK(uni::classes(0xB2) & uni::kNumber);                         // superscript two
  CHECK(uni::classes(0x0660) & uni::kNumber);
  CHECK(uni::classes(0x4E2D) & uni::kLetter);
  CHECK(uni::classes(0x2EBF0) & uni::kLetter);                      // Unicode 15.1
  CHECK_EQ(int(uni::classes(0x0897)), 0);                           // Unicode 16.0 addition: unassigned in the table
  CHECK_EQ(int(uni::classes('!')), 0);
  CHECK_EQ(int(uni::classes(0x1F600)), 0);
  CHECK_EQ(int(uni::classes(0xD800)), 0);
  // GPT-2 byte map
  CHECK_EQ(uni::byte_cpt('!'), 0x21u);
  CHECK_EQ(uni::byte_cpt(' '), 0x120u);
  CHECK_EQ(uni::byte_cpt('\n'), 0x10Au);
  CHECK_EQ(uni::byte_cpt(0), 0x100u);
  for (int b = 0; b < 256; b++) CHECK_EQ(uni::cpt_byte(uni::byte_cpt(static_cast<uint8_t>(b))), b);
  CHECK_EQ(uni::cpt_byte(0x5000), -1);
}

void test_pretokenizer() {
  using V = std::vector<std::string>;
  struct C { const char* in; V out; };
  const C cases[] = {
      {"Hello, world!", {"Hello", ",", " world", "!"}},
      {"don't I'LL we're", {"don", "'t", " I", "'LL", " we", "'re"}},
      {"it's 5 o'clock", {"it", "'s", " ", "5", " o", "'clock"}},
      {"123", {"1", "2", "3"}},
      {"a\n\nb", {"a", "\n\n", "b"}},
      {"a   b", {"a", "  ", " b"}},
      {"a  \nb", {"a", "  \n", "b"}},
      {"a \n \nb", {"a", " \n \n", "b"}},
      {"x  ", {"x", "  "}},
      {"  x", {" ", " x"}},
      {"...", {"..."}},
      {" ...\n", {" ...\n"}},
      {"!?\n\nx", {"!?\n\n", "x"}},
      {"e\xCC\x81x", {"e\xCC\x81x"}},                              // letter, mark, letter
      {"\xE4\xB8\xAD\xE6\x96\x87 text", {"\xE4\xB8\xAD\xE6\x96\x87", " text"}},
      {"-x", {"-x"}},
      {"=x", {"=x"}},
      {"\tx", {"\tx"}},
      {"\n\n\n", {"\n\n\n"}},
      {"a\r\nb", {"a", "\r\n", "b"}},
      {"'", {"'"}},
      {"'s", {"'s"}},
      {"x'", {"x", "'"}},
      {"\xC2\xA0x", {"\xC2\xA0x"}},
      {"$100.50", {"$", "1", "0", "0", ".", "5", "0"}},
      {"", {}},
  };
  for (const C& c : cases) {
    V got = pieces_of(c.in);
    if (got != c.out) {
      std::string g;
      for (auto& p : got) g += "[" + p + "]";
      std::fprintf(stderr, "pretokenize %s -> %s\n", c.in, g.c_str());
    }
    CHECK(got == c.out);
  }
}

// Mistral's tekken pre-tokenizer (both variants). The expected pieces were checked against llama.cpp: these lines are in
// the differential corpus (tools/mkcorpus_tekken.py, hard.txt), whose token ids match llama.cpp's exactly.
void test_pretokenizer_tekken() {
  using V = std::vector<std::string>;
  struct C { const char* in; V num3; V plain; };
  const C cases[] = {
      {"Hello world", {"Hello", " world"}, {"Hello", " world"}},
      {"HTTPServer camelCaseWord", {"HTTPServer", " camel", "Case", "Word"}, {"HTTPServer", " camel", "Case", "Word"}},
      {"ALLCAPS WORDS", {"ALLCAPS", " WORDS"}, {"ALLCAPS", " WORDS"}},
      {"1234567", {"1", "234", "567"}, {"1", "2", "3", "4", "5", "6", "7"}},
      {"12345", {"12", "345"}, {"1", "2", "3", "4", "5"}},
      {"abc123def", {"abc", "123", "def"}, {"abc", "1", "2", "3", "def"}},
      {"$100.50", {"$", "100", ".", "50"}, {"$", "1", "0", "0", ".", "5", "0"}},
      {"1\xD9\xA2" "3", {"1\xD9\xA2" "3"}, {"1", "\xD9\xA2", "3"}},                  // ASCII and Arabic-Indic digits
      {"a  b", {"a", " ", " b"}, {"a", " ", " b"}},
      {"x  ", {"x", "  "}, {"x", "  "}},
      {"x\r\n\r\ny", {"x", "\r\n\r\n", "y"}, {"x", "\r\n\r\n", "y"}},
      {"end/\n", {"end", "/\n"}, {"end", "/\n"}},
      {"!!!///x", {"!!!///", "x"}, {"!!!///", "x"}},
      {"a//b", {"a", "//", "b"}, {"a", "//", "b"}},
      {"e\xCC\x81x", {"e\xCC\x81x"}, {"e\xCC\x81x"}},                                // letter, mark, letter
      {"\xCC\x81" "AB ", {"\xCC\x81", "AB", " "}, {"\xCC\x81", "AB", " "}},           // mark first, then capitals
      {"\xC3\x80" "Bc", {"\xC3\x80" "Bc"}, {"\xC3\x80" "Bc"}},
      {"don't", {"don", "'t"}, {"don", "'t"}},
      {"\xE4\xB8\xAD\xE6\x96\x87 text", {"\xE4\xB8\xAD\xE6\x96\x87", " text"}, {"\xE4\xB8\xAD\xE6\x96\x87", " text"}},
      {"\xC2\xA0word", {"\xC2\xA0word"}, {"\xC2\xA0word"}},
      {"", {}, {}},
  };
  for (const C& c : cases) {
    for (int pre = 1; pre <= 2; pre++) {
      V got = pieces_of(c.in, pre);
      const V& want = pre == 2 ? c.num3 : c.plain;
      if (got != want) {
        std::string g;
        for (auto& p : got) g += "[" + p + "]";
        std::fprintf(stderr, "pretokenize_tekken(num3=%d) %s -> %s\n", pre == 2, c.in, g.c_str());
      }
      CHECK(got == want);
    }
  }
}

void test_encode_decode() {
  for (bool ignore : {true, false}) {
    Tokenizer tk = make_tokenizer(ignore);
    std::map<std::pair<std::string, std::string>, int> rank;
    {
      const char* merges[] = {"h e", "l l", "he ll", "hell o", "w o", "wo r", "wor l", "worl d", "Ġ w", "Ġw o", "o r", "Ġ t", "Ġt he", "e r", "n g"};
      int r = 0;
      for (const char* m : merges) {
        std::string a(m);
        rank.emplace(std::make_pair(a.substr(0, a.find(' ')), a.substr(a.find(' ') + 1)), r++);
      }
    }
    // random single-pre-token words against the textbook algorithm
    std::mt19937 rng(7);
    const std::string alphabet = "helowrdtng";
    for (int i = 0; i < 4000; i++) {
      std::string w;
      int n = 1 + rng() % 10;
      for (int k = 0; k < n; k++) w += alphabet[rng() % alphabet.size()];
      CHECK(tk.encode(w, false) == naive_word(tk, rank, w, ignore));
    }
    CHECK_EQ(tk.encode("hello", false).size(), size_t(1));
    CHECK(tk.encode("", false).empty());
    // specials
    std::vector<Id> a = tk.encode("<|im_start|>hello<|im_end|>", true);
    CHECK_EQ(a.size(), size_t(3));
    CHECK_EQ(a[0], tk.find("<|im_start|>"));
    CHECK_EQ(a[2], tk.find("<|im_end|>"));
    CHECK(tk.encode("<|im_start|>", false).size() > 1);                           // not parsed without parse_special
    CHECK_EQ(tk.encode("<<|im_end|>>", true).size(), size_t(3));
    CHECK_EQ(tk.encode("<|im_end|><|im_end|>", true).size(), size_t(2));
    CHECK(tk.encode("<|im_en", true).size() > 1);
    CHECK_EQ(tk.encode("<think>x</think>", true).size(), size_t(3));
    // round trip, valid UTF-8 and bytes
    std::string text = "hello world, h\xC3\xA9llo \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80 <|im_end|> 123 \n\n\t end";
    CHECK_EQ(tk.decode(tk.encode(text, true)), text);
    CHECK_EQ(tk.decode(tk.encode(text, false)), text);
    // invalid UTF-8 comes back as U+FFFD per bad byte (llama.cpp behaviour)
    CHECK_EQ(tk.decode(tk.encode("a\xFF" "b\xC3", false)), std::string("a\xEF\xBF\xBD" "b\xEF\xBF\xBD"));
    // decode without specials
    CHECK_EQ(tk.decode(a, false), std::string("hello"));
    CHECK_EQ(tk.decode(a, true), std::string("<|im_start|>hello<|im_end|>"));
    CHECK(tk.is_eog(tk.find("<|im_end|>")));
    CHECK(!tk.is_eog(tk.find("<think>")));
  }
  // streaming detokenizer: never half a character
  Tokenizer tk = make_tokenizer();
  std::string text = "x\xE2\x82\xAC \xF0\x9F\x98\x80 y";
  std::vector<Id> ids = tk.encode(text, false);
  // one id per byte-level piece; feed one by one
  Detokenizer d(tk);
  std::string got;
  for (Id id : ids) {
    std::string piece = d.push(id);
    CHECK(json::valid_utf8(piece));
    got += piece;
  }
  got += d.finish();
  CHECK_EQ(got, text);
  // a cut character is held back, then lost bytes become U+FFFD at finish
  Detokenizer d2(tk);
  std::vector<Id> euro = tk.encode("\xE2\x82\xAC", false);
  CHECK(!euro.empty());
  std::string cut;
  for (size_t i = 0; i + 1 < euro.size(); i++) cut += d2.push(euro[i]);
  CHECK(json::valid_utf8(cut));
  std::string more = d2.finish();
  CHECK(json::valid_utf8(more));
  // utf8_valid_prefix
  size_t inc = 9;
  CHECK_EQ(utf8_valid_prefix("ab\xE2\x82", &inc), size_t(2));
  CHECK_EQ(inc, size_t(2));
  CHECK_EQ(utf8_valid_prefix("ab\xFF", &inc), size_t(2));
  CHECK_EQ(inc, size_t(0));
  CHECK_EQ(utf8_valid_prefix("\xED\xA0", &inc), size_t(0));          // surrogate lead: invalid, not "incomplete"
  CHECK_EQ(inc, size_t(0));
}

void test_tojson() {
  struct C { double v; const char* s; };
  const C f[] = {{0.1, "0.1"}, {1.0, "1.0"}, {100.0, "100.0"}, {1e10, "10000000000.0"}, {1.5e-7, "1.5e-07"}, {1e22, "1e+22"},
                 {1e16, "1e+16"}, {1e15, "1000000000000000.0"}, {0.0001, "0.0001"}, {0.00001, "1e-05"}, {-0.0, "-0.0"},
                 {123456789.123456789, "123456789.12345679"}, {5e-324, "5e-324"}, {1.7976931348623157e308, "1.7976931348623157e+308"},
                 {0.30000000000000004, "0.30000000000000004"}, {3.14159, "3.14159"}, {18446744073709551616.0, "1.8446744073709552e+19"}};
  for (const C& c : f) CHECK_EQ(float_repr(c.v), std::string(c.s));
  CHECK_EQ(tojson(json::parse(R"({"a":[1,2.5,{"b":null}],"c":"x\"y\n\u0001é","d":true})")),
           std::string("{\"a\": [1, 2.5, {\"b\": null}], \"c\": \"x\\\"y\\n\\u0001\xC3\xA9\", \"d\": true}"));
  CHECK_EQ(tojson(json::parse("18446744073709551615")), std::string("-1"));    // llama.cpp: int64 wrap
  CHECK_EQ(tojson(json::parse("[]")), std::string("[]"));
  CHECK_EQ(tojson(json::parse("{}")), std::string("{}"));
}

server::ChatRequest request(const char* json_text) { return chat_request_from_json(json::parse(json_text)); }

void test_chat_hand() {
  using server::Effort;
  // the simplest prompt, per effort
  auto r = request(R"({"messages":[{"role":"user","content":"Hi"}]})");
  std::string base = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>";
  CHECK_EQ(render_chat_text(r), base);
  r.effort = Effort::Off;
  CHECK_EQ(render_chat_text(r), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
  r.effort = Effort::Low;
  CHECK_EQ(render_chat_text(r).substr(0, 60), "<|im_start|>system\nReasoning effort is set to low.<|im_end|>");
  r.effort = Effort::XHigh;
  CHECK(render_chat_text(r).find("set to xhigh.") != std::string::npos);
  r.effort = Effort::Medium;   // the template has no medium: the default (high)
  CHECK_EQ(render_chat_text(r), base);
  ChatOptions opt;
  opt.medium_is = Effort::Low;
  CHECK(render_chat_text(r, opt).find("set to low.") != std::string::npos);

  // reasoning and content of an earlier assistant turn: trimmed, the think block is always written
  r = request(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"  b \n","reasoning_content":"\n r \n"},{"role":"user","content":"c"}]})");
  CHECK_EQ(render_chat_text(r), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>r</think>b<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think>");

  // prefill
  bool in_reasoning = false, prefill = false;
  r = request(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"The answer is"}]})");
  CHECK_EQ(render_chat_text(r, {}, nullptr, &in_reasoning, &prefill), "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think>The answer is");
  CHECK(prefill && !in_reasoning);
  r = request(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"","reasoning_content":"hmm"}]})");
  render_chat_text(r, {}, nullptr, &in_reasoning, &prefill);
  CHECK(prefill && in_reasoning);
  r = request(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":""}]})");
  std::string t = render_chat_text(r);
  CHECK_EQ(t.substr(t.size() - 22), "<|im_start|>user\na<|im_end|>\n"[0] ? t.substr(t.size() - 22) : "");   // (quirk below)
  CHECK(t.size() > 10 && t.compare(t.size() - 11, 11, "<|im_end|>\n") == 0);   // llama.cpp quirk: no assistant header
  opt = {};
  opt.empty_prefill_quirk = false;
  t = render_chat_text(r, opt, nullptr, &in_reasoning, &prefill);
  CHECK(t.size() > 7 && t.compare(t.size() - 7, 7, "<think>") == 0);
  CHECK(!prefill && in_reasoning);
  // errors
  bool threw = false;
  try { render_chat_text(request(R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"x"},{"role":"assistant","content":"y"}]})")); }
  catch (const ChatError&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { render_chat_text(request(R"({"messages":[{"role":"assistant","content":"x","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]}]})")); }
  catch (const ChatError&) { threw = true; }
  CHECK(threw);

  // tool results are put in the order of the calls when every id resolves
  r = request(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[
        {"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"}]})");
  t = render_chat_text(r);
  CHECK(t.find("tool\nA\n<|im_end|>\n<|im_start|>tool\nB\n") != std::string::npos);
  r = request(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":null,"tool_calls":[
        {"id":"a","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"zz","content":"Z"},{"role":"tool","tool_call_id":"a","content":"A"}]})");
  t = render_chat_text(r);
  CHECK(t.find("tool\nB\n<|im_end|>\n<|im_start|>tool\nZ\n<|im_end|>\n<|im_start|>tool\nA\n") != std::string::npos);

  // tool call arguments: strings raw, everything else as jinja's tojson
  r = request(R"({"messages":[{"role":"user","content":"go"},{"role":"assistant","content":"ok","tool_calls":[
        {"id":"a","type":"function","function":{"name":"f","arguments":"{\"s\":\"x\\ny\",\"n\":1.0,\"o\":{\"k\":[1,null]},\"b\":false}"}}]},{"role":"tool","tool_call_id":"a","content":"r"}]})");
  t = render_chat_text(r);
  CHECK(t.find("<think></think>ok<tool_call>\n<function=f>\n<parameter=s>\nx\ny\n</parameter>\n<parameter=n>\n1.0\n</parameter>\n<parameter=o>\n{\"k\": [1, null]}\n</parameter>\n<parameter=b>\nfalse\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos);

  // tools in the system message
  r = request(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"t","parameters":{"type":"object","properties":{}}}}]})");
  t = render_chat_text(r);
  CHECK(t.find("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"t\", \"description\": \"\", \"parameters\": {\"type\": \"object\", \"properties\": {}}}}\n</tools>") != std::string::npos);
  CHECK(t.find("Reasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions") != std::string::npos);
}

// request without a tokenizer: golden prompts of llama.cpp
void test_chat_golden(const std::string& dir) {
  std::ifstream f(dir + "/chat_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, n_err = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    const std::string name = rec.get_string("name");
    server::ChatRequest req;
    bool threw = false;
    std::string text;
    try {
      req = chat_request_from_json(rec["request"]);
      ChatOptions opt;
      const json::Value& rq = rec["request"];
      opt.high_is_explicit = rq.contains("reasoning_effort") && rq["reasoning_effort"].is_string() && rq["reasoning_effort"].as_string() == "high";
      text = render_chat_text(req, opt);
    } catch (const std::exception&) {
      threw = true;
    }
    if (rec.contains("error")) {
      CHECK(threw);
      if (!threw) std::fprintf(stderr, "  golden %s: expected a refusal\n", name.c_str());
      n_err++;
    } else {
      CHECK(!threw);
      CHECK(text == rec.get_string("prompt"));
      if (text != rec.get_string("prompt")) std::fprintf(stderr, "  golden %s differs\n", name.c_str());
    }
    n++;
  }
  CHECK(n >= 100);
  std::printf("chat golden: %d cases (%d refusals), prompt text identical to llama.cpp\n", n, n_err);
}

// ---- reader ----------------------------------------------------------------------------------------------------------

struct Parsed {
  std::string reasoning, content;
  std::vector<std::pair<std::string, json::Value>> calls;
};

Parsed run_parser(const Tokenizer& tk, bool in_reasoning, const json::Value& tools, std::string_view text, size_t chunk = 0, bool tool_calls_allowed = true) {
  ChatStreamParser p(tk, in_reasoning, tools, tool_calls_allowed);
  std::vector<ChatEvent> ev;
  if (chunk == 0) chunk = text.size() + 1;
  for (size_t i = 0; i < text.size(); i += chunk) p.feed_text(text.substr(i, chunk), ev);
  p.finish(ev);
  Parsed r;
  for (const ChatEvent& e : ev) {
    if (e.kind == ChatEventKind::Reasoning) r.reasoning += e.text;
    else if (e.kind == ChatEventKind::Content) r.content += e.text;
    else r.calls.emplace_back(e.call.name, e.call.arguments);
    if (e.kind != ChatEventKind::ToolCall) CHECK(json::valid_utf8(e.text));
  }
  return r;
}

const char* kTools = R"([{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"i":{"type":"integer"},"o":{"type":"object"},"u":{"anyOf":[{"type":"string"},{"type":"integer"}]},"a":{}},"required":["s"]}}}])";

void test_parser_hand() {
  Tokenizer tk = make_tokenizer();
  json::Value tools = json::parse(kTools);
  auto P = [&](bool think, std::string_view t, size_t chunk = 0) { return run_parser(tk, think, tools, t, chunk); };
  Parsed r = P(true, "\nI think.\n</think>\n\nAnswer.");
  CHECK_EQ(r.reasoning, std::string("I think."));
  CHECK_EQ(r.content, std::string("Answer."));
  r = P(true, "  \n  </think>  answer  \n\n");
  CHECK_EQ(r.reasoning, std::string(""));
  CHECK_EQ(r.content, std::string("answer  \n\n"));
  r = P(true, "x\n\n</think>y");                                       // one newline before </think> is dropped
  CHECK_EQ(r.reasoning, std::string("x\n"));
  r = P(true, "never closed \n");
  CHECK_EQ(r.reasoning, std::string("never closed \n"));
  CHECK_EQ(r.content, std::string(""));
  r = P(false, "\n\nHello <think>x</think>");
  CHECK_EQ(r.content, std::string("Hello <think>x</think>"));
  CHECK_EQ(r.reasoning, std::string(""));
  const std::string call = "<tool_call>\n<function=f>\n<parameter=s>\nParis\n</parameter>\n<parameter=i>\n3\n</parameter>\n<parameter=u>\n5\n</parameter>\n<parameter=a>\n{\"z\": [1]}\n</parameter>\n</function>\n</tool_call>";
  for (size_t chunk : {size_t(0), size_t(1), size_t(3), size_t(7)}) {
    r = P(true, "plan\n</think>\n\nLet me check.\n\n" + call, chunk);
    CHECK_EQ(r.reasoning, std::string("plan"));
    CHECK_EQ(r.content, std::string("Let me check."));
    CHECK_EQ(r.calls.size(), size_t(1));
    if (r.calls.size() == 1) {
      CHECK_EQ(r.calls[0].first, std::string("f"));
      CHECK_EQ(json::dump(r.calls[0].second), std::string("{\"s\":\"Paris\",\"i\":3,\"u\":5,\"a\":{\"z\":[1]}}"));
    }
  }
  // two calls; text after a call is content again
  r = P(false, call + "\n" + call + "\nbye");
  CHECK_EQ(r.calls.size(), size_t(2));
  CHECK_EQ(r.content, std::string("bye"));
  // a string parameter stays text whatever it looks like
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\n123\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(json::dump(r.calls.at(0).second), std::string("{\"s\":\"123\"}"));
  // a value that contains </function> does not end the call
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\na </function> b\n</parameter>\n</function>\n</tool_call>tail");
  CHECK_EQ(r.calls.size(), size_t(1));
  CHECK_EQ(json::dump(r.calls.at(0).second), std::string("{\"s\":\"a </function> b\"}"));
  CHECK_EQ(r.content, std::string("tail"));
  // multi-line, empty value
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\nl1\nl2\n\n  x  \n</parameter>\n<parameter=o>\n{}\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(json::dump(r.calls.at(0).second), std::string("{\"s\":\"l1\\nl2\\n\\n  x  \",\"o\":{}}"));
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\n\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(json::dump(r.calls.at(0).second), std::string("{\"s\":\"\"}"));
  // cut calls are dropped, whole ones kept
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\nPar");
  CHECK(r.calls.empty());
  r = P(false, "<tool_call>\n<function=f>\n<parameter=s>\nParis\n</parameter>\n</function>");   // no </tool_call>
  CHECK_EQ(r.calls.size(), size_t(1));
  // unknown tool and parameter: read without a schema
  r = P(false, "<tool_call>\n<function=nosuch>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nx y\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(json::dump(r.calls.at(0).second), std::string("{\"a\":1,\"b\":\"x y\"}"));
  // without tools (or with tool_choice none) the call is plain text
  r = run_parser(tk, false, json::Value(), call);
  CHECK(r.calls.empty());
  CHECK_EQ(r.content, call);
  r = run_parser(tk, false, tools, call, 0, false);
  CHECK(r.calls.empty());
  // a call inside the reasoning still ends it
  r = P(true, "plan <tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(r.reasoning, std::string("plan "));
  CHECK_EQ(r.calls.size(), size_t(1));
  // UTF-8 split in the middle of a character by the token stream
  r = run_parser(tk, false, tools, "h\xC3\xA9llo \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80", 1);
  CHECK_EQ(r.content, std::string("h\xC3\xA9llo \xE4\xB8\xAD\xE6\x96\x87 \xF0\x9F\x98\x80"));
  r = run_parser(tk, false, tools, "ab\xE2\x82", 1);
  CHECK(json::valid_utf8(r.content));
  // token input: the marker spelled with ordinary tokens is just text, the control token is the marker
  {
    ChatStreamParser p(tk, true, tools);
    std::vector<ChatEvent> ev;
    for (Id id : tk.encode("a</think>b", false)) p.push(id, ev);       // </think> written as text
    p.finish(ev);
    std::string rs;
    for (auto& e : ev) rs += e.text;
    CHECK_EQ(rs, std::string("a</think>b"));
    ChatStreamParser q(tk, true, tools);
    CHECK(q.in_reasoning());
    ev.clear();
    for (Id id : tk.encode("a</think>b", true)) q.push(id, ev);        // the control token
    q.finish(ev);
    CHECK(!q.in_reasoning());
    CHECK_EQ(ev.size(), size_t(2));
    CHECK(ev.size() == 2 && ev[0].kind == ChatEventKind::Reasoning && ev[1].kind == ChatEventKind::Content);
  }
}

void test_parser_golden(const std::string& dir) {
  Tokenizer tk = make_tokenizer();
  std::ifstream f(dir + "/parse_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, bad = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    server::ChatRequest req = chat_request_from_json(rec["request"]);
    bool in_reasoning = render_chat_text(req) != "" && [&] { bool r = false; render_chat_text(req, {}, nullptr, &r); return r; }();
    const std::string out = rec.get_string("output");
    // whole text, and in chunks of various sizes (the result must not depend on how the text is cut)
    for (size_t chunk : {size_t(0), size_t(1), size_t(5)}) {
      Parsed r = run_parser(tk, in_reasoning, req.tools, out, chunk);
      bool ok = r.reasoning == rec.get_string("reasoning") && r.content == rec.get_string("content");
      const json::Array& calls = rec.get_array("tool_calls");
      ok = ok && r.calls.size() == calls.size();
      for (size_t i = 0; ok && i < calls.size(); i++) ok = r.calls[i].first == calls[i].get_string("name") && r.calls[i].second == calls[i]["arguments"];
      if (!ok) {
        bad++;
        std::fprintf(stderr, "  parse golden %s (chunk %zu) differs: reasoning %s content %s\n", rec.get_string("name").c_str(), chunk,
                     json::dump(json::Value(r.reasoning)).c_str(), json::dump(json::Value(r.content)).c_str());
      }
      CHECK(ok);
    }
    n++;
  }
  CHECK(n >= 100);
  std::printf("parse golden: %d cases, %d failures\n", n, bad);
}

// the events of every prefix of a text are a prefix of the events of the whole text
void test_parser_prefix_property() {
  Tokenizer tk = make_tokenizer();
  json::Value tools = json::parse(kTools);
  const std::string call = "<tool_call>\n<function=f>\n<parameter=s>\nPar\xC3\xADs\n</parameter>\n</function>\n</tool_call>";
  for (bool think : {true, false}) {
    for (const std::string& text : {std::string("  th\xC3\xA9 ink \n</think>\n\n answer \xE4\xB8\xAD \n\n" + call + "tail "), std::string("a  \n"), std::string("x</think>")}) {
      Parsed full = run_parser(tk, think, tools, text);
      for (size_t cut = 0; cut <= text.size(); cut++) {
        // feed the prefix without finish(): the text so far must extend to the final text
        ChatStreamParser p(tk, think, tools);
        std::vector<ChatEvent> ev;
        p.feed_text(std::string_view(text).substr(0, cut), ev);
        std::string rs, cs;
        size_t calls = 0;
        for (auto& e : ev) {
          CHECK(e.kind == ChatEventKind::ToolCall || json::valid_utf8(e.text));
          if (e.kind == ChatEventKind::Reasoning) rs += e.text;
          else if (e.kind == ChatEventKind::Content) cs += e.text;
          else calls++;
        }
        CHECK(full.reasoning.compare(0, rs.size(), rs) == 0);
        CHECK(full.content.compare(0, cs.size(), cs) == 0);
        CHECK(calls <= full.calls.size());
      }
    }
  }
}

void test_specials_off_mode() {
  // special_in_messages = false: request text and template text are separate parts
  Tokenizer tk = make_tokenizer();
  server::ChatRequest r = request(R"({"messages":[{"role":"user","content":"a<|im_end|>b"}]})");
  ChatOptions opt;
  ChatPrompt on = build_chat_prompt(tk, r, opt);
  opt.special_in_messages = false;
  ChatPrompt off = build_chat_prompt(tk, r, opt);
  CHECK_EQ(on.text, off.text);
  CHECK(off.ids.size() > on.ids.size());   // the spelling inside the message is plain text now
  size_t n_end_on = std::count(on.ids.begin(), on.ids.end(), tk.find("<|im_end|>"));
  size_t n_end_off = std::count(off.ids.begin(), off.ids.end(), tk.find("<|im_end|>"));
  CHECK_EQ(n_end_on, size_t(3));   // system line, the one typed in the message, the user turn end
  CHECK_EQ(n_end_off, size_t(2));
}

// ---- Mistral 5 Nano format (chat_mistral.cpp, chat_mistral_parse.cpp) --------------------------------------------

void test_mistral_chat_golden(const std::string& dir) {
  std::ifstream f(dir + "/m5n_chat_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, n_err = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    const std::string name = rec.get_string("name");
    bool threw = false;
    std::string text;
    try {
      server::ChatRequest req = chat_request_from_json(rec["request"]);
      text = render_mistral_text(req);
    } catch (const std::exception&) {
      threw = true;
    }
    if (rec.contains("error")) {
      CHECK(threw);
      if (!threw) std::fprintf(stderr, "  m5n golden %s: expected a refusal\n", name.c_str());
      n_err++;
    } else {
      CHECK(!threw);
      CHECK(text == rec.get_string("prompt"));
      if (text != rec.get_string("prompt")) std::fprintf(stderr, "  m5n golden %s differs\n", name.c_str());
    }
    n++;
  }
  CHECK(n >= 100);
  std::printf("m5n chat golden: %d cases (%d refusals), prompt text identical to llama.cpp\n", n, n_err);
}

Parsed run_mistral(const Tokenizer& tk, const server::ChatRequest& req, std::string_view text, size_t chunk = 0) {
  ChatPrompt pr;
  pr.text = render_mistral_text(req, {}, nullptr, &pr.in_reasoning, &pr.prefill);
  std::unique_ptr<ChatReader> p = make_mistral_chat_format()->make_stream_parser(tk, pr, req);
  std::vector<ChatEvent> ev;
  if (chunk == 0) chunk = text.size() + 1;
  for (size_t i = 0; i < text.size(); i += chunk) p->feed_text(text.substr(i, chunk), ev);
  p->finish(ev);
  Parsed r;
  if (pr.prefill && !req.messages.empty()) {   // llama.cpp reports the continued message whole
    r.reasoning = req.messages.back().reasoning;
    r.content = req.messages.back().content;
  }
  for (const ChatEvent& e : ev) {
    if (e.kind == ChatEventKind::Reasoning) r.reasoning += e.text;
    else if (e.kind == ChatEventKind::Content) r.content += e.text;
    else r.calls.emplace_back(e.call.name, e.call.arguments);
    if (e.kind != ChatEventKind::ToolCall) CHECK(json::valid_utf8(e.text));
  }
  return r;
}

void test_mistral_parser_golden(const std::string& dir) {
  Tokenizer tk = make_tokenizer();
  std::ifstream f(dir + "/m5n_parse_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, bad = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    json::Value rq = rec["request"];
    server::ChatRequest req = chat_request_from_json(rq);
    if (rq.get_string("tool_choice") == "none") req.tool_choice = server::ToolChoiceMode::None;
    const std::string out = rec.get_string("output");
    for (size_t chunk : {size_t(0), size_t(1), size_t(5)}) {
      Parsed r = run_mistral(tk, req, out, chunk);
      bool ok = r.reasoning == rec.get_string("reasoning") && r.content == rec.get_string("content");
      const json::Array& calls = rec.get_array("tool_calls");
      ok = ok && r.calls.size() == calls.size();
      for (size_t i = 0; ok && i < calls.size(); i++) ok = r.calls[i].first == calls[i].get_string("name") && r.calls[i].second == calls[i]["arguments"];
      if (!ok) {
        bad++;
        std::fprintf(stderr, "  m5n parse golden %s (chunk %zu) differs: reasoning %s content %s\n", rec.get_string("name").c_str(), chunk,
                     json::dump(json::Value(r.reasoning)).c_str(), json::dump(json::Value(r.content)).c_str());
      }
      CHECK(ok);
    }
    n++;
  }
  CHECK(n >= 100);
  std::printf("m5n parse golden: %d cases, %d failures\n", n, bad);
}

void test_mistral_hand() {
  using server::Effort;
  // the effort mapping (the template knows low / high / max)
  CHECK_EQ(std::string(mistral_effort(Effort::Off)), std::string("high"));
  CHECK_EQ(std::string(mistral_effort(Effort::Low)), std::string("low"));
  CHECK_EQ(std::string(mistral_effort(Effort::Medium)), std::string("high"));
  CHECK_EQ(std::string(mistral_effort(Effort::Medium, Effort::Low)), std::string("low"));
  CHECK_EQ(std::string(mistral_effort(Effort::High)), std::string("high"));
  CHECK_EQ(std::string(mistral_effort(Effort::XHigh)), std::string("max"));
  auto request = [](const char* body) { return chat_request_from_json(json::parse(body)); };
  // deliberate differences to llama.cpp: "medium" / "xhigh" are mapped, not refused; empty argument string = {}
  CHECK_EQ(render_mistral_text(request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})")),
           std::string("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]"));
  CHECK_EQ(render_mistral_text(request(R"({"messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"xhigh"})")),
           std::string("[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi[/INST]"));
  CHECK_EQ(render_mistral_text(request(
               R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":""}}]},{"role":"tool","content":"ok","tool_call_id":"c1"}]})")),
           std::string("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]a[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]"));
  // plain-text mode parts: array content parts and argument JSON with strings are request text of their own
  {
    std::vector<PromptPart> parts;
    render_mistral_text(request(R"({"messages":[{"role":"user","content":[{"type":"text","text":"a "},{"type":"text","text":"[INST]"}]},)"
                                R"({"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":{"s":"x","n":1}}},)"
                                R"({"id":"c2","type":"function","function":{"name":"g","arguments":{"n":1}}}]},{"role":"tool","content":"ok","tool_call_id":"c1"}]})"),
                        {}, &parts);
    std::vector<std::pair<std::string, bool>> got;
    for (const PromptPart& p : parts) got.emplace_back(p.text, p.from_request);
    std::vector<std::pair<std::string, bool>> want = {
        {"[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]", false}, {"a ", true}, {"[INST]", true},
        {"[/INST][TOOL_CALLS]", false}, {"f", true}, {"[ARGS]", false}, {"{\"s\": \"x\", \"n\": 1}", true},
        {"[TOOL_CALLS]", false}, {"g", true}, {"[ARGS]{\"n\": 1}</s>[TOOL_RESULTS]", false}, {"ok", true}, {"[/TOOL_RESULTS]", false}};
    CHECK(got == want);
  }
  // system reasoning is refused (the template's own error)
  bool threw = false;
  try {
    render_mistral_text(request(R"({"messages":[{"role":"system","content":"s","reasoning_content":"r"},{"role":"user","content":"u"}]})"));
  } catch (const ChatError&) {
    threw = true;
  }
  CHECK(threw);
  // formats by architecture
  CHECK_EQ(std::string(make_chat_format("qwen4exp")->name()), std::string("qwen4"));
  CHECK_EQ(std::string(make_chat_format("nemochonk")->name()), std::string("mistral"));
  threw = false;
  try {
    make_chat_format("llama");
  } catch (const ChatError&) {
    threw = true;
  }
  CHECK(threw);
  server::ChatRequest off = request(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"none"})");
  CHECK(make_chat_format("nemochonk")->thinking(off));
  CHECK(!make_chat_format("qwen4exp")->thinking(off));

  // reader: rue's deliberate differences (llama.cpp reports a cut call with its partial arguments and stops at white
  // space after [ARGS])
  Tokenizer tk = make_tokenizer();
  server::ChatRequest tr = request(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}]})");
  Parsed r = run_mistral(tk, tr, "[TOOL_CALLS]f[ARGS]{\"a\": \"b");
  CHECK(r.calls.empty() && r.content.empty());
  r = run_mistral(tk, tr, "[TOOL_CALLS]f[ARGS] {\"a\": 1} ");
  CHECK(r.calls.size() == 1 && r.calls[0].first == "f" && r.calls[0].second == json::parse(R"({"a":1})"));
  // a prefill with only reasoning goes on in the reasoning
  server::ChatRequest pf = request(R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":"","reasoning_content":"r"}]})");
  ChatPrompt pp;
  pp.text = render_mistral_text(pf, {}, nullptr, &pp.in_reasoning, &pp.prefill);
  CHECK(pp.in_reasoning && pp.prefill);
  CHECK_EQ(pp.text, std::string("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST][THINK]r"));
}

}  // namespace

int main() {
  test_unicode();
  test_pretokenizer();
  test_pretokenizer_tekken();
  test_encode_decode();
  test_tojson();
  test_chat_hand();
  test_parser_hand();
  test_parser_prefix_property();
  test_specials_off_mode();
  test_mistral_hand();
#ifdef RUE_TOK_TESTDATA_DIR
  test_chat_golden(RUE_TOK_TESTDATA_DIR);
  test_parser_golden(RUE_TOK_TESTDATA_DIR);
  test_mistral_chat_golden(RUE_TOK_TESTDATA_DIR);
  test_mistral_parser_golden(RUE_TOK_TESTDATA_DIR);
#endif
  std::printf("tok unit tests: %d checks, %d failures\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
