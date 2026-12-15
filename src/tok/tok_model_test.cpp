// Model tests of src/tok (label model): the real tokenizer of $RUE_MODEL against llama.cpp.
//
//   * the tokenizer torture file and the four campaign prompts: ids identical to the oracle's ($RUE_LAB/oracle/tok)
//   * the chat golden cases (testdata/chat_golden.jsonl, made by llama.cpp's server code): prompt text and ids identical
//   * the reader golden cases (testdata/parse_golden.jsonl) through real token ids
//   * round trip decode(encode(x)) == x and encode speed on the corpus (RUE_TOK_CORPUS, made by tools/mkcorpus.py)
//   * if RUE_ORACLE_BATCH points at the oracle_batch tool: a line-by-line differential run against llama.cpp on the corpus
// Exit code 77 (skipped) without RUE_MODEL.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "tok/chat.hpp"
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

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool exists(const std::string& path) { return std::ifstream(path).good(); }

std::vector<Id> ids_of(const json::Value& arr) {
  std::vector<Id> v;
  for (const json::Value& x : arr.as_array()) v.push_back(static_cast<Id>(x.as_int()));
  return v;
}

std::vector<Id> ids_from_txt(const std::string& path) {
  std::istringstream ss(read_file(path));   // whitespace separated
  std::vector<Id> v;
  long x;
  while (ss >> x) v.push_back(static_cast<Id>(x));
  return v;
}

void test_vocab(const Tokenizer& tk) {
  CHECK(tk.n_vocab() == 248320);
  CHECK(tk.eos() == 248046);
  CHECK(tk.pad() == 248044);
  CHECK(tk.find("<|im_start|>") == 248045);
  CHECK(tk.find("<|im_end|>") == 248046);
  CHECK(tk.find("<think>") == 248068);
  CHECK(tk.find("</think>") == 248069);
  CHECK(tk.find("<tool_call>") == 248058);
  CHECK(tk.find("</tool_call>") == 248059);
  CHECK(tk.type(248045) == TokenType::Control);
  CHECK(tk.is_eog(248046) && tk.is_eog(248044) && !tk.is_eog(248045));
  std::vector<Id> hello = tk.encode("Hello, my name is", false);
  CHECK((hello == std::vector<Id>{9419, 11, 821, 803, 369}));   // docs/MODEL.md section 10
}

void test_oracle_fixtures(const Tokenizer& tk, const std::string& lab) {
  const std::string dir = lab + "/oracle/tok";
  if (!exists(dir + "/torture.txt")) {
    std::printf("oracle fixtures not found in %s: skipped\n", dir.c_str());
    return;
  }
  std::string torture = read_file(dir + "/torture.txt");
  for (bool special : {false, true}) {
    json::Value ref = json::parse(read_file(dir + (special ? "/torture.special.tok.json" : "/torture.plain.tok.json")));
    std::vector<Id> want = ids_of(ref["ids"]);
    std::vector<Id> got = tk.encode(torture, special);
    CHECK(got == want);
    std::printf("torture (%s): %zu ids, %s\n", special ? "parse_special" : "plain", got.size(), got == want ? "identical" : "DIFFERENT");
    CHECK(tk.decode(got) == torture);
  }
  // the campaign prompts: chat requests -> ids
  for (const char* name : {"code", "think", "edit8k", "ctx40k"}) {
    for (const char* variant : {"request", "kwargs"}) {
      std::string base = dir + "/" + name + "." + variant;
      if (!exists(base + ".ids.txt")) continue;
      json::Value body = json::parse(read_file(base + ".json"));
      server::ChatRequest req = chat_request_from_json(body);
      ChatOptions opt;
      opt.high_is_explicit = body.contains("reasoning_effort") && body["reasoning_effort"].is_string() && body["reasoning_effort"].as_string() == "high";
      double t0 = now_s();
      ChatPrompt p = build_chat_prompt(tk, req, opt);
      double dt = now_s() - t0;
      std::vector<Id> want = ids_from_txt(base + ".ids.txt");
      bool ok = p.ids == want;
      CHECK(ok);
      std::printf("campaign %-7s %-8s effort=%-5s %6zu tokens: %s (%.2f ms)\n", name, variant, p.effort.c_str(), p.ids.size(),
                  ok ? "identical to llama.cpp" : "DIFFERENT", dt * 1e3);
      if (std::string(name) == "ctx40k") CHECK(dt < 0.1);
    }
  }
}

void test_chat_golden(const Tokenizer& tk, const std::string& dir) {
  std::ifstream f(dir + "/chat_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, same = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    if (rec.contains("error")) continue;
    const json::Value& rq = rec["request"];
    server::ChatRequest req = chat_request_from_json(rq);
    ChatOptions opt;
    opt.high_is_explicit = rq.contains("reasoning_effort") && rq["reasoning_effort"].is_string() && rq["reasoning_effort"].as_string() == "high";
    ChatPrompt p = build_chat_prompt(tk, req, opt);
    bool ok = p.text == rec.get_string("prompt") && p.ids == ids_of(rec["ids"]);
    if (!ok) std::fprintf(stderr, "  chat golden %s DIFFERENT\n", rec.get_string("name").c_str());
    CHECK(ok);
    n++;
    same += ok;
  }
  std::printf("chat golden: %d/%d requests give llama.cpp's prompt and ids\n", same, n);
  CHECK(n >= 100);
}

void test_parse_golden(const Tokenizer& tk, const std::string& dir) {
  std::ifstream f(dir + "/parse_golden.jsonl");
  CHECK(bool(f));
  std::string line;
  int n = 0, same = 0;
  while (std::getline(f, line)) {
    json::Value rec = json::parse(line);
    server::ChatRequest req = chat_request_from_json(rec["request"]);
    ChatPrompt prompt = build_chat_prompt(tk, req);
    std::vector<Id> ids = tk.encode(rec.get_string("output"), true);
    ChatStreamParser parser(tk, prompt.in_reasoning, req.tools);
    std::vector<ChatEvent> ev;
    for (Id id : ids) parser.push(id, ev);
    parser.finish(ev);
    std::string reasoning, content;
    std::vector<std::pair<std::string, json::Value>> calls;
    for (auto& e : ev) {
      if (e.kind == ChatEventKind::Reasoning) reasoning += e.text;
      else if (e.kind == ChatEventKind::Content) content += e.text;
      else calls.emplace_back(e.call.name, e.call.arguments);
    }
    const json::Array& want = rec.get_array("tool_calls");
    bool ok = reasoning == rec.get_string("reasoning") && content == rec.get_string("content") && calls.size() == want.size();
    for (size_t i = 0; ok && i < want.size(); i++) ok = calls[i].first == want[i].get_string("name") && calls[i].second == want[i]["arguments"];
    if (!ok) std::fprintf(stderr, "  parse golden %s DIFFERENT\n", rec.get_string("name").c_str());
    CHECK(ok);
    n++;
    same += ok;
  }
  std::printf("reader golden (token ids in): %d/%d outputs read like llama.cpp\n", same, n);
  CHECK(n >= 100);
}

struct Lines {
  std::string text;
  std::vector<std::pair<size_t, size_t>> spans;
};

void test_corpus(const Tokenizer& tk, const std::string& corpus, const char* oracle_batch) {
  const char* files[] = {"src.txt", "multi.txt", "soup_valid.txt", "soup_bytes.bin", "special.txt", "weird_ws.txt", "longlines.txt", "tokens.bin"};
  double total_mb = 0, enc_s = 0;
  size_t total_tokens = 0, round_trip_bytes = 0, diff_bytes = 0, diff_lines = 0, diff_bad = 0;
  for (const char* name : files) {
    std::string path = corpus + "/" + name;
    if (!exists(path)) continue;
    std::string text = read_file(path);
    const bool valid = std::string(name) != "soup_bytes.bin" && std::string(name) != "tokens.bin";   // those two hold bytes that are no UTF-8
    for (bool special : {false, true}) {
      std::vector<Id> ids;
      double t0 = now_s();
      tk.encode(text, special, ids);
      double dt = now_s() - t0;
      total_mb += text.size() / 1e6;
      enc_s += dt;
      std::printf("  %-15s %-8s %6.1f MB %9zu tokens  %7.1f ms  %6.1f MB/s  %5.2f M tokens/s\n", name, special ? "special" : "plain", text.size() / 1e6,
                  ids.size(), dt * 1e3, text.size() / 1e6 / dt, ids.size() / dt / 1e6);
      total_tokens += ids.size();
      std::string back = tk.decode(ids);
      if (valid) {
        CHECK(back == text);
        if (back != text) std::fprintf(stderr, "  round trip of %s (%s) FAILED\n", name, special ? "special" : "plain");
        else round_trip_bytes += text.size();
      } else {
        // invalid UTF-8: llama.cpp replaces every bad byte by U+FFFD (and keeps encoded surrogates), so what comes back is
        // the text with exactly that done to it
        std::string expect;
        for (uint32_t c : uni::decode_utf8(text)) uni::append_utf8(expect, c);
        CHECK(back == expect);
        if (back == expect) round_trip_bytes += text.size();
      }
    }
    // streaming detokenizer on a prefix of the file: the pieces concatenate to the whole text and are valid UTF-8 each
    if (valid) {
      std::vector<Id> ids = tk.encode(std::string_view(text).substr(0, 2000000), false);
      Detokenizer d(tk, true);
      std::string got;
      bool all_valid = true;
      for (Id id : ids) {
        std::string piece = d.push(id);
        all_valid = all_valid && json::valid_utf8(piece);
        got += piece;
      }
      got += d.finish();
      CHECK(all_valid);
      CHECK(got == tk.decode(ids, true));
    }
    if (oracle_batch) {
      for (bool special : {false, true}) {
        std::string cmd = std::string(oracle_batch) + " lines " + path + (special ? " --parse-special" : "") + " 2>/dev/null";
        FILE* p = popen(cmd.c_str(), "r");
        CHECK(p != nullptr);
        if (!p) continue;
        // our lines
        size_t pos = 0, lineno = 0, bad_here = 0;
        std::vector<Id> mine;
        std::string line;
        char buf[1 << 16];
        std::string pending;
        auto compare_line = [&](const std::string& oline) {
          size_t e = text.find('\n', pos);
          if (e == std::string::npos) e = text.size();
          mine.clear();
          tk.encode(std::string_view(text).substr(pos, e - pos), special, mine);
          std::string m;
          for (size_t k = 0; k < mine.size(); k++) { if (k) m += ','; m += std::to_string(mine[k]); }
          if (m != oline) {
            bad_here++;
            if (bad_here <= 3) std::fprintf(stderr, "  DIFF %s line %zu\n", name, lineno);
          }
          pos = e + 1;
          lineno++;
        };
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, p)) > 0) {
          pending.append(buf, n);
          size_t s = 0, nl;
          while ((nl = pending.find('\n', s)) != std::string::npos) {
            compare_line(pending.substr(s, nl - s));
            s = nl + 1;
          }
          pending.erase(0, s);
        }
        pclose(p);
        CHECK(bad_here == 0);
        diff_bytes += text.size();
        diff_lines += lineno;
        diff_bad += bad_here;
      }
    }
  }
  std::printf("corpus: %.1f MB encoded (both modes) in %.2f s = %.1f MB/s, %.1f M tokens/s; %.1f MB round-tripped exactly\n", total_mb, enc_s,
              total_mb / enc_s, total_tokens / enc_s / 1e6, round_trip_bytes / 1e6);
  if (oracle_batch)
    std::printf("differential vs llama.cpp (oracle_batch lines): %.1f MB in %zu lines (plain and parse_special): %zu differing lines\n", diff_bytes / 1e6,
                diff_lines, diff_bad);
  else
    std::printf("differential vs llama.cpp: not run (set RUE_ORACLE_BATCH)\n");
}

}  // namespace

int main() {
  std::string model = env_str("RUE_MODEL");
  if (model.empty() || !exists(model)) {
    std::printf("RUE_MODEL not set or missing: skipped\n");
    return 77;
  }
  try {
    gguf::File f = gguf::File::open(model);
    double t0 = now_s();
    Tokenizer tk = Tokenizer::load(f);
    std::printf("tokenizer loaded in %.0f ms\n", (now_s() - t0) * 1e3);
    test_vocab(tk);
    const std::string lab = env_str("RUE_LAB");
    if (!lab.empty()) test_oracle_fixtures(tk, lab);
#ifdef RUE_TOK_TESTDATA_DIR
    test_chat_golden(tk, RUE_TOK_TESTDATA_DIR);
    test_parse_golden(tk, RUE_TOK_TESTDATA_DIR);
#endif
    std::string corpus = env_str("RUE_TOK_CORPUS", env_str("RUE_DEV").empty() ? "" : env_str("RUE_DEV") + "/corpus");
    if (!corpus.empty() && exists(corpus + "/src.txt")) test_corpus(tk, corpus, std::getenv("RUE_ORACLE_BATCH"));
    else std::printf("corpus not found (RUE_TOK_CORPUS): round trip and differential skipped\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::printf("tok model tests: %d checks, %d failures\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
