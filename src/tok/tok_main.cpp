// rue-tok: tokenizer and chat-format tool for scripts and debugging.
//
//   rue-tok [--model GGUF] info
//   rue-tok [--model GGUF] dump-pieces                  every vocabulary entry as bytes, three lines each (test corpus)
//   rue-tok [--model GGUF] encode [--special] [--pieces] (--file FILE | --text TEXT | TEXT...)   ids as JSON
//   rue-tok [--model GGUF] decode [--no-special] ID...                                          text on stdout
//   rue-tok [--model GGUF] lines [--special] [--add-special] [--whole] FILE   one comma separated id list per input line
//                                                       (newline kept out; --whole: the whole file is one text)
//   rue-tok [--model GGUF] detok [--no-special] FILE    every line an id list as `lines` writes it -> the hex bytes of its decode
//   rue-tok [--model GGUF] bench FILE [--special] [--repeat N]
//   rue-tok [--model GGUF] chat REQUEST.json [--effort E] [--prompt] [--no-special-in-messages]   ids of a chat request
//   rue-tok [--model GGUF] parse-dir DIR   every DIR/NAME.json {"request","output"} -> NAME.mine.json (reasoning, content, tool calls)
//   rue-tok [--model GGUF] chat-dir DIR [flags as chat]   every DIR/NAME.json -> DIR/NAME.mine.json (for the oracle comparison)
//
// --model defaults to $RUE_MODEL. Output is one JSON object (or array) on stdout.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "json/json.hpp"
#include "tok/chat.hpp"
#include "tok/chat_format.hpp"
#include "tok/chat_json.hpp"
#include "tok/tokenizer.hpp"

#include <dirent.h>
#include <algorithm>

using namespace rue;
using namespace rue::tok;

namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

[[noreturn]] void usage() {
  std::fputs(
      "usage: rue-tok [--model GGUF] info\n"
      "       rue-tok [--model GGUF] encode [--special] [--pieces] (--file FILE | --text TEXT | TEXT...)\n"
      "       rue-tok [--model GGUF] decode [--no-special] ID...\n"
      "       rue-tok [--model GGUF] lines [--special] [--add-special] [--whole] FILE\n"
      "       rue-tok [--model GGUF] detok [--no-special] FILE\n"
      "       rue-tok [--model GGUF] bench FILE [--special] [--repeat N]\n",
      stderr);
  std::exit(2);
}

void print_ids(const std::vector<Id>& ids) {
  std::string s = "[";
  for (size_t i = 0; i < ids.size(); i++) {
    if (i) s += ',';
    s += std::to_string(ids[i]);
  }
  s += "]";
  std::fwrite(s.data(), 1, s.size(), stdout);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model = env_str("RUE_MODEL");
    int i = 1;
    for (; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--model" && i + 1 < argc) model = argv[++i];
      else break;
    }
    if (i >= argc) usage();
    std::string cmd = argv[i++];
    if (model.empty()) fail("no model: set RUE_MODEL or pass --model");
    gguf::File f = gguf::File::open(model);
    Tokenizer tk = Tokenizer::load(f);

    if (cmd == "info") {
      size_t kinds[7] = {0};
      for (size_t k = 0; k < tk.n_vocab(); k++) kinds[static_cast<int>(tk.type(static_cast<Id>(k)))]++;
      std::printf("{\"n_vocab\":%zu,\"eos\":%d,\"pad\":%d,\"normal\":%zu,\"control\":%zu,\"user_defined\":%zu,\"unknown\":%zu,\"unused\":%zu,\"byte\":%zu}\n",
                  tk.n_vocab(), tk.eos(), tk.pad(), kinds[1], kinds[3], kinds[4], kinds[2], kinds[5], kinds[6]);
      return 0;
    }
    if (cmd == "chat" || cmd == "chat-dir") {
      tok::ChatOptions opt;
      bool prompt = false;
      std::string file;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--prompt") prompt = true;
        else if (a == "--no-special-in-messages") opt.special_in_messages = false;
        else if (a == "--no-empty-prefill-quirk") opt.empty_prefill_quirk = false;
        else if (a == "--effort" && i + 1 < argc) { setenv("RUE_TOK_EFFORT", argv[++i], 1); }
        else file = a;
      }
      if (file.empty()) usage();
      std::unique_ptr<tok::ChatFormat> fmt = tok::make_chat_format(f.get_string("general.architecture"));
      auto run_one = [&](const std::string& path, bool want_prompt) -> json::Value {
        json::Value body = json::parse(read_file(path));
        opt.high_is_explicit = body.contains("reasoning_effort") && body["reasoning_effort"].is_string() && body["reasoning_effort"].as_string() == "high";
        if (const char* e = std::getenv("RUE_TOK_EFFORT")) body.set("reasoning_effort", std::string(e));
        json::Value res = json::Value::object();
        try {
          server::ChatRequest req = tok::chat_request_from_json(body);
          tok::ChatPrompt p = fmt->build_prompt(tk, req, opt);
          if (want_prompt) res.set("prompt", p.text);
          res.set("n_tokens", p.ids.size());
          json::Value ids = json::Value::array();
          for (Id id : p.ids) ids.push_back(id);
          res.set("ids", std::move(ids));
          res.set("effort", p.effort);
          res.set("in_reasoning", p.in_reasoning);
          res.set("prefill", p.prefill);
        } catch (const std::exception& e) {
          res = json::Value::object();
          res.set("error", std::string(e.what()));
        }
        return res;
      };
      if (cmd == "chat") {
        std::printf("%s\n", json::dump(run_one(file, prompt), 1).c_str());
        return 0;
      }
      std::vector<std::string> names;
      if (DIR* d = opendir(file.c_str())) {
        while (dirent* e = readdir(d)) {
          std::string n = e->d_name;
          if (n.size() > 5 && n.substr(n.size() - 5) == ".json" && n.find(".oracle.") == std::string::npos && n.find(".mine.") == std::string::npos)
            names.push_back(n.substr(0, n.size() - 5));
        }
        closedir(d);
      }
      std::sort(names.begin(), names.end());
      for (const std::string& n : names) {
        std::string outp = file + "/" + n + ".mine.json";
        std::string s = json::dump(run_one(file + "/" + n + ".json", true), 1) + "\n";
        FILE* f = std::fopen(outp.c_str(), "wb");
        if (!f) fail("cannot write %s", outp.c_str());
        std::fwrite(s.data(), 1, s.size(), f);
        std::fclose(f);
      }
      std::fprintf(stderr, "chat-dir: %zu cases\n", names.size());
      return 0;
    }
    if (cmd == "parse-dir") {
      // every DIR/NAME.json = {"request": ..., "output": "text"} -> DIR/NAME.mine.json: what ChatStreamParser makes of the
      // generated text (tokenised with control tokens parsed, fed token by token), as {"reasoning","content","tool_calls"}
      std::string dir = i < argc ? argv[i] : "";
      if (dir.empty()) usage();
      std::vector<std::string> names;
      if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
          std::string n = e->d_name;
          if (n.size() > 5 && n.substr(n.size() - 5) == ".json" && n.find(".oracle.") == std::string::npos && n.find(".mine.") == std::string::npos)
            names.push_back(n.substr(0, n.size() - 5));
        }
        closedir(d);
      }
      std::sort(names.begin(), names.end());
      std::unique_ptr<tok::ChatFormat> fmt = tok::make_chat_format(f.get_string("general.architecture"));
      const bool qwen = std::string_view(fmt->name()) == "qwen4";
      for (const std::string& n : names) {
        json::Value c = json::parse(read_file(dir + "/" + n + ".json"));
        const json::Value& request = c["request"];
        json::Value res = json::Value::object();
        try {
          server::ChatRequest req = tok::chat_request_from_json(request);
          if (!qwen && request.get_string("tool_choice") == "none") req.tool_choice = server::ToolChoiceMode::None;
          tok::ChatOptions opt;
          tok::ChatPrompt prompt = fmt->build_prompt(tk, req, opt);
          std::vector<Id> ids = tk.encode(c.get_string("output"), true);
          std::unique_ptr<tok::ChatReader> parser = qwen ? std::make_unique<tok::ChatStreamParser>(tk, prompt.in_reasoning, req.tools)
                                                         : fmt->make_stream_parser(tk, prompt, req);
          std::vector<tok::ChatEvent> ev;
          for (Id id : ids) parser->push(id, ev);
          parser->finish(ev);
          std::string reasoning, content;
          if (!qwen && prompt.prefill && !req.messages.empty()) {
            // llama.cpp reports the continued message whole: the prefilled reasoning and content come first
            reasoning = req.messages.back().reasoning;
            content = req.messages.back().content;
          }
          json::Value calls = json::Value::array();
          for (const auto& e : ev) {
            if (e.kind == tok::ChatEventKind::Reasoning) reasoning += e.text;
            else if (e.kind == tok::ChatEventKind::Content) content += e.text;
            else {
              json::Value one = json::Value::object();
              one.set("name", e.call.name);
              one.set("arguments", e.call.arguments);
              calls.push_back(std::move(one));
            }
          }
          res.set("reasoning", reasoning);
          res.set("content", content);
          res.set("tool_calls", std::move(calls));
          res.set("n_events", ev.size());
        } catch (const std::exception& e) {
          res.set("error", std::string(e.what()));
        }
        std::string outp = dir + "/" + n + ".mine.json";
        std::string s = json::dump(res, 1) + "\n";
        FILE* f = std::fopen(outp.c_str(), "wb");
        if (!f) fail("cannot write %s", outp.c_str());
        std::fwrite(s.data(), 1, s.size(), f);
        std::fclose(f);
      }
      std::fprintf(stderr, "parse-dir: %zu cases\n", names.size());
      return 0;
    }
    if (cmd == "dump-pieces") {
      // every vocabulary entry as its bytes (control tokens as their text); plain, with a leading space, doubled
      std::string out;
      for (size_t k = 0; k < tk.n_vocab(); k++) {
        std::string_view p = tk.piece(static_cast<Id>(k));
        if (p.empty()) continue;
        out.append(p);
        out += '\n';
        out += ' ';
        out.append(p);
        out += '\n';
        out.append(p);
        out.append(p);
        out += '\n';
        if (out.size() > (1 << 20)) { std::fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
      }
      std::fwrite(out.data(), 1, out.size(), stdout);
      return 0;
    }
    if (cmd == "encode") {
      bool special = false, pieces = false;
      std::string text;
      bool have = false;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--special") special = true;
        else if (a == "--pieces") pieces = true;
        else if (a == "--file" && i + 1 < argc) { text = read_file(argv[++i]); have = true; }
        else if (a == "--text" && i + 1 < argc) { text = argv[++i]; have = true; }
        else { if (have) text += ' '; text += a; have = true; }
      }
      if (!have) usage();
      std::vector<Id> ids = tk.encode(text, special);
      std::printf("{\"n_tokens\":%zu,\"ids\":", ids.size());
      print_ids(ids);
      if (pieces) {
        json::Value arr = json::Value::array();
        for (Id id : ids) arr.push_back(json::Value(json::sanitize_utf8(tk.piece(id))));
        std::printf(",\"pieces\":%s", json::dump(arr).c_str());
      }
      std::printf("}\n");
      return 0;
    }
    if (cmd == "decode") {
      bool special = true;
      std::vector<Id> ids;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--no-special") special = false;
        else ids.push_back(static_cast<Id>(std::stol(a)));
      }
      std::string s = tk.decode(ids, special);
      std::fwrite(s.data(), 1, s.size(), stdout);
      return 0;
    }
    if (cmd == "detok") {
      bool special = true;
      std::string file;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--no-special") special = false;
        else file = a;
      }
      if (file.empty()) usage();
      std::string text = read_file(file), out, bytes;
      static const char* hx = "0123456789abcdef";
      size_t pos = 0;
      while (pos < text.size()) {
        size_t e = text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        bytes.clear();
        size_t q = pos;
        while (q < e) {
          size_t c = text.find(',', q);
          if (c == std::string::npos || c > e) c = e;
          if (c > q) tk.decode_to(bytes, static_cast<Id>(std::stol(text.substr(q, c - q))), special);
          q = c + 1;
        }
        for (unsigned char ch : bytes) {
          out += hx[ch >> 4];
          out += hx[ch & 15];
        }
        out += '\n';
        pos = e + 1;
      }
      std::fwrite(out.data(), 1, out.size(), stdout);
      return 0;
    }
    if (cmd == "lines") {
      bool special = false, add_special = false, whole = false;
      std::string file;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--special") special = true;
        else if (a == "--add-special") add_special = true;
        else if (a == "--whole") whole = true;
        else file = a;
      }
      if (file.empty()) usage();
      std::string text = read_file(file);
      size_t pos = 0;
      std::vector<Id> ids;
      std::string line;
      while (pos < text.size()) {
        size_t e = whole ? std::string::npos : text.find('\n', pos);
        if (e == std::string::npos) e = text.size();
        ids.clear();
        tk.encode(std::string_view(text).substr(pos, e - pos), special, ids, add_special);
        line.clear();
        for (size_t k = 0; k < ids.size(); k++) {
          if (k) line += ',';
          line += std::to_string(ids[k]);
        }
        line += '\n';
        std::fwrite(line.data(), 1, line.size(), stdout);
        pos = e + 1;
      }
      return 0;
    }
    if (cmd == "bench") {
      bool special = false;
      int repeat = 5;
      std::string file;
      for (; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--special") special = true;
        else if (a == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
        else file = a;
      }
      if (file.empty()) usage();
      std::string text = read_file(file);
      std::vector<Id> ids;
      double best = 1e30;
      for (int r = 0; r < repeat; r++) {
        ids.clear();
        double t0 = now_s();
        tk.encode(text, special, ids);
        best = std::min(best, now_s() - t0);
      }
      double t0 = now_s();
      std::string back = tk.decode(ids);
      double dt = now_s() - t0;
      std::printf("{\"bytes\":%zu,\"tokens\":%zu,\"encode_ms\":%.3f,\"MB_per_s\":%.2f,\"tokens_per_s\":%.0f,\"decode_ms\":%.3f,\"roundtrip\":%s}\n",
                  text.size(), ids.size(), best * 1e3, text.size() / best / 1e6, ids.size() / best, dt * 1e3,
                  back == text ? "true" : "false");
      return 0;
    }
    usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-tok: %s\n", e.what());
    return 1;
  }
}
