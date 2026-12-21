// rue generate: one prompt through an engine, the text printed as it is produced, one statistics line at the end.
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "cli/cli_common.hpp"
#include "engine/chat_backend.hpp"
#include "gguf/gguf.hpp"
#include "json/json.hpp"
#include "ref/ref.hpp"
#include "tok/chat_json.hpp"
#include "tok/tokenizer.hpp"

namespace rue::cli {
namespace {

volatile std::sig_atomic_t g_interrupted = 0;
void on_sigint(int) { g_interrupted = 1; }

void usage() {
  std::fputs(
      "usage: rue generate --backend ref|gpu (--prompt TEXT | --prompt-file F | --tokens-file F | --chat-json F) [options]\n"
      "  --prompt TEXT / --prompt-file F   one user message, put through the chat template (--system S adds a system message,\n"
      "                         --effort off|low|medium|high|xhigh sets the thinking effort, default high)\n"
      "  --raw                  with --prompt / --prompt-file: no chat template, the text is tokenised as is (control token\n"
      "                         spellings such as <|im_start|> are recognised) and continued\n"
      "  --tokens-file F        prompt token ids (whitespace/comma separated, a JSON array, or {\"ids\":[...]}), used as they are\n"
      "  --chat-json F          an OpenAI chat-completions request body (messages, tools, reasoning_effort, max_tokens, stop,\n"
      "                         temperature, ...); the options below override its fields\n"
      "  -n N                   tokens to generate at most, reasoning included (default 256; -1 = until the model stops)\n"
      "  --temp T               temperature; 0 = greedy. Chat modes: default per effort (see src/cli/README.md); raw and\n"
      "                         --tokens-file modes: default 0 (greedy)\n"
      "  --top-p P --top-k K --presence-penalty X --frequency-penalty X --repeat-penalty X --seed N\n"
      "  --stop S               stop string (chat modes; repeatable by comma: 'a,b')\n"
      "  --hide-reasoning       do not print the reasoning block (chat modes; otherwise it is printed between <think> and </think>)\n"
      "  --no-cache             do not reuse a cached prompt prefix (no effect on a single request)\n"
      "  --progress             prompt reading progress on stderr\n"
      "  --stats-json FILE      statistics as JSON\n"
      "  --ids-out FILE         JSON with the prompt ids and the generated ids\n"
      "Statistics go to stderr as one line. SIGINT stops cleanly (statistics are printed, exit code 130).\n",
      stdout);
  std::fputs(kEngineHelp, stdout);
}

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw UsageError(strf("cannot read '%s'", path.c_str()));
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string ids_json(const std::vector<int32_t>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
  return s + "]";
}

struct Result {
  std::string engine, finish;
  int prompt_tokens = 0, cached_tokens = 0, generated = 0, reasoning = 0;
  double prompt_ms = 0, generation_ms = 0;
  int draft_tokens = 0, draft_accepted = 0;
};

// Prints events to stdout as they come.
class PrintSink final : public server::EventSink {
 public:
  explicit PrintSink(bool hide_reasoning, bool progress) : hide_(hide_reasoning) { (void)progress; }
  bool prompt_done(int, int) override { return !g_interrupted; }
  bool reasoning(std::string_view t) override {
    if (!hide_) {
      if (kind_ != 1) std::fputs("<think>\n", stdout);
      kind_ = 1;
      std::fwrite(t.data(), 1, t.size(), stdout);
      std::fflush(stdout);
    }
    return !g_interrupted;
  }
  bool content(std::string_view t) override {
    if (kind_ == 1) std::fputs("\n</think>\n\n", stdout);
    kind_ = 2;
    std::fwrite(t.data(), 1, t.size(), stdout);
    std::fflush(stdout);
    return !g_interrupted;
  }
  bool tool_call(server::ToolCall c) override {
    if (kind_ == 1) std::fputs("\n</think>\n\n", stdout);
    kind_ = 3;
    std::printf("\n[tool call] %s %s\n", c.name.c_str(), json::dump(c.arguments).c_str());
    std::fflush(stdout);
    return !g_interrupted;
  }
  bool cancelled() override { return g_interrupted != 0; }
  void finish(const server::Finish& f) override {
    if (kind_ == 1 && !hide_) std::fputs("\n</think>\n", stdout);
    std::fputs("\n", stdout);
    std::fflush(stdout);
    fin = f;
  }
  server::Finish fin;

 private:
  bool hide_;
  int kind_ = 0;
};

}  // namespace

int cmd_generate(int argc, char** argv, int from) {
  Args a(argc, argv, from,
         {"backend", "model", "ngram", "ctx", "threads", "ref-mode", "draft", "drafter", "window-rows", "kv", "offload", "prompt", "prompt-file", "tokens-file", "chat-json", "system", "effort",
          "n", "temp", "top-p", "top-k", "presence-penalty", "frequency-penalty", "repeat-penalty", "seed", "stop", "stats-json", "ids-out"},
         {"raw", "hide-reasoning", "no-cache", "progress", "help", "h", "no-infinity-cache", "infinity-cache"});
  if (a.flag("help") || a.flag("h")) {
    usage();
    return 0;
  }
  if (!a.positional().empty()) throw UsageError("rue generate takes no positional arguments");
  const int n_sources = a.has("prompt") + a.has("prompt-file") + a.has("tokens-file") + a.has("chat-json");
  if (n_sources != 1) throw UsageError("give exactly one of --prompt, --prompt-file, --tokens-file, --chat-json");
  if (a.flag("raw") && !(a.has("prompt") || a.has("prompt-file"))) throw UsageError("--raw goes with --prompt or --prompt-file");
  EngineSetup es = engine_setup(a);
  const long n_max = a.integer("n", 256);
  if (n_max == 0 || n_max < -1) throw UsageError("-n must be positive or -1");

  // read the inputs before the slow load, so that a bad file fails at once
  std::string text;
  std::vector<int32_t> ids;
  json::Value body;
  const bool raw = a.flag("raw") || a.has("tokens-file");
  if (a.has("prompt")) text = a.str("prompt");
  if (a.has("prompt-file")) text = read_file(a.str("prompt-file"));
  if (a.has("tokens-file")) {
    try {
      ids = ref::read_token_file(a.str("tokens-file"));
    } catch (const Error& e) {
      throw UsageError(e.what());
    }
    if (ids.empty()) throw UsageError("the token file holds no ids");
  }
  if (a.has("chat-json")) {
    try {
      body = json::parse(read_file(a.str("chat-json")));
    } catch (const json::ParseError& e) {
      throw UsageError(strf("%s: %s", a.str("chat-json").c_str(), e.what()));
    }
    if (!body.is_object()) throw UsageError("--chat-json: the body must be a JSON object");
  }
  std::optional<server::Effort> effort;
  if (a.has("effort")) {
    effort = server::parse_effort(a.str("effort"));
    if (!effort) throw UsageError("--effort: off|low|medium|high|xhigh");
  }

  struct sigaction sa {};
  sa.sa_handler = on_sigint;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);

  const double t_load = now_s();
  std::unique_ptr<engine::Engine> eng = make_engine(es);
  gguf::File gf = gguf::File::open(es.options.model);
  tok::Tokenizer tk = tok::Tokenizer::load(gf);
  std::fprintf(stderr, "rue: engine %s loaded in %.1f s\n", eng->name().c_str(), now_s() - t_load);

  Result res;
  res.engine = eng->name();
  const bool progress = a.flag("progress");
  std::vector<int32_t> gen_ids, prompt_ids;
  const int max_tokens = n_max < 0 ? 0 : static_cast<int>(n_max);

  if (raw) {
    // ---- token level: the engine directly -----------------------------------------------------------------------------
    if (a.has("prompt") || a.has("prompt-file")) ids = tk.encode(text, /*parse_special=*/true);
    if (ids.empty()) throw UsageError("the prompt has no tokens");
    prompt_ids = ids;
    engine::SamplingParams sp;   // greedy unless asked
    sp.temperature = static_cast<float>(a.real("temp", 0.0));
    sp.top_p = static_cast<float>(a.real("top-p", 1.0));
    sp.top_k = static_cast<int>(a.integer("top-k", 0));
    sp.presence_penalty = static_cast<float>(a.real("presence-penalty", 0.0));
    sp.frequency_penalty = static_cast<float>(a.real("frequency-penalty", 0.0));
    sp.repetition_penalty = static_cast<float>(a.real("repeat-penalty", 1.0));
    sp.seed = static_cast<uint64_t>(a.integer("seed", 0));
    auto session = eng->new_session();
    double last = now_s();
    bool read = session->set_prompt(ids, !a.flag("no-cache"), [&](int done, int total) {
      if (progress && now_s() - last > 5.0) {
        last = now_s();
        std::fprintf(stderr, "rue: prompt %d / %d\n", done, total);
      }
      return !g_interrupted;
    });
    tok::Detokenizer detok(tk, /*special=*/true);
    engine::GenerateResult gr;
    if (read) {
      gr = session->generate(sp, n_max < 0 ? 1 << 30 : max_tokens, [&](std::span<const int32_t> toks) {
        for (int32_t t : toks) {
          gen_ids.push_back(t);
          std::string s = detok.push(t);
          std::fwrite(s.data(), 1, s.size(), stdout);
        }
        std::fflush(stdout);
        return !g_interrupted;
      });
      std::string rest = detok.finish();
      std::fwrite(rest.data(), 1, rest.size(), stdout);
    }
    std::fputs("\n", stdout);
    engine::RunStats st = session->stats();
    res.prompt_tokens = st.prompt_tokens;
    res.cached_tokens = st.cached_tokens;
    res.generated = st.generated_tokens;
    res.prompt_ms = st.prompt_ms;
    res.generation_ms = st.generation_ms;
    res.draft_tokens = st.draft_tokens;
    res.draft_accepted = st.draft_accepted;
    if (g_interrupted) res.finish = "interrupted";
    else if (!read) res.finish = "interrupted";
    else res.finish = gr.reason == engine::StopReason::StopToken ? "stop" : gr.reason == engine::StopReason::ContextFull ? "context_full" : "length";
  } else {
    // ---- chat level: ChatBackend with the model's chat template, parser, defaults ---------------------------------------
    server::ChatRequest req;
    if (a.has("chat-json")) {
      try {
        req = tok::chat_request_from_json(body);
        if (body.contains("max_tokens") && !a.has("n")) req.max_tokens = static_cast<int>(body.get_int("max_tokens", -1));
        if (body.contains("max_completion_tokens") && !a.has("n")) req.max_tokens = static_cast<int>(body.get_int("max_completion_tokens", -1));
        if (body.contains("temperature")) req.sampling.temperature = body.get_double("temperature");
        if (body.contains("top_p")) req.sampling.top_p = body.get_double("top_p");
        if (body.contains("top_k")) req.sampling.top_k = static_cast<int>(body.get_int("top_k"));
        if (body.contains("presence_penalty")) req.sampling.presence_penalty = body.get_double("presence_penalty");
        if (body.contains("frequency_penalty")) req.sampling.frequency_penalty = body.get_double("frequency_penalty");
        if (body.contains("seed")) req.sampling.seed = body.get_int("seed");
        if (const json::Value* st = body.find("stop")) {
          if (st->is_string()) req.stop.push_back(st->as_string());
          else if (st->is_array())
            for (const auto& v : st->as_array()) req.stop.push_back(v.as_string());
        }
      } catch (const Error& e) {
        throw UsageError(strf("--chat-json: %s", e.what()));
      }
    } else {
      if (a.has("system")) {
        server::ChatMessage m;
        m.role = server::Role::System;
        m.content = a.str("system");
        req.messages.push_back(m);
      }
      server::ChatMessage m;
      m.role = server::Role::User;
      m.content = text;
      req.messages.push_back(m);
      req.effort = server::Effort::High;
    }
    if (effort) req.effort = *effort;
    if (a.has("temp")) req.sampling.temperature = a.real("temp", 0);
    if (a.has("top-p")) req.sampling.top_p = a.real("top-p", 1);
    if (a.has("top-k")) req.sampling.top_k = static_cast<int>(a.integer("top-k", 0));
    if (a.has("presence-penalty")) req.sampling.presence_penalty = a.real("presence-penalty", 0);
    if (a.has("frequency-penalty")) req.sampling.frequency_penalty = a.real("frequency-penalty", 0);
    if (a.has("seed")) req.sampling.seed = a.integer("seed", 0);
    if (a.has("stop")) {
      std::stringstream ss(a.str("stop"));
      std::string s;
      while (std::getline(ss, s, ',')) req.stop.push_back(s);
    }
    if (a.has("n")) req.max_tokens = n_max < 0 ? -1 : static_cast<int>(n_max);
    else if (!a.has("chat-json")) req.max_tokens = static_cast<int>(n_max);
    req.cache_prompt = !a.flag("no-cache");

    engine::ChatBackendOptions bo;
    bo.model_name = "rue";
    bo.architecture = std::string(gf.get_string("general.architecture"));   // picks the chat format
    engine::ChatBackend backend(*eng, tk, bo);
    PrintSink sink(a.flag("hide-reasoning"), progress);
    engine::ChatTrace trace;
    backend.generate_traced(0, req, sink, &trace);
    const server::Finish& f = sink.fin;
    if (f.reason == server::FinishReason::Error) throw Error(f.error_message);
    prompt_ids = trace.prompt_ids;
    gen_ids = trace.generated_ids;
    res.prompt_tokens = f.stats.prompt_tokens;
    res.cached_tokens = f.stats.cached_tokens;
    res.generated = f.stats.completion_tokens;
    res.reasoning = f.stats.reasoning_tokens;
    res.prompt_ms = f.stats.prompt_ms;
    res.generation_ms = f.stats.generation_ms;
    res.draft_tokens = f.stats.draft_tokens;
    res.draft_accepted = f.stats.draft_accepted;
    res.finish = f.reason == server::FinishReason::Cancelled ? "interrupted" : server::finish_reason_name(f.reason);
  }

  const int fresh = res.prompt_tokens - res.cached_tokens;
  const double p_tps = res.prompt_ms > 0 ? fresh / (res.prompt_ms / 1000.0) : 0.0;
  const double g_tps = res.generation_ms > 0 ? res.generated / (res.generation_ms / 1000.0) : 0.0;
  std::fprintf(stderr,
               "rue: prompt %d tokens (%d cached) in %.2f s = %.2f tok/s | generated %d tokens in %.2f s = %.2f tok/s | finish: %s\n",
               res.prompt_tokens, res.cached_tokens, res.prompt_ms / 1000.0, p_tps, res.generated, res.generation_ms / 1000.0, g_tps, res.finish.c_str());
  if (a.has("stats-json")) {
    json::Value j = json::Value::object(
        {{"engine", res.engine},
         {"prompt_tokens", res.prompt_tokens},
         {"cached_tokens", res.cached_tokens},
         {"prompt_ms", res.prompt_ms},
         {"prompt_tokens_per_second", p_tps},
         {"generated_tokens", res.generated},
         {"reasoning_tokens", res.reasoning},
         {"generation_ms", res.generation_ms},
         {"generated_tokens_per_second", g_tps},
         {"draft_tokens", res.draft_tokens},
         {"draft_accepted", res.draft_accepted},
         {"finish_reason", res.finish}});
    std::ofstream f(a.str("stats-json"));
    if (!f) throw UsageError(strf("cannot write '%s'", a.str("stats-json").c_str()));
    f << json::dump(j, 1) << "\n";
  }
  if (a.has("ids-out")) {
    std::ofstream f(a.str("ids-out"));
    if (!f) throw UsageError(strf("cannot write '%s'", a.str("ids-out").c_str()));
    f << "{\"engine\": \"" << res.engine << "\", \"prompt_ids\": " << ids_json(prompt_ids) << ", \"generated_ids\": " << ids_json(gen_ids) << "}\n";
  }
  return g_interrupted ? 130 : 0;
}

}  // namespace rue::cli
