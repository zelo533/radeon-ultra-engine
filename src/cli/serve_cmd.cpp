// rue serve: the HTTP server (OpenAI /v1/chat/completions, Anthropic /v1/messages) in front of an Engine.
#include <cstdio>
#include <fstream>

#include "cli/cli_common.hpp"
#include "engine/chat_backend.hpp"
#include "gguf/gguf.hpp"
#include "server/server.hpp"
#include "tok/tokenizer.hpp"

namespace rue::cli {

static void serve_usage() {
  std::fputs(
      "usage: rue serve --backend ref|gpu [options]\n"
      "  --host ADDR            listen address (default 127.0.0.1)\n"
      "  --port N               listen port, 0 = a free one (default 8080)\n"
      "  --slots N              requests served at once, one session each (default 1)\n"
      "  --key-file FILE        require 'Authorization: Bearer KEY' (or x-api-key on /v1/messages); KEY = first line of FILE\n"
      "  --default-effort E     off|low|medium|high|xhigh when a request does not say (default high)\n"
      "  --served-model-name S  model id shown to clients (default: the model file name)\n"
      "  --allow-special-in-messages   tokenise control-token spellings in message text as the real tokens (llama-server's\n"
      "                         default; off here: a client cannot inject <|im_start|> and friends)\n"
      "  --quiet                no per-request log lines\n",
      stdout);
  std::fputs(kEngineHelp, stdout);
  std::puts("prints 'rue serve listening on http://HOST:PORT' on stdout once it accepts connections. SIGINT/SIGTERM stop it.");
}

int cmd_serve(int argc, char** argv, int from) {
  Args a(argc, argv, from,
         {"backend", "model", "ngram", "ctx", "threads", "ref-mode", "draft", "drafter", "window-rows", "kv", "offload", "host", "port", "slots", "key-file", "default-effort", "served-model-name"},
         {"quiet", "help", "h", "allow-special-in-messages", "no-infinity-cache", "infinity-cache"});
  if (a.flag("help") || a.flag("h")) {
    serve_usage();
    return 0;
  }
  if (!a.positional().empty()) throw UsageError("rue serve takes no positional arguments");
  EngineSetup es = engine_setup(a);

  server::ServerConfig sc;
  sc.host = a.str("host", sc.host);
  long port = a.integer("port", sc.port);
  if (port < 0 || port > 65535) throw UsageError("--port out of range");
  sc.port = static_cast<int>(port);
  long slots = a.integer("slots", 1);
  if (slots < 1 || slots > 64) throw UsageError("--slots must be 1..64");
  sc.slots = static_cast<int>(slots);
  sc.default_effort = server::Effort::High;
  if (a.has("default-effort")) {
    auto e = server::parse_effort(a.str("default-effort"));
    if (!e) throw UsageError("--default-effort: unknown effort (off|low|medium|high|xhigh)");
    sc.default_effort = *e;
  }
  if (a.has("key-file")) {
    std::ifstream f(a.str("key-file"));
    if (!f) throw UsageError(strf("cannot read the key file '%s'", a.str("key-file").c_str()));
    std::getline(f, sc.api_key);
    if (sc.api_key.empty()) throw UsageError("the key file is empty");
  }
  sc.log_requests = !a.flag("quiet");

  engine::ChatBackendOptions bo;
  bo.slots = sc.slots;
  bo.special_in_messages = a.flag("allow-special-in-messages");
  std::string name = es.options.model;
  name = name.substr(name.find_last_of('/') + 1);
  bo.model_name = a.str("served-model-name", name);

  double t0 = now_s();
  RUE_INFO("rue serve: loading the %s engine ...", es.backend.c_str());
  std::unique_ptr<engine::Engine> eng = make_engine(es);
  std::unique_ptr<tok::Tokenizer> tk;
  {
    gguf::File f = gguf::File::open(es.options.model);
    tk = std::make_unique<tok::Tokenizer>(tok::Tokenizer::load(f));
    bo.architecture = std::string(f.get_string("general.architecture"));   // picks the chat format
  }
  RUE_INFO("rue serve: engine %s ready in %.1f s, context %d tokens, %d slot(s), effort default %s", eng->name().c_str(), now_s() - t0,
           eng->context_length(), sc.slots, server::effort_name(sc.default_effort));
  engine::ChatBackend backend(*eng, *tk, bo);
  server::Server server(sc, backend);
  server.start();
  server::Server::install_signal_handlers(server);
  std::printf("rue serve listening on http://%s:%d\n", sc.host.c_str(), server.port());
  std::fflush(stdout);
  server.run();
  return 0;
}

}  // namespace rue::cli
