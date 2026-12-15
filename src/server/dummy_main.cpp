// rue-server-dummy: the HTTP server with a scripted backend (no model, no GPU).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "common/common.hpp"
#include "server/dummy_backend.hpp"
#include "server/server.hpp"

using namespace rue::server;

static void usage() {
  std::puts(
      "usage: rue-server-dummy [options]\n"
      "  --host ADDR            listen address (default 127.0.0.1)\n"
      "  --port N               listen port, 0 = pick a free one (default 8080)\n"
      "  --api-key KEY          require 'Authorization: Bearer KEY' (or x-api-key on /v1/messages)\n"
      "  --api-key-file FILE    the same, key read from a file\n"
      "  --slots N              requests served at once (default 1)\n"
      "  --tps X                scripted decode speed in tokens per second, 0 = unpaced (default 100)\n"
      "  --answer-tokens N      length of the default answer (default 120)\n"
      "  --reasoning-tokens N   reasoning length at effort medium (default 60)\n"
      "  --prefill-tps X        simulated prompt reading speed, 0 = instant (default 50000)\n"
      "  --draft-accept R       share of drafted tokens reported as accepted (default 0.6)\n"
      "  --default-effort E     off|low|medium|high|xhigh when a request does not say (default medium)\n"
      "  --max-body-mb N        request body limit in MiB (default 64)\n"
      "  --max-connections N    open connection limit (default 64)\n"
      "  --request-timeout S    seconds a request may take to arrive completely (default 60)\n"
      "  --idle-timeout S       seconds a keep-alive connection may stay idle (default 120)\n"
      "  --write-timeout S      seconds a client may stall reading a response (default 30)\n"
      "  --cors ORIGIN          send CORS headers for this origin (* for any)\n"
      "  --model NAME           model id reported (default rue-dummy)\n"
      "  --quiet                no per-request log lines\n"
      "prints 'rue-server-dummy listening on http://HOST:PORT' on stdout once it accepts connections.");
}

int main(int argc, char** argv) {
  ServerConfig sc;
  sc.port = 8080;
  DummyConfig dc;
  try {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) rue::fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--help" || a == "-h") {
        usage();
        return 0;
      } else if (a == "--host") sc.host = val();
      else if (a == "--port") sc.port = std::atoi(val().c_str());
      else if (a == "--api-key") sc.api_key = val();
      else if (a == "--api-key-file") {
        std::ifstream f(val());
        if (!f) rue::fail("cannot read the key file");
        std::getline(f, sc.api_key);
      } else if (a == "--slots") sc.slots = std::atoi(val().c_str());
      else if (a == "--tps") dc.tokens_per_second = std::atof(val().c_str());
      else if (a == "--answer-tokens") dc.answer_tokens = std::atoi(val().c_str());
      else if (a == "--reasoning-tokens") dc.reasoning_tokens = std::atoi(val().c_str());
      else if (a == "--prefill-tps") dc.prefill_tokens_per_second = std::atof(val().c_str());
      else if (a == "--draft-accept") dc.draft_accept_rate = std::atof(val().c_str());
      else if (a == "--default-effort") {
        auto e = parse_effort(val());
        if (!e) rue::fail("unknown effort");
        sc.default_effort = *e;
      } else if (a == "--max-body-mb") sc.max_body_bytes = static_cast<size_t>(std::atof(val().c_str()) * 1048576.0);
      else if (a == "--max-connections") sc.max_connections = std::atoi(val().c_str());
      else if (a == "--request-timeout") sc.request_timeout_s = std::atoi(val().c_str());
      else if (a == "--idle-timeout") sc.idle_timeout_s = std::atoi(val().c_str());
      else if (a == "--write-timeout") sc.write_timeout_s = std::atoi(val().c_str());
      else if (a == "--cors") sc.cors_origin = val();
      else if (a == "--model") dc.model = val();
      else if (a == "--quiet") sc.log_requests = false;
      else rue::fail("unknown option '%s' (try --help)", a.c_str());
    }
    dc.slots = sc.slots;
    DummyBackend backend(dc);
    Server server(sc, backend);
    server.start();
    Server::install_signal_handlers(server);
    std::printf("rue-server-dummy listening on http://%s:%d\n", sc.host.c_str(), server.port());
    std::fflush(stdout);
    server.run();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-server-dummy: %s\n", e.what());
    return 1;
  }
  return 0;
}
