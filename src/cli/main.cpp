// `rue`: the Radeon Ultra Engine program. Subcommands so far:
//   rue info [MODEL] [NGRAM] [--mtp] [--no-codecs]      tensors by role, bytes, the planned arenas (no GPU needed)
//   rue load [MODEL] [NGRAM] [--threads N] [--verify none|sample|all] [--cold] [--mtp] [--no-codecs] [--prefault] [--no-populate] [--state N]
//                                                       load the model onto the card and report time, rate, memory, checks
//   rue serve --backend ref|gpu [...]                   HTTP server (OpenAI + Anthropic APIs) in front of an engine   (serve_cmd.cpp)
//   rue generate --backend ref|gpu (--prompt T|...) [...]   one prompt, text as it is produced, statistics at the end    (generate_cmd.cpp)
//   rue version | --version                             the version and the non-affiliation notice
// MODEL and NGRAM default to $RUE_MODEL and $RUE_NGRAM. A new subcommand is registered in the table in main(); keep the argument style
// (--long-options, defaults from RUE_* variables).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cli/cli_common.hpp"
#include "engine/host_step.hpp"
#include "engine/loader.hpp"
#include "engine/manifest.hpp"
#include "engine/state.hpp"
#include "gguf/gguf.hpp"
#include "gguf/model_kind.hpp"
#include "vk/context.hpp"

using namespace rue;
using namespace rue::engine;

#ifndef RUE_VERSION
#define RUE_VERSION "unknown"
#endif

namespace {

// Printed by `rue version`, `rue --version` and at the top of `rue info`.
constexpr const char* kNotice = "Independent project, not affiliated with or endorsed by AMD. Radeon is a trademark of Advanced Micro Devices, Inc.";

struct Args {
  std::vector<std::string> pos;
  bool mtp = false, no_codecs = false, cold = false, prefault = false, no_populate = false;
  unsigned threads = 8;
  std::string verify = "sample";
  long state_cells = 0;
};

Args parse(int argc, char** argv, int from) {
  Args a;
  for (int i = from; i < argc; ++i) {
    std::string s = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) fail("option %s needs a value", s.c_str());
      return argv[++i];
    };
    if (s == "--mtp") a.mtp = true;
    else if (s == "--no-codecs") a.no_codecs = true;
    else if (s == "--cold") a.cold = true;
    else if (s == "--prefault") a.prefault = true;
    else if (s == "--no-populate") a.no_populate = true;
    else if (s == "--threads") a.threads = static_cast<unsigned>(std::atoi(val().c_str()));
    else if (s == "--verify") a.verify = val();
    else if (s == "--state") a.state_cells = std::atol(val().c_str());
    else if (s.rfind("--", 0) == 0) fail("unknown option %s", s.c_str());
    else a.pos.push_back(s);
  }
  return a;
}

std::string model_path(const Args& a) {
  std::string p = a.pos.size() > 0 ? a.pos[0] : env_str("RUE_MODEL");
  if (p.empty()) fail("no model file: give MODEL or set RUE_MODEL");
  return p;
}
std::string ngram_path(const Args& a) { return a.pos.size() > 1 ? a.pos[1] : env_str("RUE_NGRAM"); }

// `info` and `load` describe the qwen4 plan. A nemochonk file is recognised but has no plan of its own yet: say so instead of failing on a missing qwen4 key.
void require_qwen4(const gguf::File& m, const char* cmd) {
  const ModelKind k = gguf::detect_model_kind(m);
  if (k != ModelKind::Qwen4) fail("%s holds a %s model: `rue %s` is not implemented for it yet", m.path().c_str(), model_kind_name(k), cmd);
}

int cmd_info(const Args& a) {
  std::printf("rue %s (Radeon Ultra Engine)\n%s\n\n", RUE_VERSION, kNotice);
  gguf::File m = gguf::File::open(model_path(a));
  require_qwen4(m, "info");
  ManifestOptions mo;
  mo.include_mtp = a.mtp;
  PlanOptions po;
  po.use_codecs = !a.no_codecs;
  ModelPlan plan = plan_model(m, mo, po);
  std::fputs(describe_plan(plan).c_str(), stdout);
  size_t unconv = 0;
  for (auto& ap : plan.arenas)
    for (auto& pt : ap.tensors) unconv += pt.codec == nullptr;
  std::printf("layout codecs: %zu of %d device tensors would be converted (types without a codec keep the GGUF layout)\n", plan.manifest.device_tensors - unconv,
              plan.manifest.device_tensors);
  return 0;
}

int cmd_load(const Args& a) {
  gguf::File m = gguf::File::open(model_path(a));
  require_qwen4(m, "load");
  verify_dims(m);
  vk::Context ctx;
  LoadOptions lo;
  lo.include_mtp = a.mtp;
  lo.use_codecs = !a.no_codecs;
  lo.threads = a.threads;
  lo.drop_cache = a.cold;
  lo.populate_source = !a.no_populate;
  lo.verify = a.verify == "none" ? Verify::None : a.verify == "all" ? Verify::All : Verify::Sample;
  LoadReport r;
  auto dm = DeviceModel::load(ctx, m, lo, &r);
  std::printf("loaded %zu tensors (%.3f GiB) into %zu arenas on %s (%s)\n", r.tensors, r.arena_bytes / 1073741824.0, r.arenas, ctx.info().name.c_str(),
              r.direct_mapped ? "written straight into VRAM through the BAR" : "through a staging buffer");
  std::printf("  time: total %.2f s = plan %.3f + alloc %.3f + upload %.2f + verify %.2f\n", r.total_s, r.plan_s, r.alloc_s, r.upload_s, r.verify_s);
  std::printf("  upload: %.2f GB in %.2f s = %.2f GB/s with %u threads; layout conversion %.3f CPU s (%.2f GB converted)\n", r.uploaded_bytes / 1e9, r.upload_s,
              r.upload_gbps, r.threads, r.convert_cpu_s, r.converted_bytes / 1e9);
  std::printf("  page cache before / after: %.1f%% / %.1f%% of the weights file%s\n", 100 * r.cache_before, 100 * r.cache_after, a.cold ? " (cache drop requested)" : "");
  std::printf("  host memory peaks: RSS %.2f GiB (anonymous %.3f GiB, file pages %.2f GiB), VmHWM %.2f GiB\n", r.peak.rss_kb / 1048576.0, r.peak.anon_kb / 1048576.0,
              r.peak.file_kb / 1048576.0, r.peak.hwm_kb / 1048576.0);
  std::printf("  host RSS when the load returned: %.3f GiB (weights mappings released)\n", r.rss_after_release_kb / 1048576.0);
  std::printf("  device memory: %.3f GiB allocated by the engine, driver reports %.3f GiB in use of a %.2f GiB budget\n", r.device_allocated / 1073741824.0,
              r.device_driver_usage / 1073741824.0, r.device_budget / 1073741824.0);
  if (lo.verify != Verify::None)
    std::printf("  verify: %zu tensors (%.2f GB) read back through a staging copy, %zu mismatches, %.2f s\n", r.verify.tensors, r.verify.bytes / 1e9, r.verify.mismatches,
                r.verify.seconds);
  for (auto& n : r.verify.failed) std::printf("    MISMATCH %s\n", n.c_str());
  if (a.state_cells > 0) {
    SeqConfig sc;
    sc.kv_cells = static_cast<uint32_t>(a.state_cells);
    SeqState st(ctx, sc);
    std::printf("  sequence state (KV %u cells): %.1f MiB on the device\n", sc.kv_cells, st.device_bytes() / 1048576.0);
  }
  std::string np = ngram_path(a);
  if (!np.empty()) {
    gguf::File ng = gguf::File::open(np);
    HostStep hs(m, ng);
    ResidencyReport rr = hs.prefault_ngram(a.prefault);
    std::printf("  n-gram table: %.1f GiB, %.1f%% resident before%s%s\n", rr.bytes / 1073741824.0, 100 * rr.fraction_before,
                a.prefault ? strf(", pre-fault %.2f s, %.1f%% after", rr.populate_s, 100 * rr.fraction_after).c_str() : "", "");
  }
  return r.verify.mismatches ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || !std::strcmp(argv[1], "help") || !std::strcmp(argv[1], "--help")) {
      std::puts("usage: rue info [MODEL] [NGRAM] [--mtp] [--no-codecs]\n"
                "       rue load [MODEL] [NGRAM] [--threads N] [--verify none|sample|all] [--cold] [--mtp] [--no-codecs] [--prefault] [--no-populate] [--state KV_CELLS]\n"
                "       rue serve --backend ref|gpu [--model M --ngram N] [--host H] [--port P] [--ctx N] [--slots N] [--key-file F] ...   (rue serve --help)\n"
                "       rue generate --backend ref|gpu (--prompt T | --prompt-file F | --tokens-file F | --chat-json F) [-n N] ...        (rue generate --help)\n"
                "       rue version\n"
                "MODEL, NGRAM default to $RUE_MODEL, $RUE_NGRAM\n"
                "Independent project, not affiliated with or endorsed by AMD. Radeon is a trademark of Advanced Micro Devices, Inc.");
      return argc < 2 ? 2 : 0;
    }
    std::string cmd = argv[1];
    if (cmd == "version" || cmd == "--version" || cmd == "-V") {
      std::printf("rue %s (Radeon Ultra Engine)\n%s\n", RUE_VERSION, kNotice);
      return 0;
    }
    if (cmd == "serve") return cli::cmd_serve(argc, argv, 2);
    if (cmd == "generate") return cli::cmd_generate(argc, argv, 2);
    Args a = parse(argc, argv, 2);
    if (cmd == "info") return cmd_info(a);
    if (cmd == "load") return cmd_load(a);
    std::fprintf(stderr, "rue: unknown subcommand '%s' (try: rue help)\n", cmd.c_str());
    return 2;
  } catch (const cli::UsageError& e) {
    std::fprintf(stderr, "rue: %s\n", e.what());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue: %s\n", e.what());
    return 1;
  }
}
