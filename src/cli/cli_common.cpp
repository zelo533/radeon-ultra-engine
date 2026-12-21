#include "cli/cli_common.hpp"

#include "engine/kv_cache.hpp"
#include "gguf/gguf.hpp"
#include "gguf/model_kind.hpp"
#include "vk/cache_policy.hpp"

#include <sys/stat.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>

namespace rue::cli {

const char* const kEngineHelp =
    "  --backend ref|gpu      the engine (required); ref = CPU reference, 5-11 tokens/s\n"
    "  --model FILE           weights GGUF (default $RUE_MODEL)\n"
    "  --ngram FILE           n-gram table GGUF (default $RUE_NGRAM)\n"
    "  --ctx N                context window in tokens (default 65536, at most 131072; Mistral 5 Nano: default 131072, at most 131072, RUE_M5N_CTX raises the cap)\n"
    "  --kv FORMAT            attention cache of the GPU engine: f16 (lossless, the default), or the lossy q8 (int8, 53 % of the f16 cache), q8q4 (int8 K, 4-bit V, 41 %), nvfp4 (emulated NVFP4, 28 %),\n"
    "                         rotated by the Walsh-Hadamard transform; a -norot / -rot suffix leaves the rotation out / adds it (e.g. q8-norot, f16-rot)\n"
    "                         (default $RUE_KV, else auto = f16)\n"
    "  --offload MODE         qwen4 weights that do not fit the card: auto (default: the routed experts of the last layers stay in system memory and the card reads them over PCIe, as many as are\n"
    "                         missing; slower, same output), off (refuse with the memory numbers) or N = MiB of experts to put there ($RUE_OFFLOAD)\n"
    "  --threads N            host threads (ref: default $RUE_REF_THREADS or 16)\n"
    "  --ref-mode ggml|float  arithmetic of the CPU reference (default ggml)\n"
    "  --draft MODE           drafting of the GPU engine: none (default), mtp, dflash2, copy, auto (auto = MTP in thinking text, DFlash2 in the answer, copy on long\n"
    "                         matches; it drafts only with a verification window); Mistral 5 Nano: auto (default, = copy: prompt-lookup drafts of up to 7\n"
    "                         tokens on suffix matches of 16+ tokens) or none\n"
    "  --infinity-cache       map the weights, head, attention cache and recurrent state as streaming memory (no-allocate in the card's Infinity Cache); the same as RUE_INFINITY_CACHE=1\n"
    "  --no-infinity-cache    the opposite (RUE_INFINITY_CACHE=0)\n"
    "  --window-rows N        widest verification window in rows, 1..16 (default $RUE_WINDOW_ROWS, else 8); above 8 the wide plans are built at start-up\n"
    "  --drafter FILE         the DFlash2 drafter GGUF (default $RUE_DRAFTER, else $RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf; auto works without it, with MTP only)\n";

Args::Args(int argc, char** argv, int from, const std::set<std::string>& value_opts, const std::set<std::string>& flag_opts) {
  for (int i = from; i < argc; ++i) {
    std::string s = argv[i];
    if (s.size() > 1 && s[0] == '-' && !(s.size() > 1 && (std::isdigit(static_cast<unsigned char>(s[1])) || s[1] == '.'))) {
      std::string key = s.size() > 2 && s[1] == '-' ? s.substr(2) : s.substr(1);
      std::string val;
      bool inline_val = false;
      size_t eq = key.find('=');
      if (eq != std::string::npos && s[1] == '-') {
        val = key.substr(eq + 1);
        key = key.substr(0, eq);
        inline_val = true;
      }
      if (flag_opts.count(key)) {
        if (inline_val) throw UsageError(strf("option --%s takes no value", key.c_str()));
        opt_[key] = "1";
      } else if (value_opts.count(key)) {
        if (!inline_val) {
          if (i + 1 >= argc) throw UsageError(strf("option %s needs a value", s.c_str()));
          val = argv[++i];
        }
        opt_[key] = val;
      } else {
        throw UsageError(strf("unknown option %s (try: rue help)", s.c_str()));
      }
    } else {
      pos_.push_back(s);
    }
  }
}

std::string Args::str(const std::string& k, const std::string& d) const {
  auto it = opt_.find(k);
  return it == opt_.end() ? d : it->second;
}
long Args::integer(const std::string& k, long d) const {
  auto it = opt_.find(k);
  if (it == opt_.end()) return d;
  char* end = nullptr;
  errno = 0;
  long v = std::strtol(it->second.c_str(), &end, 10);
  if (errno || end == it->second.c_str() || *end) throw UsageError(strf("option --%s: '%s' is not an integer", k.c_str(), it->second.c_str()));
  return v;
}
double Args::real(const std::string& k, double d) const {
  auto it = opt_.find(k);
  if (it == opt_.end()) return d;
  char* end = nullptr;
  double v = std::strtod(it->second.c_str(), &end);
  if (end == it->second.c_str() || *end) throw UsageError(strf("option --%s: '%s' is not a number", k.c_str(), it->second.c_str()));
  return v;
}

static void need_file(const std::string& path, const char* what) {
  struct stat st {};
  if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) throw UsageError(strf("%s '%s' does not exist or is not a file", what, path.c_str()));
}

EngineSetup engine_setup(const Args& a) {
  EngineSetup s;
  s.backend = a.str("backend");
  if (s.backend.empty()) throw UsageError("--backend ref|gpu is required");
  if (s.backend != "ref" && s.backend != "gpu") throw UsageError(strf("unknown backend '%s' (ref or gpu)", s.backend.c_str()));
  engine::EngineOptions& o = s.options;
  o.model = a.str("model", env_str("RUE_MODEL"));
  o.ngram = a.str("ngram", env_str("RUE_NGRAM"));
  if (o.model.empty()) throw UsageError("no model file: give --model or set RUE_MODEL");
  need_file(o.model, "model file");
  try {
    s.kind = gguf::detect_model_kind(gguf::File::open(o.model));
  } catch (const Error& e) {
    throw UsageError(e.what());
  }
  if (s.kind != ModelKind::NemoChonk) {   // the n-gram table belongs to qwen4; Mistral 5 Nano has none
    if (o.ngram.empty()) throw UsageError("no n-gram file: give --ngram or set RUE_NGRAM");
    need_file(o.ngram, "n-gram file");
  }
  // Mistral 5 Nano: 131072 by default (its MQA caches come out of the expert cache; research/m5n/CTX.md)
  long ctx = a.integer("ctx", s.kind == ModelKind::NemoChonk ? 131072 : o.context);
  if (ctx < 16 || ctx > (1l << 24)) throw UsageError("--ctx must be between 16 and 16777216");
  o.context = static_cast<int>(ctx);
  long th = a.integer("threads", 0);
  if (th < 0 || th > 1024) throw UsageError("--threads out of range");
  o.threads = static_cast<int>(th);
  o.ref_mode = a.str("ref-mode", "ggml");
  if (o.ref_mode != "ggml" && o.ref_mode != "float") throw UsageError("--ref-mode must be ggml or float");
  // default: none for qwen4; for Mistral 5 Nano empty = its engine's default (RUE_M5N_DRAFT, else auto = copy)
  o.draft = a.str("draft", s.kind == ModelKind::NemoChonk ? "" : "none");
  o.kv = a.str("kv", s.kind == ModelKind::NemoChonk ? "auto" : env_str("RUE_KV", "auto"));   // RUE_KV is for qwen4 (Mistral 5 Nano has one cache format)
  if (o.kv.empty()) o.kv = "auto";
  try {
    (void)rue::engine::parse_kv_format(o.kv);   // a malformed name is a usage error here, not a failure at the load
  } catch (const Error& e) {
    throw UsageError(std::string("--kv: ") + e.what());
  }
  o.offload = a.str("offload", env_str("RUE_OFFLOAD", "auto"));
  if (o.offload.empty()) o.offload = "auto";
  if (o.offload != "auto" && o.offload != "off" && (o.offload.find_first_not_of("0123456789") != std::string::npos || o.offload.size() > 7))
    throw UsageError("--offload must be auto, off or a number of MiB");
  if (s.kind == ModelKind::NemoChonk && o.offload != "auto") throw UsageError("--offload is for qwen4; Mistral 5 Nano keeps its experts in system memory by itself (RUE_M5N_CACHE_MIB, docs/USAGE.md)");
  o.drafter = a.str("drafter", env_str("RUE_DRAFTER"));
  if (a.flag("infinity-cache") && a.flag("no-infinity-cache")) throw UsageError("--infinity-cache and --no-infinity-cache exclude each other");
  if (a.flag("infinity-cache")) vk::icache::set_enabled(true);
  if (a.flag("no-infinity-cache")) vk::icache::set_enabled(false);
  if (a.has("window-rows")) {
    long wr = a.integer("window-rows", 0);
    if (wr < 1 || wr > 16) throw UsageError("--window-rows must be between 1 and 16");
    o.window_rows = static_cast<int>(wr);
  }
  return s;
}

std::unique_ptr<engine::Engine> make_engine(const EngineSetup& s) {
  return s.backend == "ref" ? engine::make_ref_engine(s.options) : engine::make_gpu_engine(s.options);
}

}  // namespace rue::cli
