// Radeon Ultra Engine: pieces shared by the subcommands `serve` and `generate`: argument parsing with clean errors
// (UsageError = exit code 2), engine construction, SIGINT flag.
#pragma once

#include <csignal>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "common/model_kind.hpp"
#include "engine/api.hpp"

namespace rue::cli {

// A bad flag, a missing or unreadable file: reported as "rue: ..." and exit code 2.
struct UsageError : Error {
  using Error::Error;
};

class Args {
 public:
  // value_opts take one value (`--opt V` or `--opt=V`), flag_opts none. `-n` style short names are listed with their dash-less name.
  Args(int argc, char** argv, int from, const std::set<std::string>& value_opts, const std::set<std::string>& flag_opts);
  bool has(const std::string& k) const { return opt_.count(k) > 0; }
  std::string str(const std::string& k, const std::string& d = "") const;
  long integer(const std::string& k, long d) const;
  double real(const std::string& k, double d) const;
  bool flag(const std::string& k) const { return has(k); }
  const std::vector<std::string>& positional() const { return pos_; }

 private:
  std::map<std::string, std::string> opt_;
  std::vector<std::string> pos_;
};

// Common engine options: --backend ref|gpu (required), --model, --ngram (default RUE_MODEL / RUE_NGRAM), --ctx, --threads,
// --ref-mode ggml|float, --draft MODE. Checks that the files exist and that the model's architecture is one the engine hosts.
struct EngineSetup {
  std::string backend;
  ModelKind kind = ModelKind::Qwen4;   // from the model file's general.architecture; the factories dispatch on it too
  engine::EngineOptions options;
};
EngineSetup engine_setup(const Args& a);
std::unique_ptr<engine::Engine> make_engine(const EngineSetup& s);
extern const char* const kEngineHelp;

int cmd_serve(int argc, char** argv, int from);
int cmd_generate(int argc, char** argv, int from);

}  // namespace rue::cli
