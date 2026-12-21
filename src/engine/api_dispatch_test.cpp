// Unit test of the engine factories' dispatch (api.cpp): a nemochonk file goes to src/nc (card engine and CPU reference both
// read the model's dimensions first, which the stub file does not have),
// an unknown architecture is refused up front, a qwen4 file goes on to the qwen4 engine (here it stops at the missing n-gram
// file; no model, no card). Synthetic GGUF files with metadata only.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/api.hpp"

using namespace rue;

static int g_bad = 0;

namespace {

void write_gguf(const std::string& path, const std::string& arch) {
  std::vector<uint8_t> b = {'G', 'G', 'U', 'F'};
  auto put = [&](const void* p, size_t n) { b.insert(b.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
  auto put32 = [&](uint32_t v) { put(&v, 4); };
  auto put64 = [&](uint64_t v) { put(&v, 8); };
  auto str = [&](const std::string& s) { put64(s.size()); put(s.data(), s.size()); };
  put32(3);
  put64(0);
  put64(1);
  str("general.architecture");
  put32(8);
  str(arch);
  while (b.size() % 32) b.push_back(0);
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
}

// The factory must throw rue::Error with `needle` in the message (and none of the strings in `absent`).
template <class F>
void expect(const char* what, F&& make, const char* needle, const std::vector<std::string>& absent = {}) {
  std::string msg;
  bool threw = false;
  try {
    make();
  } catch (const Error& e) {
    threw = true;
    msg = e.what();
  }
  bool ok = threw && msg.find(needle) != std::string::npos;
  for (const auto& a : absent) ok = ok && msg.find(a) == std::string::npos;
  if (!ok) {
    std::fprintf(stderr, "FAIL %s: expected Error containing '%s', got '%s'\n", what, needle, threw ? msg.c_str() : "(no exception)");
    ++g_bad;
  }
}

}  // namespace

int main() {
  ::unsetenv("RUE_MODEL");
  ::unsetenv("RUE_NGRAM");
  const std::string dir = ::getenv("TMPDIR") ? ::getenv("TMPDIR") : "/tmp";
  const std::string pid = std::to_string(::getpid());
  const std::string nc = dir + "/rue_api_dispatch_nc_" + pid + ".gguf";
  const std::string q4 = dir + "/rue_api_dispatch_q4_" + pid + ".gguf";
  const std::string other = dir + "/rue_api_dispatch_other_" + pid + ".gguf";
  write_gguf(nc, "nemochonk");
  write_gguf(q4, "qwen4exp");
  write_gguf(other, "llama");

  engine::EngineOptions o;
  o.model = nc;
  // the card engine and the CPU reference of nemochonk exist: they read the model's dimensions first, which this stub file does not have
  expect("nemochonk gpu", [&] { engine::make_gpu_engine(o); }, "no metadata key 'nemochonk.block_count'", {"not implemented yet"});
  expect("nemochonk ref", [&] { engine::make_ref_engine(o); }, "no metadata key 'nemochonk.block_count'", {"not implemented yet"});
  ::setenv("RUE_MODEL", nc.c_str(), 1);   // the same through the environment
  o.model.clear();
  expect("nemochonk gpu env", [&] { engine::make_gpu_engine(o); }, "no metadata key 'nemochonk.block_count'", {"not implemented yet"});
  ::unsetenv("RUE_MODEL");

  o.model = other;
  expect("llama gpu", [&] { engine::make_gpu_engine(o); }, "unsupported model architecture 'llama'");
  expect("llama ref", [&] { engine::make_ref_engine(o); }, "unsupported model architecture 'llama'");

  // qwen4: goes on to the qwen4 reference engine, which wants an n-gram file next (nothing of nc is involved)
  o.model = q4;
  expect("qwen4 ref", [&] { engine::make_ref_engine(o); }, "no n-gram file", {"not implemented yet", "unsupported"});
  // no model at all: the qwen4 path reports it as before
  o.model.clear();
  expect("no model ref", [&] { engine::make_ref_engine(o); }, "no model file: give --model or set RUE_MODEL");

  for (const auto& p : {nc, q4, other}) ::unlink(p.c_str());
  if (g_bad) {
    std::fprintf(stderr, "api_dispatch: %d failure(s)\n", g_bad);
    return 1;
  }
  std::puts("api_dispatch: all checks passed");
  return 0;
}
