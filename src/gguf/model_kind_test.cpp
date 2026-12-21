// Unit test of the model-family detection (common/model_kind.hpp, gguf/model_kind.hpp): the architecture names, and tiny
// synthetic GGUF files (metadata only, no tensors) with every kind of general.architecture. No model file needed.
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "common/model_kind.hpp"
#include "gguf/gguf.hpp"
#include "gguf/model_kind.hpp"

using namespace rue;

static int g_bad = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_bad;                                                             \
    }                                                                      \
  } while (0)

// The expression must throw rue::Error whose message contains `needle`.
#define CHECK_THROWS(expr, needle)                                                                              \
  do {                                                                                                          \
    bool threw_ = false;                                                                                        \
    std::string msg_;                                                                                           \
    try {                                                                                                       \
      (void)(expr);                                                                                             \
    } catch (const rue::Error& e_) {                                                                            \
      threw_ = true;                                                                                            \
      msg_ = e_.what();                                                                                         \
    }                                                                                                           \
    if (!threw_ || msg_.find(needle) == std::string::npos) {                                                    \
      std::fprintf(stderr, "FAIL %s:%d: %s: expected Error containing '%s', got '%s'\n", __FILE__, __LINE__, #expr, \
                   needle, threw_ ? msg_.c_str() : "(no exception)");                                           \
      ++g_bad;                                                                                                  \
    }                                                                                                           \
  } while (0)

namespace {

struct Buf {
  std::vector<uint8_t> b;
  template <class T> void put(T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
  }
  void str(const std::string& s) {
    put<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
};

enum class Arch { None, String, U32 };

// A GGUF v3 file with no tensors and, depending on `how`, no architecture key, a string one, or an integer one. Another
// key comes first so that the lookup is not trivially the first entry.
std::string write_gguf(const char* tag, Arch how, const std::string& arch) {
  Buf out;
  out.b.insert(out.b.end(), {'G', 'G', 'U', 'F'});
  out.put<uint32_t>(3);
  out.put<uint64_t>(0);                         // tensors
  out.put<uint64_t>(how == Arch::None ? 1 : 2);   // key-value pairs
  out.str("general.name");
  out.put<uint32_t>(8);
  out.str("synthetic");
  if (how == Arch::String) {
    out.str("general.architecture");
    out.put<uint32_t>(8);
    out.str(arch);
  } else if (how == Arch::U32) {
    out.str("general.architecture");
    out.put<uint32_t>(4);
    out.put<uint32_t>(7);
  }
  while (out.b.size() % 32) out.b.push_back(0);
  std::string path = std::string(::getenv("TMPDIR") ? ::getenv("TMPDIR") : "/tmp") + "/rue_model_kind_test_" + tag + "_" + std::to_string(::getpid()) + ".gguf";
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(out.b.data()), std::streamsize(out.b.size()));
  return path;
}

}  // namespace

int main() {
  // names
  CHECK(model_kind_from_architecture("qwen4exp") == ModelKind::Qwen4);
  CHECK(model_kind_from_architecture("nemochonk") == ModelKind::NemoChonk);
  CHECK_THROWS(model_kind_from_architecture("llama"), "unsupported model architecture 'llama'");
  CHECK_THROWS(model_kind_from_architecture(""), "unsupported model architecture ''");
  CHECK_THROWS(model_kind_from_architecture("Qwen4exp"), "unsupported");   // exact match, no case folding
  CHECK_THROWS(model_kind_from_architecture("nemochonk "), "unsupported");
  CHECK(std::string(model_kind_architecture(ModelKind::Qwen4)) == "qwen4exp");
  CHECK(std::string(model_kind_architecture(ModelKind::NemoChonk)) == "nemochonk");
  CHECK(std::string(model_kind_name(ModelKind::Qwen4)) == "qwen4");
  CHECK(std::string(model_kind_name(ModelKind::NemoChonk)) == "nemochonk");
  for (ModelKind k : {ModelKind::Qwen4, ModelKind::NemoChonk}) CHECK(model_kind_from_architecture(model_kind_architecture(k)) == k);

  // files
  std::vector<std::string> paths;
  auto make = [&](const char* tag, Arch how, const std::string& arch) {
    paths.push_back(write_gguf(tag, how, arch));
    return paths.back();
  };
  {
    gguf::File f = gguf::File::open(make("qwen4", Arch::String, "qwen4exp"));
    CHECK(gguf::detect_model_kind(f) == ModelKind::Qwen4);
  }
  {
    gguf::File f = gguf::File::open(make("nc", Arch::String, "nemochonk"));
    CHECK(gguf::detect_model_kind(f) == ModelKind::NemoChonk);
  }
  {
    gguf::File f = gguf::File::open(make("llama", Arch::String, "llama"));
    CHECK_THROWS(gguf::detect_model_kind(f), "unsupported model architecture 'llama'");
    CHECK_THROWS(gguf::detect_model_kind(f), f.path().c_str());   // the message names the file
  }
  {
    gguf::File f = gguf::File::open(make("none", Arch::None, ""));
    CHECK_THROWS(gguf::detect_model_kind(f), "no general.architecture");
  }
  {
    gguf::File f = gguf::File::open(make("u32", Arch::U32, ""));
    CHECK_THROWS(gguf::detect_model_kind(f), "general.architecture");   // stored with another type: the getter's error
  }

  for (const auto& p : paths) ::unlink(p.c_str());
  if (g_bad) {
    std::fprintf(stderr, "model_kind: %d failure(s)\n", g_bad);
    return 1;
  }
  std::puts("model_kind: all checks passed");
  return 0;
}
