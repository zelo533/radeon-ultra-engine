#include "kernels/support/fixtures.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>

#include "common/common.hpp"

namespace rue::kernels {

static bool file_exists(const std::string& p) {
  struct stat st;
  return !p.empty() && ::stat(p.c_str(), &st) == 0;
}

static const gguf::File& open_once(const char* var, std::unique_ptr<gguf::File>& slot, std::once_flag& once) {
  std::call_once(once, [&] {
    const std::string path = env_str(var);
    if (path.empty()) fail("%s is not set (tools/box sets it; see docs/DEV.md)", var);
    slot = std::make_unique<gguf::File>(gguf::File::open(path));
  });
  if (!slot) fail("%s could not be opened", var);
  return *slot;
}

const gguf::File& model_file() {
  static std::unique_ptr<gguf::File> f;
  static std::once_flag once;
  return open_once("RUE_MODEL", f, once);
}

const gguf::File& ngram_file() {
  static std::unique_ptr<gguf::File> f;
  static std::once_flag once;
  return open_once("RUE_NGRAM", f, once);
}

bool have_model() { return file_exists(env_str("RUE_MODEL")); }
std::string oracle_root() { return env_str("RUE_ORACLE"); }

uint64_t OracleNode::n_elements() const {
  uint64_t n = 1;
  for (uint64_t d : shape) n *= d;
  return n;
}

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t a = 0;
  while (true) {
    size_t b = s.find(sep, a);
    if (b == std::string::npos) {
      out.push_back(s.substr(a));
      return out;
    }
    out.push_back(s.substr(a, b - a));
    a = b + 1;
  }
}

OracleSet::OracleSet(const std::string& dir) : dir_(dir) {
  const std::string path = dir + "/index.tsv";
  std::ifstream in(path);
  if (!in) fail("cannot open %s", path.c_str());
  std::string line;
  if (!std::getline(in, line)) fail("%s is empty", path.c_str());
  const std::vector<std::string> head = split(line, '\t');
  auto col = [&](const char* name) -> int {
    for (size_t i = 0; i < head.size(); ++i)
      if (head[i] == name) return static_cast<int>(i);
    fail("%s: no column '%s'", path.c_str(), name);
  };
  const int c_pos = col("pos"), c_name = col("name"), c_op = col("op"), c_shape = col("shape"), c_dtype = col("dtype"),
            c_file = col("file"), c_ord = col("ord"), c_srcs = col("srcs"), c_note = col("note");
  size_t lineno = 1;
  while (std::getline(in, line)) {
    ++lineno;
    if (line.empty()) continue;
    const std::vector<std::string> f = split(line, '\t');
    if (f.size() < head.size()) fail("%s line %zu: %zu fields, expected %zu", path.c_str(), lineno, f.size(), head.size());
    OracleNode n;
    n.pos = std::atoi(f[c_pos].c_str());
    n.ord = std::atoi(f[c_ord].c_str());
    n.name = f[c_name];
    n.op = f[c_op];
    n.dtype = f[c_dtype];
    n.file = f[c_file];
    n.srcs = f[c_srcs];
    n.note = f[c_note];
    for (const std::string& d : split(f[c_shape], 'x')) n.shape.push_back(std::strtoull(d.c_str(), nullptr, 10));
    nodes_.push_back(std::move(n));
  }
}

std::vector<const OracleNode*> OracleSet::find(int pos, std::string_view name) const {
  std::vector<const OracleNode*> out;
  for (const OracleNode& n : nodes_)
    if (n.pos == pos && n.name == name) out.push_back(&n);
  return out;
}

const OracleNode& OracleSet::get(int pos, std::string_view name, size_t nth) const {
  const auto v = find(pos, name);
  if (nth >= v.size())
    fail("oracle %s: position %d has %zu node(s) named '%.*s', asked for number %zu", dir_.c_str(), pos, v.size(),
         static_cast<int>(name.size()), name.data(), nth);
  return *v[nth];
}

template <typename T>
static std::vector<T> load_raw(const std::string& dir, const OracleNode& n, const char* want) {
  if (!n.has_data()) fail("oracle node %s (pos %d, ord %d) was indexed without data: %s", n.name.c_str(), n.pos, n.ord, n.note.c_str());
  if (n.dtype != want) fail("oracle node %s is %s, not %s", n.name.c_str(), n.dtype.c_str(), want);
  const std::string path = dir + "/" + n.file;
  std::FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) fail("cannot open %s", path.c_str());
  std::vector<T> out(n.n_elements());
  const size_t got = std::fread(out.data(), sizeof(T), out.size(), fp);
  std::fclose(fp);
  if (got != out.size()) fail("%s: read %zu of %zu elements", path.c_str(), got, out.size());
  return out;
}

std::vector<float> OracleSet::load_f32(const OracleNode& n) const { return load_raw<float>(dir_, n, "f32"); }
std::vector<int32_t> OracleSet::load_i32(const OracleNode& n) const { return load_raw<int32_t>(dir_, n, "i32"); }

}  // namespace rue::kernels
