#include "ref/state_io.hpp"

#include <sys/stat.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "common/common.hpp"

namespace rue::ref {

namespace {

constexpr int kGdnLayers = 30, kAttnLayers = 10;

// layer numbers: attention layers are 3, 7, ..., 39; the other 30 of 0..39 are GDN layers
int attn_layer(int ai) { return 3 + 4 * ai; }
std::vector<int> gdn_layers() {
  std::vector<int> v;
  for (int il = 0; il < kLayers; ++il)
    if (il % 4 != 3) v.push_back(il);
  return v;
}

void mkdir_p(const std::string& d) {
  std::string cur;
  std::stringstream ss(d);
  std::string part;
  if (!d.empty() && d[0] == '/') cur = "/";
  while (std::getline(ss, part, '/')) {
    if (part.empty()) continue;
    cur += part + "/";
    ::mkdir(cur.c_str(), 0777);
  }
}

void write_raw(const std::string& path, const void* p, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) fail("save_state: cannot write %s", path.c_str());
  if (bytes && std::fwrite(p, 1, bytes, f) != bytes) fail("save_state: short write to %s", path.c_str());
  std::fclose(f);
}

void read_raw(const std::string& path, void* p, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("load_state: cannot read %s", path.c_str());
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (static_cast<size_t>(sz) != bytes) {
    std::fclose(f);
    fail("load_state: %s holds %ld bytes, expected %zu", path.c_str(), sz, bytes);
  }
  if (bytes && std::fread(p, 1, bytes, f) != bytes) {
    std::fclose(f);
    fail("load_state: short read of %s", path.c_str());
  }
  std::fclose(f);
}

}  // namespace

void save_state(const State& st, const std::string& dir) {
  mkdir_p(dir);
  const auto gl = gdn_layers();
  if (st.conv.size() != gl.size() || st.S.size() != gl.size() || st.attn.size() != kAttnLayers) fail("save_state: unexpected state layout");
  std::ostringstream idx;
  idx << "name\tdtype\tshape\tfile\n";
  const int p = st.n_pos;
  auto put = [&](const std::string& name, const char* dtype, const std::string& shape, const std::string& file, const void* data, size_t bytes) {
    write_raw(dir + "/" + file, data, bytes);
    idx << name << "\t" << dtype << "\t" << shape << "\t" << file << "\n";
  };
  {
    std::ofstream f(dir + "/n_pos.txt");
    f << p << "\n";
  }
  put("tokens", "i32", std::to_string(p), "tokens.i32", st.tokens.data(), st.tokens.size() * 4);
  for (size_t gi = 0; gi < gl.size(); ++gi) {
    const std::string l = std::to_string(gl[gi]);
    put("L" + l + ".conv", "f32", "3x8192", "conv.L" + l + ".f32", st.conv[gi].data(), st.conv[gi].size() * 4);
    put("L" + l + ".S", "f32", "128x128x32", "S.L" + l + ".f32", st.S[gi].data(), st.S[gi].size() * 4);
  }
  put("ple_hist", "f32", "9x8192", "ple_hist.f32", st.ple_hist.data(), st.ple_hist.size() * 4);
  for (int ai = 0; ai < kAttnLayers; ++ai) {
    const AttnCache& c = st.attn[ai];
    const std::string l = std::to_string(attn_layer(ai));
    put("L" + l + ".k", "f16", "256x2x" + std::to_string(p), "attn.L" + l + ".k.f16", c.k.data(), c.k.size() * 2);
    put("L" + l + ".v", "f16", "256x2x" + std::to_string(p), "attn.L" + l + ".v.f16", c.v.data(), c.v.size() * 2);
    put("L" + l + ".raw", "f16", "128x" + std::to_string(p), "attn.L" + l + ".raw.f16", c.raw.data(), c.raw.size() * 2);
    put("L" + l + ".pool", "f16", "128x" + std::to_string(p / 4), "attn.L" + l + ".pool.f16", c.pool.data(), c.pool.size() * 2);
  }
  const std::string s = idx.str();
  write_raw(dir + "/state.tsv", s.data(), s.size());
}

State load_state(const std::string& dir) {
  State st;
  int p = 0;
  {
    std::ifstream f(dir + "/n_pos.txt");
    if (!(f >> p) || p < 0) fail("load_state: %s/n_pos.txt missing or malformed", dir.c_str());
  }
  st.n_pos = p;
  st.tokens.resize(p);
  read_raw(dir + "/tokens.i32", st.tokens.data(), static_cast<size_t>(p) * 4);
  const auto gl = gdn_layers();
  st.conv.assign(gl.size(), std::vector<float>(8192 * 3));
  st.S.assign(gl.size(), std::vector<float>(static_cast<size_t>(32) * 128 * 128));
  for (size_t gi = 0; gi < gl.size(); ++gi) {
    const std::string l = std::to_string(gl[gi]);
    read_raw(dir + "/conv.L" + l + ".f32", st.conv[gi].data(), st.conv[gi].size() * 4);
    read_raw(dir + "/S.L" + l + ".f32", st.S[gi].data(), st.S[gi].size() * 4);
  }
  st.ple_hist.assign(static_cast<size_t>(8192) * 9, 0.0f);
  read_raw(dir + "/ple_hist.f32", st.ple_hist.data(), st.ple_hist.size() * 4);
  st.attn.resize(kAttnLayers);
  for (int ai = 0; ai < kAttnLayers; ++ai) {
    AttnCache& c = st.attn[ai];
    const std::string l = std::to_string(attn_layer(ai));
    c.k.resize(static_cast<size_t>(p) * 512);
    c.v.resize(static_cast<size_t>(p) * 512);
    c.raw.resize(static_cast<size_t>(p) * 128);
    c.pool.resize(static_cast<size_t>(p / 4) * 128);
    read_raw(dir + "/attn.L" + l + ".k.f16", c.k.data(), c.k.size() * 2);
    read_raw(dir + "/attn.L" + l + ".v.f16", c.v.data(), c.v.size() * 2);
    read_raw(dir + "/attn.L" + l + ".raw.f16", c.raw.data(), c.raw.size() * 2);
    read_raw(dir + "/attn.L" + l + ".pool.f16", c.pool.data(), c.pool.size() * 2);
  }
  return st;
}

}  // namespace rue::ref
