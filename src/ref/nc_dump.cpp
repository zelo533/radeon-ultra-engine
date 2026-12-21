#include "ref/nc_dump.hpp"

#include <cstring>
#include <map>
#include <regex>
#include <set>

#include "common/common.hpp"
#include "ref/dump.hpp"
#include "ref/ggml_math.hpp"

namespace rue::ref::nc {

namespace gm = rue::ref::gm;

static std::string tap_name(const std::string& node) {
  static const std::regex re("^(.+)-(\\d+)$");
  std::smatch m;
  if (std::regex_match(node, m, re)) return "L" + m[2].str() + "." + m[1].str();
  return node;
}

bool is_nc_oracle_dump(const std::string& dir) {
  try {
    for (const auto& r : read_index(dir, {}))
      if (r.name == "l_out-0") return r.shape.rfind("3x", 0) == 0;
  } catch (const Error&) {
  }
  return false;
}

int oracle_to_taps(const std::string& oracle_dir, const std::string& out_dir, const std::vector<int>& positions) {
  const auto rows = read_index(oracle_dir, positions);
  std::map<int, std::vector<const IndexRow*>> by_pos;
  for (const auto& r : rows) by_pos[r.pos].push_back(&r);
  DumpWriter w(out_dir);
  int n = 0;
  for (auto& [pos, list] : by_pos) {
    Taps taps(".");   // a filter that matches everything (heavy names included)
    std::map<std::string, int> seen;
    for (const IndexRow* r : list) {
      if (r->file == "-" || r->name == "-") continue;
      std::string name = tap_name(r->name);
      const int k = seen[name]++;
      if (k > 0) name += "#" + std::to_string(k);
      std::vector<int64_t> shape = r->dims();
      while (shape.size() > 1 && shape.back() == 1) shape.pop_back();
      const auto b = read_file_bytes(oracle_dir + "/" + r->file);
      const size_t cnt = static_cast<size_t>(r->numel());
      if (r->dtype == "f32" && b.size() == cnt * 4) {
        taps.f32(name, reinterpret_cast<const float*>(b.data()), shape);
      } else if (r->dtype == "i32" && b.size() == cnt * 4) {
        taps.i32(name, reinterpret_cast<const int32_t*>(b.data()), shape);
      } else if ((r->dtype == "f16" || r->dtype == "bf16") && b.size() == cnt * 2) {
        std::vector<float> f(cnt);
        for (size_t i = 0; i < cnt; ++i) {
          uint16_t h;
          std::memcpy(&h, b.data() + 2 * i, 2);
          f[i] = r->dtype == "f16" ? gm::f16_to_f32(h) : gm::bf16_to_f32(h);
        }
        taps.f32(name, f.data(), shape);
      } else {
        continue;
      }
      ++n;
    }
    w.position(pos, 0, &taps, -1, 0.0);
  }
  return n;
}

}  // namespace rue::ref::nc
