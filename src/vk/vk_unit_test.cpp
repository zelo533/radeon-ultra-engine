// CPU-only checks of rue_vk (no device needed): embedded shader table, specialization keys, helpers.
#include <cstdio>
#include <cstring>

#include "vk/builtin.hpp"
#include "vk/pipeline.hpp"

using namespace rue::vk;

int main() {
  int bad = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      ++bad;
    }
  };
  ShaderSet set = builtin_shaders();
  check(set.size() >= 3, "builtin shader table has the probe shaders");
  for (const char* n : {"probe_xor", "fill_index", "probe_inc"}) {
    const ShaderBlob* b = set.find(n);
    check(b != nullptr, n);
    if (b) {
      check(b->bytes > 20 && b->bytes % 4 == 0, "spir-v size is a multiple of 4");
      check(b->code[0] == 0x07230203u, "spir-v magic number");
    }
  }
  check(set.find("no_such_shader") == nullptr, "unknown shader name -> nullptr");

  SpecConsts a;
  a.set(3, 7).set(1, 5).set(3, 9);
  check(a.items.size() == 2 && a.items[0].first == 1 && a.items[1].second == 9, "SpecConsts sorted, overwrite");
  check(a.str() == "1=5,3=9", "SpecConsts::str");
  SpecConsts b;
  b.set(1, 5).set(3, 9);
  check(a == b, "SpecConsts equality");
  SpecConsts f;
  f.set_f(0, 1.0f);
  check(f.items[0].second == 0x3f800000u, "set_f stores the float bits");

  PipelineDesc d1, d2;
  d1.shader = d2.shader = "k";
  d1.spec = a;
  d2.spec = a;
  check(d1.key() == d2.key(), "same description -> same key");
  d2.subgroup = 64;
  check(d1.key() != d2.key(), "subgroup size is part of the key");
  d2.subgroup = 32;
  d2.spec.set(9, 1);
  check(d1.key() != d2.key(), "spec constants are part of the key");

  check(align_up(1, 256) == 256 && align_up(256, 256) == 256 && align_up(257, 256) == 512, "align_up");
  check(std::strcmp(result_name(VK_ERROR_DEVICE_LOST), "VK_ERROR_DEVICE_LOST") == 0, "result_name");
  bool threw = false;
  try {
    RUE_VK(VK_ERROR_OUT_OF_DEVICE_MEMORY);
  } catch (const rue::Error& e) {
    threw = std::strstr(e.what(), "VK_ERROR_OUT_OF_DEVICE_MEMORY") != nullptr;
  }
  check(threw, "RUE_VK throws rue::Error naming the result");

  if (bad) return 1;
  std::puts("vk unit: ok");
  return 0;
}
