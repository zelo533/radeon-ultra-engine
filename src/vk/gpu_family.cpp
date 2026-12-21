#include "vk/gpu_family.hpp"

#include <algorithm>
#include <cctype>

namespace rue::vk {

namespace {

// PCI device ids of the RDNA3 discrete chips (vendor 0x1002), from Mesa's amdgpu.ids.
constexpr uint32_t kNavi31[] = {0x7448, 0x7449, 0x744a, 0x744b, 0x744c, 0x745e};
constexpr uint32_t kNavi32[] = {0x7460, 0x7461, 0x7470, 0x747e};
constexpr uint32_t kNavi33[] = {0x7480, 0x7483, 0x7489};

template <size_t N>
bool has(const uint32_t (&a)[N], uint32_t id) {
  return std::find(a, a + N, id) != a + N;
}

}  // namespace

GpuFamily classify_gpu(uint32_t vendor_id, uint32_t device_id, const std::string& device_name) {
  if (vendor_id != 0x1002) return GpuFamily::Unknown;
  if (has(kNavi31, device_id)) return GpuFamily::Navi31;
  if (has(kNavi32, device_id)) return GpuFamily::Navi32;
  if (has(kNavi33, device_id)) return GpuFamily::Navi33;
  std::string n = device_name;
  for (char& c : n) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  if (n.find("NAVI31") != std::string::npos) return GpuFamily::Navi31;
  if (n.find("NAVI32") != std::string::npos) return GpuFamily::Navi32;
  if (n.find("NAVI33") != std::string::npos) return GpuFamily::Navi33;
  return GpuFamily::Unknown;
}

const char* gpu_family_name(GpuFamily f) {
  switch (f) {
    case GpuFamily::Navi31: return "navi31";
    case GpuFamily::Navi32: return "navi32";
    case GpuFamily::Navi33: return "navi33";
    default: return "unknown";
  }
}

const char* gpu_family_boards(GpuFamily f) {
  switch (f) {
    case GpuFamily::Navi31: return "RX 7900 XTX / XT / GRE, PRO W7800 / W7900";
    case GpuFamily::Navi32: return "RX 7800 XT / 7700 XT / 7700, PRO W7700";
    case GpuFamily::Navi33: return "RX 7600 / 7600 XT, PRO W7500 / W7600";
    default: return "";
  }
}

}  // namespace rue::vk
