// CPU-only checks of the card classification (vk/gpu_family.hpp): the RDNA3 desktop chips are found by PCI id or by the RADV name,
// everything else (other vendors, RDNA2, RDNA4, the RDNA3 APUs) is Unknown.
#include <cstdio>
#include <string>

#include "vk/gpu_family.hpp"

using rue::vk::classify_gpu;
using rue::vk::GpuFamily;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int main() {
  CHECK(classify_gpu(0x1002, 0x744c, "AMD Radeon RX 7900 XT (RADV NAVI31)") == GpuFamily::Navi31);
  CHECK(classify_gpu(0x1002, 0x744c, "") == GpuFamily::Navi31);               // by id alone (XTX, XT, GRE share it)
  CHECK(classify_gpu(0x1002, 0x7448, "") == GpuFamily::Navi31);               // PRO W7900
  CHECK(classify_gpu(0x1002, 0x747e, "AMD Radeon RX 7800 XT (RADV NAVI32)") == GpuFamily::Navi32);
  CHECK(classify_gpu(0x1002, 0x7480, "AMD Radeon RX 7600 XT (RADV NAVI33)") == GpuFamily::Navi33);
  CHECK(classify_gpu(0x1002, 0x9999, "AMD Radeon RX 7700 XT (RADV NAVI32)") == GpuFamily::Navi32);   // a board id not in the table: the name decides
  CHECK(classify_gpu(0x1002, 0x9999, "amd radeon (radv navi33)") == GpuFamily::Navi33);
  CHECK(classify_gpu(0x1002, 0x73bf, "AMD Radeon RX 6800 XT (RADV NAVI21)") == GpuFamily::Unknown);   // RDNA2
  CHECK(classify_gpu(0x1002, 0x7550, "AMD Radeon RX 9070 XT (RADV GFX1201)") == GpuFamily::Unknown);  // RDNA4
  CHECK(classify_gpu(0x1002, 0x15bf, "AMD Radeon 780M Graphics (RADV PHOENIX)") == GpuFamily::Unknown);   // RDNA3 APU
  CHECK(classify_gpu(0x10de, 0x744c, "NVIDIA") == GpuFamily::Unknown);
  CHECK(std::string(rue::vk::gpu_family_name(GpuFamily::Navi32)) == "navi32");
  if (failures) return 1;
  std::printf("gpu_family: all checks passed\n");
  return 0;
}
