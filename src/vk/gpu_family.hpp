// Radeon Ultra Engine, Vulkan core: which graphics cards the engine is written for.
//
// The kernels are tuned on and written for RDNA3 desktop cards (gfx1100 / gfx1101 / gfx1102 = Navi 31 / 32 / 33) under Mesa RADV: wave32 and wave64,
// 64 KiB of LDS per workgroup, WMMA, the Infinity Cache (MALL). Everything else the engine needs from the device (memory size, budget, limits,
// subgroup sizes) is read from Vulkan at start. This file only classifies a device by PCI id / name so that
//   * the default device choice picks an RDNA3 card instead of one fixed PCI id,
//   * another card is refused with the reason, or used with a warning when the user names it (RUE_DEVICE).
#pragma once

#include <cstdint>
#include <string>

namespace rue::vk {

enum class GpuFamily { Unknown, Navi31, Navi32, Navi33 };

// The RDNA3 desktop chip a device is, from its PCI vendor / device id (the name is the fallback for ids not in the table, e.g. a newer
// board of the same chip: RADV names its devices "AMD Radeon RX 7800 XT (RADV NAVI32)"). Unknown for everything else (other vendors,
// RDNA1/2/4, the RDNA3 laptop/APU parts Phoenix and Hawk Point, drivers other than RADV that do not say NAVI3x).
GpuFamily classify_gpu(uint32_t vendor_id, uint32_t device_id, const std::string& device_name);

const char* gpu_family_name(GpuFamily f);            // "navi31" ..., "unknown"
const char* gpu_family_boards(GpuFamily f);          // "RX 7900 XTX / XT / GRE, PRO W7800 / W7900" ...

}  // namespace rue::vk
