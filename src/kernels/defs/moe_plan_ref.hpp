// moe_plan_ref.hpp: CPU twin of the routing plan of a verification window (glsl/include/moe_plan.glsl), for the test bench definitions of its producers and consumers.
#pragma once
#include <cstdint>
#include <vector>

namespace rue::kernels {

// ids[c * 8 + s] = the expert of slot s of column c. Returns 8 * cols entries of 4 words: the distinct experts in canonical order (column-major, slot-minor, first occurrence): expert, nibbles
// (1 + slot, 0 = not selected) of the columns 0..7, of the columns 8..15, U; then the unused entries: 0xFFFFFFFF, 0, 0, U.
inline std::vector<uint32_t> ref_window_plan(const std::vector<uint32_t>& ids, uint32_t cols) {
  std::vector<uint32_t> pl(ids.size() * 4, 0u);
  uint32_t U = 0;
  for (uint32_t y = 0; y < ids.size(); ++y) {
    bool first = true;
    for (uint32_t j = 0; j < y; ++j) first = first && ids[j] != ids[y];
    if (!first) continue;
    uint32_t nib[2] = {0, 0};
    for (uint32_t c = 0; c < cols; ++c)
      for (uint32_t s = 0; s < 8; ++s)
        if (ids[c * 8 + s] == ids[y]) nib[c >> 3] |= (s + 1) << (4 * (c & 7));
    pl[U * 4] = ids[y];
    pl[U * 4 + 1] = nib[0];
    pl[U * 4 + 2] = nib[1];
    ++U;
  }
  for (uint32_t r = 0; r < ids.size(); ++r) {
    if (r >= U) pl[r * 4] = 0xFFFFFFFFu;
    pl[r * 4 + 3] = U;
  }
  return pl;
}

}  // namespace rue::kernels
