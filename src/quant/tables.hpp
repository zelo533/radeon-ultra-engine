// Lookup tables of the ggml quantisation formats (values copied from ggml, see tables.cpp for source and licence).
#pragma once

#include <cstdint>

namespace rue::quant::tables {

// Bit k of a sign byte negates value k of its group of 8 (kmask_iq2xs[k] == 1 << k).
extern const uint8_t kmask_iq2xs[8];
// 7-bit code -> 8 sign bits: bit 7 is the parity of the low 7 bits, so every code has an even number of negatives.
extern const uint8_t ksigns_iq2xs[128];

// Grids: one entry = one group of 8 (u64) or 4 (u32) unsigned magnitudes, byte j of the little-endian integer is
// value j of the group. iq1s_grid bytes are int8 (-1, 0, +1).
extern const uint64_t iq2xxs_grid[256];
extern const uint64_t iq2xs_grid[512];
extern const uint64_t iq2s_grid[1024];
extern const uint32_t iq3xxs_grid[256];
extern const uint32_t iq3s_grid[512];
extern const uint64_t iq1s_grid[2048];

// IQ4_NL / IQ4_XS: 4-bit code -> int8 value (non-linear).
extern const int8_t kvalues_iq4nl[16];

constexpr float kIq1Delta = 0.125f;  // IQ1S_DELTA = IQ1M_DELTA

}  // namespace rue::quant::tables
