// act32: the activation format every quantised-weight kernel consumes (docs/DESIGN.md section 4).
//
// A vector of N floats (N a multiple of 32) is stored as three arrays:
//   int8  q[N]       quantised values
//   float d[N/32]    one scale per block of 32 values
//   int32 s[N/16]    sum of q over each half block of 16 (K-quant "min" terms and the per-16 scales of Q6_K need them)
// Per block of 32 values v:
//   maxabs = max |v_i|
//   maxabs == 0:  d = 0, every q_i = 0
//   otherwise:    inv = 127 / maxabs;  q_i = round_half_even(v_i * inv), clamped to [-127, 127];  d = maxabs / 127
// The dequantised value is q_i * d. On the GPU the three arrays are three buffers (q 16-byte aligned).
//
// Exactness contract. A kernel that CONSUMES act32 is tested with a given act32 input and must reproduce the integer
// sums bit for bit (they are exact in any order). A kernel that PRODUCES act32 cannot be bit-compared with this CPU
// code: GPU division is not IEEE-exact, so q may differ by one step exactly at a rounding tie and d by an ulp. Use
// act32_valid() to check a producer: every q must be a correct rounding of v_i * inv within a small tolerance, d must
// match maxabs / 127 within 2 ulp, and the sums must equal the sums of that same q.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rue::kernels {

struct Act32 {
  std::vector<int8_t> q;
  std::vector<float> d;
  std::vector<int32_t> s;
  size_t n() const { return q.size(); }
};

// n must be a multiple of 32 (throws rue::Error otherwise).
Act32 act32_quantize(const float* v, size_t n);
void act32_dequantize(const Act32& a, float* out);

// True when (q, d, s) is a valid act32 encoding of v (see the contract above). On failure *why names the first
// offending block and element.
bool act32_valid(const float* v, size_t n, const int8_t* q, const float* d, const int32_t* s, std::string* why);

}  // namespace rue::kernels
