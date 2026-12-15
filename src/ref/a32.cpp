#include "ref/a32.hpp"

#include <cmath>

#include "common/common.hpp"

namespace rue::ref::a32 {

void quantize(const float* v, size_t n, float* d, int8_t* q, int32_t* s) {
  if (n % 32 != 0) fail("a32::quantize: length %zu is not a multiple of 32", n);
  const float tiny = std::ldexp(1.0f, -118);
  for (size_t b = 0; b < n / 32; ++b) {
    const float* x = v + 32 * b;
    float maxabs = 0.0f;
    bool has_inf = false;
    for (int i = 0; i < 32; ++i) {
      if (std::isnan(x[i])) continue;                // NaN lanes do not take part in the maximum
      if (std::isinf(x[i])) has_inf = true;
      maxabs = std::fmax(maxabs, std::fabs(x[i]));
    }
    int32_t s0 = 0, s1 = 0;
    if (has_inf || maxabs < tiny || maxabs == 0.0f) {   // the exact zero block
      d[b] = 0.0f;
      if (q)
        for (int i = 0; i < 32; ++i) q[32 * b + i] = 0;
    } else {
      const float inv = 127.0f / maxabs;
      d[b] = maxabs / 127.0f;
      for (int i = 0; i < 32; ++i) {
        float r = std::isnan(x[i]) ? 0.0f : std::nearbyintf(x[i] * inv);   // default rounding mode: half to even
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        const int8_t qq = static_cast<int8_t>(r);
        if (q) q[32 * b + i] = qq;
        (i < 16 ? s0 : s1) += qq;
      }
    }
    if (s) {
      s[2 * b] = s0;
      s[2 * b + 1] = s1;
    }
  }
}

void round_trip(const float* v, size_t n, float* out) {
  if (n % 32 != 0) fail("a32::round_trip: length %zu is not a multiple of 32", n);
  const float tiny = std::ldexp(1.0f, -118);
  for (size_t b = 0; b < n / 32; ++b) {
    const float* x = v + 32 * b;
    float maxabs = 0.0f;
    bool has_inf = false;
    for (int i = 0; i < 32; ++i) {
      if (std::isnan(x[i])) continue;
      if (std::isinf(x[i])) has_inf = true;
      maxabs = std::fmax(maxabs, std::fabs(x[i]));
    }
    if (has_inf || maxabs < tiny || maxabs == 0.0f) {
      for (int i = 0; i < 32; ++i) out[32 * b + i] = 0.0f;
      continue;
    }
    const float inv = 127.0f / maxabs;
    const float d = maxabs / 127.0f;
    for (int i = 0; i < 32; ++i) {
      float r = std::isnan(x[i]) ? 0.0f : std::nearbyintf(x[i] * inv);
      if (r > 127.0f) r = 127.0f;
      if (r < -127.0f) r = -127.0f;
      out[32 * b + i] = static_cast<float>(static_cast<int8_t>(r)) * d;
    }
  }
}

}  // namespace rue::ref::a32
