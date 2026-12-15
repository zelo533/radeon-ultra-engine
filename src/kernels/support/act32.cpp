#include "kernels/support/act32.hpp"

#include <cmath>
#include <cstring>

#include "common/common.hpp"

namespace rue::kernels {

Act32 act32_quantize(const float* v, size_t n) {
  if (n % 32 != 0) fail("act32_quantize: length %zu is not a multiple of 32", n);
  Act32 a;
  a.q.resize(n);
  a.d.resize(n / 32);
  a.s.resize(n / 16);
  for (size_t b = 0; b < n / 32; ++b) {
    const float* x = v + 32 * b;
    float maxabs = 0.0f;
    for (int i = 0; i < 32; ++i) maxabs = std::fmax(maxabs, std::fabs(x[i]));
    int32_t s0 = 0, s1 = 0;
    if (maxabs == 0.0f || !std::isfinite(maxabs)) {
      a.d[b] = 0.0f;
      for (int i = 0; i < 32; ++i) a.q[32 * b + i] = 0;
    } else {
      const float inv = 127.0f / maxabs;
      a.d[b] = maxabs / 127.0f;
      for (int i = 0; i < 32; ++i) {
        float r = std::nearbyintf(x[i] * inv);   // default rounding mode: half to even
        if (r > 127.0f) r = 127.0f;
        if (r < -127.0f) r = -127.0f;
        const int8_t q = static_cast<int8_t>(r);
        a.q[32 * b + i] = q;
        (i < 16 ? s0 : s1) += q;
      }
    }
    a.s[2 * b] = s0;
    a.s[2 * b + 1] = s1;
  }
  return a;
}

void act32_dequantize(const Act32& a, float* out) {
  for (size_t i = 0; i < a.q.size(); ++i) out[i] = static_cast<float>(a.q[i]) * a.d[i / 32];
}

bool act32_valid(const float* v, size_t n, const int8_t* q, const float* d, const int32_t* s, std::string* why) {
  auto bad = [&](const std::string& m) {
    if (why) *why = m;
    return false;
  };
  if (n % 32 != 0) return bad("length is not a multiple of 32");
  for (size_t b = 0; b < n / 32; ++b) {
    const float* x = v + 32 * b;
    double maxabs = 0.0;
    for (int i = 0; i < 32; ++i) maxabs = std::fmax(maxabs, std::fabs(static_cast<double>(x[i])));
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[32 * b + i];
    if (s[2 * b] != s0 || s[2 * b + 1] != s1) return bad(strf("block %zu: half sums do not match q", b));
    if (maxabs == 0.0) {
      if (d[b] != 0.0f) return bad(strf("block %zu: all-zero input but d = %g", b, static_cast<double>(d[b])));
      for (int i = 0; i < 32; ++i)
        if (q[32 * b + i] != 0) return bad(strf("block %zu element %d: all-zero input but q = %d", b, i, q[32 * b + i]));
      continue;
    }
    const double want_d = maxabs / 127.0;
    if (std::fabs(static_cast<double>(d[b]) - want_d) > 3e-7 * want_d)
      return bad(strf("block %zu: d = %.9g, expected %.9g", b, static_cast<double>(d[b]), want_d));
    const double inv = 127.0 / maxabs;
    for (int i = 0; i < 32; ++i) {
      const double t = static_cast<double>(x[i]) * inv;
      const double err = std::fabs(static_cast<double>(q[32 * b + i]) - t);
      if (err > 0.5 + 2e-4) return bad(strf("block %zu element %d: q = %d for scaled value %.6f", b, i, q[32 * b + i], t));
    }
  }
  return true;
}

}  // namespace rue::kernels
