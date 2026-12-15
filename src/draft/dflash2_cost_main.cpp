// rue-dflash2-cost: bytes the DFlash2 drafter reads per inject call and per forecast call, by tensor group, for one drafter file,
// and the head cost if a shortlist of S token rows replaced the full output head for the 7 proposal rows.
//   rue-dflash2-cost DRAFTER.gguf   (RUE_MODEL = target weights)
#include <cstdio>
#include <string>

#include "common/common.hpp"
#include "draft/dflash2.hpp"

using namespace rue;
using namespace rue::draft;

int main(int argc, char** argv) {
  try {
    if (argc < 2) fail("usage: rue-dflash2-cost DRAFTER.gguf");
    const std::string model = env_str("RUE_MODEL");
    if (model.empty()) fail("RUE_MODEL not set");
    auto w = Dflash2Weights::load(argv[1], model);
    const double bw = 790e9;   // streaming-read roofline of the card (docs/DEV.md)
    size_t inj = 0, fc = 0;
    std::printf("%-78s %12s %12s\n", "tensor group", "inject MB", "forecast MB");
    for (const auto& c : w->cost()) {
      std::printf("%-78s %12.2f %12.2f\n", c.what.c_str(), c.inject_bytes / 1e6, c.forecast_bytes / 1e6);
      inj += c.inject_bytes;
      fc += c.forecast_bytes;
    }
    std::printf("%-78s %12.2f %12.2f\n", "TOTAL", inj / 1e6, fc / 1e6);
    std::printf("at %.0f GB/s: inject %.3f ms, forecast %.3f ms, together %.3f ms\n", bw / 1e9, inj / bw * 1e3, fc / bw * 1e3, (inj + fc) / bw * 1e3);
    const double head = static_cast<double>(w->head.bytes());
    std::printf("\nhead (output.weight %s, %lld rows x %zu B = %.1f MB): full %.3f ms at %.0f GB/s\n", gguf::type_name(w->head.type), static_cast<long long>(w->head.n),
                w->head.row_bytes, head / 1e6, head / bw * 1e3, bw / 1e9);
    for (int s : {32768, 65536, 98304}) {
      const double b = static_cast<double>(s) * w->head.row_bytes;
      std::printf("  shortlist %6d rows: %7.1f MB, %.3f ms (saves %.3f ms, %.1f MB); forecast total %.1f MB / %.3f ms\n", s, b / 1e6, b / bw * 1e3, (head - b) / bw * 1e3,
                  (head - b) / 1e6, (fc - head + b) / 1e6, (fc - head + b) / bw * 1e3);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-cost: %s\n", e.what());
    return 1;
  }
}
