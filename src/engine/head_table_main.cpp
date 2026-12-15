// rue-headtable: the fingerprint of a model file's output matrix, and the source of src/engine/head_kappa.hpp for it.
//
//   rue-headtable --model FILE.gguf                       print the fingerprint of output.weight and whether it matches the compiled-in table
//   rue-headtable --model FILE.gguf --kappa KAPPA.f32     print a complete head_kappa.hpp (table from KAPPA.f32, the file's fingerprint)
//
// KAPPA.f32 is the table of 243 float32 values that tools/headstudy's `headstudy` writes (kappa_g_hi2.f32); see tools/headstudy/README.md.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/head_fingerprint.hpp"
#include "engine/head_kappa.hpp"
#include "gguf/gguf.hpp"

using namespace rue;
using namespace rue::engine;

int main(int argc, char** argv) {
  std::string model = env_str("RUE_MODEL"), kappa;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--kappa" && i + 1 < argc) kappa = argv[++i];
    else {
      std::fprintf(stderr, "usage: rue-headtable [--model FILE.gguf] [--kappa KAPPA.f32]\n");
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "rue-headtable: no model file (--model or RUE_MODEL)\n");
    return 2;
  }
  try {
    gguf::File f = gguf::File::open(model);
    const gguf::Tensor* t = f.find("output.weight");
    if (!t || t->type != gguf::Type::Q6_K || t->dims[0] != 2048 || t->row_bytes() != 1680) fail("output.weight is not a Q6_K matrix of 2,048 columns");
    const uint32_t rows = static_cast<uint32_t>(t->dims[1]);
    const double t0 = now_s();
    const uint64_t fp = head_fingerprint(t->data, rows, 1680);
    const double dt = now_s() - t0;
    const uint32_t nwg = (rows + 1023) / 1024;
    if (kappa.empty()) {
      const HeadTableDecision d = decide_head_table(fp, kHeadKappaFingerprint, nwg, kHeadKappaCount);
      std::printf("output.weight: %u rows, %u head workgroups, fingerprint %016llx (one thread: %.3f s)\n", rows, nwg, static_cast<unsigned long long>(fp), dt);
      std::printf("compiled-in table (head_kappa.hpp): %u entries, fingerprint %016llx -> %s\n", kHeadKappaCount,
                  static_cast<unsigned long long>(kHeadKappaFingerprint), d.two_stage ? "matches this file: two-stage head" : "does NOT match this file: exact full head");
      return d.two_stage ? 0 : 1;
    }
    std::FILE* fk = std::fopen(kappa.c_str(), "rb");
    if (!fk) fail("cannot open %s", kappa.c_str());
    std::vector<float> v(nwg);
    const size_t got = std::fread(v.data(), sizeof(float), v.size(), fk);
    std::fseek(fk, 0, SEEK_END);
    const long size = std::ftell(fk);
    std::fclose(fk);
    if (got != nwg || size != static_cast<long>(nwg * sizeof(float))) fail("%s must hold exactly %u float32 values (this file's head has %u workgroups)", kappa.c_str(), nwg, nwg);
    std::printf(
        "// Per-workgroup error bound table of the two-stage output head (preselector hi2, %u workgroups of 1,024 rows of output.weight).\n"
        "// kappa_g = max |E - A| / ||x'|| over the calibration positions (CPU study, tools/headstudy), E the exact logit, A the preselector's\n"
        "// approximation, x' the 8-bit activation the card multiplies. NOT multiplied by the safety factor 1.5: the engine does that (decode_plan.cpp).\n"
        "//\n"
        "// Valid for ONE model file: the one whose output matrix has the fingerprint below. The engine computes the fingerprint of the file it loads\n"
        "// (head_fingerprint.hpp, while it builds the head arrays) and, if it differs, uses the exact full head instead of this table.\n"
        "// To make a table for another file: tools/headstudy/README.md (the program rue-headtable prints this whole file).\n"
        "#pragma once\n#include <cstdint>\nnamespace rue::engine {\nconstexpr uint32_t kHeadKappaCount = %u;\nconstexpr uint64_t kHeadKappaFingerprint = 0x%016llxull;\n"
        "constexpr float kHeadKappaHi2[kHeadKappaCount] = {\n",
        nwg, nwg, static_cast<unsigned long long>(fp));
    for (uint32_t i = 0; i < nwg; ++i) {
      if (i % 6 == 0) std::printf("  ");
      std::printf("%.9gf,%s", static_cast<double>(v[i]), (i % 6 == 5 || i + 1 == nwg) ? "\n" : " ");
    }
    std::printf("};\n}  // namespace rue::engine\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-headtable: %s\n", e.what());
    return 2;
  }
}
