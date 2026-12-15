// Writes the golden vectors in src/quant/testdata/: per type a few blocks of pseudo-random bytes and the floats
// ggml's own decoder produces for them. Run ONCE on the box (needs the oracle build); the output is committed.
//   rue_quant_gen_golden OUTDIR
// File layout (little endian): "RUEG", u32 ggml type, u32 n_blocks, u32 n_elems, u32 src_bytes, src bytes, n_elems floats.
#include <cstdio>
#include <string>

#include "oracle_util.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s OUTDIR\n", argv[0]);
    return 2;
  }
  for (oracle::Type t : oracle::kRequiredTypes) {
    const size_t be = rue::gguf::type_block_elems(t);
    const size_t nblocks = be == 1 ? 1024 : be == 32 ? 64 : 8;   // 1024 / 2048 / 2048 elements
    const size_t n_elems = nblocks * be;
    std::vector<uint8_t> src = oracle::random_blocks(t, /*seed=*/1, nblocks);
    std::vector<float> ref(n_elems);
    oracle::ggml_decode(t, src.data(), ref.data(), int64_t(n_elems));
    std::string path = std::string(argv[1]) + "/" + rue::gguf::type_name(t) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
      std::perror(path.c_str());
      return 1;
    }
    const uint32_t hdr[4] = {uint32_t(t), uint32_t(nblocks), uint32_t(n_elems), uint32_t(src.size())};
    std::fwrite("RUEG", 1, 4, f);
    std::fwrite(hdr, 4, 4, f);
    std::fwrite(src.data(), 1, src.size(), f);
    std::fwrite(ref.data(), 4, ref.size(), f);
    std::fclose(f);
    std::printf("%-8s %5zu blocks %5zu elements %7zu bytes -> %s\n", rue::gguf::type_name(t), nblocks, n_elems,
                src.size() + n_elems * 4 + 20, path.c_str());
  }
  return 0;
}
