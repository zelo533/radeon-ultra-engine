// nc_attn_merge: Mistral 5 Nano MQA, the chunk partials folded into the head outputs (GLSL glsl/nc_attn_merge.comp).
// Input: the partials of nc::mqa_chunk (what nc_attn_part produces, bit for bit) for the shapes of nc_attn_common.hpp.
// Output compared BIT-EXACT with nc::mqa_head(..., n_chunks = nch) of the same q, K, V and mask: the GPU partial + merge chain
// equals the CPU reference's attention, including nch = 1 (mqa_head's single-chunk path). The act32 copy (input of wo) is
// checked with act32_valid against the GPU's own floats.
#include <memory>

#include "kernels/defs/nc_attn_common.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::ncattn;

namespace {
struct PC {
  uint64_t part, out, oq, od, os;
  uint32_t nchunks;
  float one;
};
enum { B_PART, B_OUT, B_OQ, B_OD, B_OS };
}  // namespace

RUE_KERNEL(nc_attn_merge) {
  k.doc = "Mistral 5 Nano MQA merge: chunk partials in chunk order -> head outputs (float + act32), bit-exact with nc::mqa_head";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = parity_shapes();
  auto s = [](int64_t n, int64_t nch, int64_t mode) { return Params{{"n", n}, {"ncols", 1}, {"nch", nch}, {"mode", mode}, {"pad", 1}}; };
  k.bench_shapes = {s(2048, 32, 0), s(2048, 64, 0), s(40000, 32, 2), s(40000, 64, 2)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    auto d = std::make_shared<Data>(make_data(c.shape, c.kind));
    const std::vector<float> part = partials(*d);
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    const size_t nout = static_cast<size_t>(d->ncols) * kHeads * kDim;
    add("part", Role::Input, part.size() * 4, bytes_of(part));
    add("out", Role::Output, nout * 4, {});
    add("oq", Role::Output, nout, {});
    add("od", Role::Output, nout / 32 * 4, {});
    add("os", Role::Output, nout / 16 * 4, {});
    p.launches = [d](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.part = a[B_PART]; pc.out = a[B_OUT]; pc.oq = a[B_OQ]; pc.od = a[B_OD]; pc.os = a[B_OS];
      pc.nchunks = d->nch;
      pc.one = 1.0f;
      return std::vector<Launch>{Launch::make(pc, kHeads, d->ncols)};
    };
    auto ref = std::make_shared<std::vector<float>>();
    p.reference = [d, ref](const Blobs&, unsigned, Reference& out) {
      *ref = outputs(*d);
      out.expected[B_OUT] = bytes_of(*ref);
    };
    p.checks = {Check{B_OUT, Elem::F32, 0.0, 0.0}};
    p.validate = [d, ref, nout](const Blobs&, const Blobs& got, unsigned) -> std::string {
      size_t first = 0;
      const size_t nd = bit_diffs(got[B_OUT].data(), reinterpret_cast<const uint8_t*>(ref->data()), nout * 4, &first);
      if (nd) {
        uint32_t g, w;
        std::memcpy(&g, got[B_OUT].data() + first * 4, 4);
        std::memcpy(&w, &(*ref)[first], 4);
        return strf("%zu output words differ from nc::mqa_head in their bits; first [%zu] (column %zu head %zu dim %zu): got 0x%08x want 0x%08x", nd, first,
                    first / 4096, first / 256 % 16, first % 256, g, w);
      }
      const std::vector<float> fl = floats_of(got[B_OUT]);
      const int8_t* q = reinterpret_cast<const int8_t*>(got[B_OQ].data());
      const float* dd = reinterpret_cast<const float*>(got[B_OD].data());
      const int32_t* ss = reinterpret_cast<const int32_t*>(got[B_OS].data());
      for (uint32_t i = 0; i < d->ncols; ++i) {
        std::string why;
        if (!act32_valid(&fl[static_cast<size_t>(i) * 4096], 4096, q + static_cast<size_t>(i) * 4096, dd + static_cast<size_t>(i) * 128, ss + static_cast<size_t>(i) * 256, &why))
          return strf("act32 of column %u: %s", i, why.c_str());
      }
      return {};
    };
    p.weight_bytes = part.size() * 4;
    p.note = strf("n %u, %u chunk(s), %s", d->n, d->nch, d->mode == 0 ? "dense" : d->mode == 1 ? "sparse, ggml chunks" : "sparse, even chunks");
    return p;
  };
}
