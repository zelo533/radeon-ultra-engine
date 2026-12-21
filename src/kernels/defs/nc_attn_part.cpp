// nc_attn_part: Mistral 5 Nano MQA decode attention, the per-chunk partials (GLSL glsl/nc_attn_part.comp). BIT-EXACT against
// nc::mqa_chunk (src/ref/nc_ops.cpp, ggml flash_attn_ext_f16_one_chunk) for every (column, chunk, head): vkq[256], M, S.
// Shapes and data: kernels/defs/nc_attn_common.hpp (dense over every visible cell, sparse over the 2048 cells of nc::top_k on
// random scores, by ggml's cell-index chunks (mode 1) or by equal counts (mode 2); n_kv 1 .. 131,072).
#include <memory>

#include "kernels/defs/nc_attn_common.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::ncattn;

namespace {
struct PC {
  uint64_t q, kc, vc, sel, part;
  uint32_t pos0, row_bytes, mode, chunk_len, nsel, sel_stride;
  float scale, one;
};
enum { B_Q, B_K, B_V, B_SEL, B_PART };
}  // namespace

RUE_KERNEL(nc_attn_part) {
  k.doc = "Mistral 5 Nano MQA partials: 16 q heads x 1 kv head, dim 256, one chunk of cells per workgroup (dense / top-2048 sparse), bit-exact with nc::mqa_chunk";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = parity_shapes();
  auto s = [](int64_t n, int64_t nch, int64_t mode) { return Params{{"n", n}, {"ncols", 1}, {"nch", nch}, {"mode", mode}, {"pad", 1}}; };
  k.bench_shapes = {s(1000, 16, 0), s(2048, 32, 0), s(2048, 64, 0), s(40000, 32, 2), s(40000, 64, 2), s(131072, 32, 2), s(131072, 32, 1)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    auto d = std::make_shared<Data>(make_data(c.shape, c.kind));
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    std::vector<uint32_t> sel = d->sel.empty() ? std::vector<uint32_t>(kTopK, 0u) : d->sel;
    add("q", Role::Input, d->q.size() * 4, bytes_of(d->q));
    add("k", Role::Weights, d->k.size() * 2, bytes_u16(d->k));
    add("v", Role::Weights, d->v.size() * 2, bytes_u16(d->v));
    add("sel", Role::Input, sel.size() * 4, bytes_u32(sel));
    add("part", Role::Output, static_cast<size_t>(d->ncols) * d->nch * kHeads * kNcPartStride * 4, {});
    p.launches = [d](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.q = a[B_Q]; pc.kc = a[B_K]; pc.vc = a[B_V]; pc.sel = a[B_SEL]; pc.part = a[B_PART];
      pc.pos0 = d->n - 1;
      pc.row_bytes = kDim * 2;
      pc.mode = d->mode;
      pc.chunk_len = d->len;
      pc.nsel = kTopK;
      pc.sel_stride = kTopK;
      pc.scale = kScale;
      pc.one = 1.0f;
      return std::vector<Launch>{Launch::make(pc, d->nch, d->ncols)};
    };
    auto ref = std::make_shared<std::vector<float>>();
    p.reference = [d, ref](const Blobs&, unsigned, Reference& out) {
      *ref = partials(*d);
      out.expected[B_PART] = bytes_of(*ref);
    };
    p.checks = {Check{B_PART, Elem::F32, 0.0, 0.0}};
    p.validate = [d, ref](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const std::vector<float>& want = *ref;
      size_t first = 0;
      const size_t nd = bit_diffs(got[B_PART].data(), reinterpret_cast<const uint8_t*>(want.data()), want.size() * 4, &first);
      if (nd) {
        uint32_t g, w;
        std::memcpy(&g, got[B_PART].data() + first * 4, 4);
        std::memcpy(&w, &want[first], 4);
        return strf("%zu partial words differ in their bits; first at float %zu (column %zu chunk %zu head %zu slot %zu): got 0x%08x want 0x%08x",
                    nd, first, first / (static_cast<size_t>(d->nch) * kHeads * kNcPartStride), first / (kHeads * kNcPartStride) % d->nch,
                    first / kNcPartStride % kHeads, first % kNcPartStride, g, w);
      }
      return {};
    };
    const uint64_t cells = d->mode == 0 ? static_cast<uint64_t>(d->n) * d->ncols : static_cast<uint64_t>(kTopK) * d->ncols;
    p.weight_bytes = cells * kDim * 2 * 2;
    p.note = strf("n %u%s, %u chunk(s) of %u %s, %s", d->n, d->n_kv != d->n + d->ncols - 1 ? strf(" (n_kv %u)", d->n_kv).c_str() : "", d->nch, d->len,
                  d->mode == 2 ? "selected cells" : "cells", d->mode == 0 ? "dense" : d->mode == 1 ? "sparse, ggml chunks" : "sparse, even chunks");
    return p;
  };
}
