// pf_moe_book: top-8 of the router logits of a whole chunk, histogram, stable counting sort of the (token, slot) pairs by expert, and the
// work-item queue of the expert GEMMs (glsl/pf_moe_book.comp: three launches of one shader, stage 0 / 1 / 2). CPU reference: pfmoe::route_all
// and pfmoe::sort_cpu (pf_moe_host.hpp). Everything but the softmax weights is integer and compared exactly.
#include <cstdio>
#include <memory>

#include "kernels/defs/pf_moe_host.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t logits, sel_id, sel_w, cnt, estart, items, ctrl, pair;
  uint32_t T, stage;
};

void adversarial_column(Rng& rng, uint32_t col, float* x) {
  const float inf = std::numeric_limits<float>::infinity();
  for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(rng.normal() * 3.0);
  switch (col % 8) {
    case 0: for (int i = 0; i < 256; ++i) x[i] = 0.5f; break;                                         // everything equal: experts 0..7
    case 1: for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(rng.below(5)); break;            // heavy ties
    case 2: for (int i = 0; i < 256; ++i) if (rng.below(4) == 0) x[i] = std::nanf(""); break;         // NaN = -inf
    case 3: for (int i = 0; i < 256; ++i) x[i] = std::nanf(""); break;                                // all NaN: experts 0..7
    case 4: for (int i = 0; i < 256; ++i) x[i] = rng.below(3) == 0 ? -inf : static_cast<float>(rng.normal()); x[17] = inf; x[200] = inf; break;
    case 5: for (int i = 0; i < 256; ++i) x[i] = -inf; x[255] = 1.0f; x[0] = 2.0f; break;           // 2 finite, ranks 2..7 are -inf ties
    case 6: for (int i = 0; i < 256; ++i) x[i] = static_cast<float>(i); break;                        // the same 8 experts for many tokens (hot)
    default: break;
  }
}
}  // namespace

RUE_KERNEL(pf_moe_book) {
  k.doc = "prompt reading: per-token top-8, partition histogram, stable counting sort of the (token, slot) pairs by expert, work-item queue (3 launches)";
  k.spec_axis("wg", 0, {256}, 256);
  k.spec_axis("grp", 1, {16, 32, 64, 128}, 64);
  k.info_axis("only", {0, 1, 2, 3}, 0);   // 0: all three stages; 1: stage 0 alone; 2: stages 0 and 1; 3: stage 2 alone (timing of the stages; the result is then incomplete)
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial", "skew", "hot", "tied"};
  k.parity_shapes = {Params{{"T", 1}, {"b", 0}}, Params{{"T", 5}, {"b", 0}}, Params{{"T", 31}, {"b", 0}}, Params{{"T", 32}, {"b", 0}}, Params{{"T", 33}, {"b", 0}}, Params{{"T", 100}, {"b", 0}}, Params{{"T", 257}, {"b", 0}}};
  k.bench_shapes = {Params{{"T", 2048}, {"b", 1}}, Params{{"T", 512}, {"b", 1}}, Params{{"T", 4096}, {"b", 1}}};
  k.valid = [](const Params& v, const Params& s) { return v.get("only") == 0 || s.get("b", 0) == 1; };   // the single-stage variants are for timing only
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), grp = c.variant.u32("grp"), only = c.variant.u32("only");
    const uint32_t npart = (T + pfmoe::kPart - 1) / pfmoe::kPart;
    std::vector<float> lg;
    std::string label = c.kind;
    if (c.kind == "skew") lg = pfmoe::skew_logits(c.rng, T, 0.9, 12345);
    else if (c.kind == "hot") {   // every token routes to the same 8 experts (all tokens on one expert group): the worst case for one work queue
      lg.assign(size_t(T) * 256, 0.0f);
      for (uint32_t t = 0; t < T; ++t)
        for (int e = 0; e < 256; ++e) lg[size_t(t) * 256 + e] = static_cast<float>((e * 37 + 11) % 256) * 0.01f + static_cast<float>(c.rng.normal() * 1e-3);
    } else if (c.kind == "tied") lg.assign(size_t(T) * 256, 1.25f);   // all logits equal: experts 0..7 for every token, lowest index first
    else {
      lg.resize(size_t(T) * 256);
      for (uint32_t t = 0; t < T; ++t) {
        if (c.kind == "adversarial") adversarial_column(c.rng, t, &lg[size_t(t) * 256]);
        else for (int e = 0; e < 256; ++e) lg[size_t(t) * 256 + e] = static_cast<float>(c.rng.normal() * 2.0);
      }
    }
    auto route = std::make_shared<pfmoe::Route>(pfmoe::route_all(lg.data(), T));
    auto sorted = std::make_shared<pfmoe::Sorted>(pfmoe::sort_cpu(*route, T, grp));
    const uint32_t nitems_max = pfmoe::max_items(T, grp);
    Problem p;
    auto buf = [](const char* n, Role r, size_t bytes, std::vector<uint8_t> init = {}) { BufferSpec b; b.name = n; b.role = r; b.bytes = bytes; b.init = std::move(init); return b; };
    std::vector<uint8_t> lgb(lg.size() * 4);
    std::memcpy(lgb.data(), lg.data(), lgb.size());
    p.bufs.push_back(buf("logits", Role::Input, lgb.size(), lgb));                          // 0
    p.bufs.push_back(buf("sel_id", Role::Output, size_t(T) * 32));                          // 1
    p.bufs.push_back(buf("sel_w", Role::Output, size_t(T) * 32));                           // 2
    p.bufs.push_back(buf("cnt", Role::Output, size_t(npart) * 256 * 4));                    // 3
    p.bufs.push_back(buf("estart", Role::Output, 257 * 4));                                 // 4
    p.bufs.push_back(buf("items", Role::Output, size_t(nitems_max) * 16));                  // 5
    p.bufs.push_back(buf("ctrl", Role::Output, 8));                                         // 6
    p.bufs.push_back(buf("pair", Role::Output, size_t(T) * 32));                            // 7
    p.barrier_between_launches = true;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      std::vector<Launch> l;
      auto mk = [&](uint32_t stage, uint32_t gx) { return Launch::make(PC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], T, stage}, gx); };
      if (only == 0 || only == 1 || only == 2) l.push_back(mk(0, npart));
      if (only == 0 || only == 2) l.push_back(mk(1, 1));
      if (only == 0 || only == 3) l.push_back(mk(2, npart));
      return l;
    };
    if (only == 0) {
      p.checks = {Check{1, Elem::U32, 0, 0}, Check{2, Elem::F32, 1e-30, 5e-6}, Check{3, Elem::U32, 0, 0}, Check{4, Elem::U32, 0, 0}, Check{6, Elem::U32, 0, 0}, Check{7, Elem::U32, 0, 0}};
      p.reference = [=](const Blobs&, unsigned, Reference& out) {
        out.expected[1].resize(size_t(T) * 32); out.expected[2].resize(size_t(T) * 32); out.expected[3].resize(size_t(npart) * 256 * 4);
        out.expected[4].resize(257 * 4); out.expected[6].resize(8); out.expected[7].resize(size_t(T) * 32);
        std::memcpy(out.expected[1].data(), route->id.data(), route->id.size() * 4);
        std::memcpy(out.expected[2].data(), route->w.data(), route->w.size() * 4);
        std::memcpy(out.expected[3].data(), sorted->cnt.data(), sorted->cnt.size() * 4);
        std::memcpy(out.expected[4].data(), sorted->estart.data(), 257 * 4);
        uint32_t ctrl[2] = {sorted->n_items, sorted->P};
        std::memcpy(out.expected[6].data(), ctrl, 8);
        std::memcpy(out.expected[7].data(), sorted->pair.data(), sorted->pair.size() * 4);
      };
      p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
        const uint32_t* it = reinterpret_cast<const uint32_t*>(got[5].data());
        for (size_t i = 0; i < size_t(sorted->n_items) * 4; ++i)
          if (it[i] != sorted->items[i]) return strf("work item %zu word %zu: got %u, expected %u", i / 4, i % 4, it[i], sorted->items[i]);
        return "";
      };
    } else {
      p.reference = [=](const Blobs&, unsigned, Reference&) {};
      p.validate = [](const Blobs&, const Blobs&, unsigned) -> std::string { return ""; };
    }
    // pairs per expert statistics of this routing (shown with the timing)
    uint32_t mn = ~0u, mx = 0, nz = 0;
    for (uint32_t e = 0; e < 256; ++e) { mn = std::min(mn, sorted->count[e]); mx = std::max(mx, sorted->count[e]); nz += sorted->count[e] > 0; }
    p.note = strf("T=%u %s: %u items (grp %u), pairs/expert min %u max %u mean %.1f, %u experts used", T, label.c_str(), sorted->n_items, grp, mn, mx, double(T) * 8 / 256, nz);
    return p;
  };
}
