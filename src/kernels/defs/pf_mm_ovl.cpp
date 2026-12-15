// pf_mm_ovl: matrix-instruction / VALU overlap microbenchmark (glsl/pf_mm_ovl.comp). The "result" is only the time:
// us per call for GROUPS workgroups x 256 threads x ITERS iterations of 16 WMMA 16x16x16 (+ NV VALU ops). Checks nothing but "no crash".
#include "kernels/kernel.hpp"
using namespace rue;
using namespace rue::kernels;
namespace {
struct PC { uint64_t out, src; uint32_t iters, seed; };
}
static void def_ovl(KernelDef& k, bool f16) {
  k.doc = f16 ? "WMMA (f16 x f16 -> f32) vs VALU overlap microbenchmark (time only)" : "WMMA (int8 -> int32) vs VALU overlap microbenchmark (time only): 16 WMMA per iteration plus NV fma ops (shader variant axis nv)";
  k.shader = f16 ? "pf_mm_ovlh" : "pf_mm_ovl";
  if (f16) k.shader_axis("nv", {0, 16, 32, 64, 128}, 0); else k.shader_axis("nv", {0, 8, 16, 32, 64, 128}, 0);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random"};
  k.parity_shapes = {Params{{"groups", 64}, {"iters", 16}}};
  k.bench_shapes = {Params{{"groups", 2016}, {"iters", 2048}}};
  k.generate = [](const GenCtx& c) {
    Problem p;
    BufferSpec o;
    o.name = "out"; o.role = Role::Output; o.bytes = 16;
    p.bufs.push_back(o);
    BufferSpec s;
    s.name = "src"; s.role = Role::Input; s.bytes = 16;
    p.bufs.push_back(s);
    const uint32_t groups = c.shape.u32("groups"), iters = c.shape.u32("iters");
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], a[1], iters, 7}, groups)}; };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    p.validate = [](const Blobs&, const Blobs&, unsigned) -> std::string { return ""; };
    p.note = strf("%u groups x 256 threads x %u iterations x 16 WMMA", groups, iters);
    return p;
  };
}
RUE_KERNEL(pf_mm_ovl) { def_ovl(k, false); }
RUE_KERNEL(pf_mm_ovlh) { def_ovl(k, true); }
