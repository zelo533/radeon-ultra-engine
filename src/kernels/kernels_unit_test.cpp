// CPU-only checks of the kernel harness (label unit): helpers, comparison rules, and for every registered kernel that its
// problems are well formed and its CPU reference runs, is deterministic and gives known answers on tiny hand-made inputs.
#include <cmath>
#include <cstdio>
#include <cstring>

#include "kernels/runner.hpp"

using namespace rue;
using namespace rue::kernels;

static int g_bad = 0;
static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_bad;
  }
}

static std::vector<uint8_t> bytes_of(const std::vector<float>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

int main() {
  // ---- helpers ----
  {
    bool all = true;
    for (uint32_t h = 0; h < 65536; ++h) {
      uint16_t hh = static_cast<uint16_t>(h);
      if ((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu)) continue;   // NaN payloads
      if (f32_to_f16(f16_to_f32(hh)) != hh) all = false;
    }
    check(all, "f16 -> f32 -> f16 round trip over all 65536 patterns");
    check(f16_to_f32(0x3C00) == 1.0f && f16_to_f32(0xC000) == -2.0f && f16_to_f32(0x7BFF) == 65504.0f, "f16 known values");
    check(f16_to_f32(0x0001) == std::ldexp(1.0f, -24), "f16 smallest subnormal");
    check(f32_to_f16(1.0f / 3.0f) == 0x3555, "f32_to_f16 rounds to nearest even (1/3)");
    check(f32_to_f16(65520.0f) == 0x7C00 && f32_to_f16(65519.0f) == 0x7BFF, "f32_to_f16 overflow boundary");
    check(f32_to_f16(1e-9f) == 0 && f32_to_f16(-1e-9f) == 0x8000, "f32_to_f16 underflow to signed zero");
    Rng a(5), b(5), c(6);
    check(a.u64() == b.u64() && a.u64() == b.u64() && Rng(5).u64() != c.u64(), "Rng deterministic per seed");
    Params p = Params::parse("rows=512, k=2048");
    (void)p;
  }
  {
    Params p = Params::parse("rows=512,k=0x800");
    check(p.get("rows") == 512 && p.get("k") == 2048 && p.str() == "rows=512,k=2048", "Params::parse");
    ParamFilter f = parse_filter("wg=128|256,lpr=32");
    check(f["wg"].size() == 2 && f["lpr"][0] == 32, "parse_filter");
    bool threw = false;
    try {
      Params::parse("rows");
    } catch (const Error&) {
      threw = true;
    }
    check(threw, "Params::parse rejects a missing '='");
  }
  // ---- comparison rules ----
  {
    Check f32{0, Elem::F32, 1e-3, 1e-3};
    auto r = compare_elements("t", bytes_of({1.0f, 2.0f}), bytes_of({1.0005f, 2.0f}), f32, nullptr);
    check(r.ok, "float within tolerance passes");
    r = compare_elements("t", bytes_of({1.0f, 2.0f}), bytes_of({1.01f, 2.0f}), f32, nullptr);
    check(!r.ok && r.mismatches == 1, "float outside tolerance fails");
    std::vector<double> extra = {0.05, 0.0};
    r = compare_elements("t", bytes_of({1.0f, 2.0f}), bytes_of({1.01f, 2.0f}), f32, &extra);
    check(r.ok, "per-element tolerance widens");
    float nan = std::nanf("");
    r = compare_elements("t", bytes_of({nan}), bytes_of({nan}), f32, nullptr);
    check(r.ok, "NaN equals NaN");
    r = compare_elements("t", bytes_of({nan}), bytes_of({1.0f}), f32, nullptr);
    check(!r.ok, "NaN differs from a number");
    Check u32{0, Elem::U32};
    std::vector<uint8_t> a = {1, 0, 0, 0, 2, 0, 0, 0}, b = {1, 0, 0, 0, 3, 0, 0, 0};
    r = compare_elements("t", a, b, u32, nullptr);
    check(!r.ok && r.mismatches == 1, "integers are exact");
    r = compare_elements("t", a, std::vector<uint8_t>(4, 0), u32, nullptr);
    check(!r.ok, "size mismatch fails");
  }
  // ---- every registered kernel ----
  auto kernels = Registry::instance().all();
  check(kernels.size() >= 4, "at least the four kernels of the first wave are registered");
  for (const KernelDef* k : kernels) {
    const std::string kn = k->name;
    check(!k->doc.empty(), kn + ": has a doc line");
    Params def = k->default_variant();
    for (auto* shapes : {&k->parity_shapes, &k->bench_shapes}) {
      for (const Params& shape : *shapes) {
        check(k->is_valid(def, shape), kn + ": default variant valid for " + shape.str());
        std::vector<uint32_t> vs;   // the valid variants as indices: the variants themselves take gigabytes for the widest kernels
        k->for_each_variant({}, shape, true, [&](const Params&, uint64_t index) { vs.push_back(static_cast<uint32_t>(index)); });
        check(!vs.empty(), kn + ": has valid variants for " + shape.str());
        // parity shapes get the full treatment (bench shapes can be huge): generate + reference on the CPU
        if (shapes != &k->parity_shapes) continue;
        if (vs.empty()) continue;
        std::vector<Params> pick = {def};
        if (vs.size() > 1) pick.push_back(k->variant_at({}, true, vs[vs.size() / 2]));
        pick.push_back(k->variant_at({}, true, vs.back()));
        for (const Params& v : pick) {
          for (const std::string& kind : k->kinds) {
            const std::string tag = kn + " [" + v.str() + "] " + shape.str() + " " + kind;
            Rng r1(99), r2(99);
            Problem p = k->generate(GenCtx{shape, v, kind, r1});
            Problem q = k->generate(GenCtx{shape, v, kind, r2});
            std::string bad = validate_problem(p);
            check(bad.empty(), tag + ": problem valid: " + bad);
            if (!bad.empty()) continue;
            // launches with fake addresses
            std::vector<uint64_t> addr(p.bufs.size());
            for (size_t i = 0; i < addr.size(); ++i) addr[i] = 0x100000000ull + 0x10000000ull * i;
            auto ls = p.launches(addr, 0);
            check(!ls.empty(), tag + ": at least one launch");
            for (auto& l : ls) {
              check(l.push.size() % 4 == 0 && l.push.size() <= 256, tag + ": push constant size");
              check(l.gx > 0 && l.gy > 0 && l.gz > 0, tag + ": group counts > 0");
            }
            // reference: runs, right sizes, deterministic, same on a second generation
            Blobs host(p.bufs.size());
            for (size_t i = 0; i < p.bufs.size(); ++i) {
              host[i].assign(p.bufs[i].bytes, p.bufs[i].role == Role::Output ? 0xCD : 0);
              std::copy(p.bufs[i].init.begin(), p.bufs[i].init.end(), host[i].begin());
            }
            Blobs host2(q.bufs.size());
            for (size_t i = 0; i < q.bufs.size(); ++i) {
              host2[i].assign(q.bufs[i].bytes, q.bufs[i].role == Role::Output ? 0xCD : 0);
              std::copy(q.bufs[i].init.begin(), q.bufs[i].init.end(), host2[i].begin());
            }
            check(host == host2, tag + ": generator deterministic for a fixed seed");
            Reference ref, ref2;
            ref.expected.assign(p.bufs.size(), {});
            ref.tol.assign(p.bufs.size(), {});
            ref2 = ref;
            unsigned calls = std::max(1u, p.parity_calls);
            p.reference(host, calls, ref);
            q.reference(host2, calls, ref2);
            check(ref.expected == ref2.expected, tag + ": reference deterministic");
            for (const Check& c : p.checks) {
              check(ref.expected[c.buffer].size() == p.bufs[c.buffer].bytes, tag + ": reference size of '" + p.bufs[c.buffer].name + "'");
              // a buffer compares equal to itself
              auto cr = compare_elements(p.bufs[c.buffer].name, ref.expected[c.buffer], ref.expected[c.buffer], c, nullptr);
              check(cr.ok, tag + ": reference equals itself");
            }
          }
        }
      }
    }
    // the default variant of every kernel must resolve to a shader that exists
    {
      vk::PipelineDesc d = k->pipeline(def);
      check(kernel_shaders().find(d.shader.c_str()) != nullptr, kn + ": shader '" + d.shader + "' is embedded");
      for (const Axis& a : k->axes)
        if (a.kind == AxisKind::Shader)
          for (int64_t v : a.values) {
            Params pv = def;
            pv.set(a.name, v);
            check(kernel_shaders().find(k->pipeline(pv).shader.c_str()) != nullptr, kn + ": shader variant '" + k->pipeline(pv).shader + "' is embedded");
          }
    }
  }

  // ---- known answers ----
  {
    const KernelDef* k = Registry::instance().find("mv_q8");
    check(k != nullptr, "mv_q8 registered");
    if (k) {
      Rng rng(1);
      Params shape{{"rows", 2}, {"k", 64}, {"nmat", 1}};
      Problem p = k->generate(GenCtx{shape, k->default_variant(), "random", rng});
      // 2 rows x 2 blocks: scale 1.0 (0x3C00), quants 1, xq 2, xd 0.5: every block gives 32 * (1*2) * 0.5 = 32, a row 64
      Blobs host(p.bufs.size());
      for (size_t i = 0; i < p.bufs.size(); ++i) host[i].assign(p.bufs[i].bytes, 0);
      for (int blk = 0; blk < 4; ++blk) {
        uint16_t d = 0x3C00;
        std::memcpy(host[0].data() + blk * 34, &d, 2);
        for (int i = 0; i < 32; ++i) host[0][blk * 34 + 2 + i] = 1;
      }
      for (int i = 0; i < 64; ++i) host[1][i] = 2;
      float half = 0.5f;
      for (int b = 0; b < 2; ++b) std::memcpy(host[2].data() + 4 * b, &half, 4);
      Reference ref;
      ref.expected.assign(p.bufs.size(), {});
      ref.tol.assign(p.bufs.size(), {});
      p.reference(host, 1, ref);
      float y[2];
      std::memcpy(y, ref.expected[3].data(), 8);
      check(y[0] == 64.0f && y[1] == 64.0f, "mv_q8 reference known answer (64, 64)");
    }
    k = Registry::instance().find("mv_f16");
    if (k) {
      Rng rng(1);
      Params shape{{"rows", 2}, {"k", 8}, {"nmat", 2}};
      Problem p = k->generate(GenCtx{shape, k->default_variant(), "random", rng});
      Blobs host(p.bufs.size());
      for (size_t i = 0; i < p.bufs.size(); ++i) host[i].assign(p.bufs[i].bytes, 0);
      uint16_t* w = reinterpret_cast<uint16_t*>(host[0].data());
      for (int i = 0; i < 32; ++i) w[i] = i < 16 ? 0x3C00 : 0x4000;   // matrix 0: ones, matrix 1: twos
      float* x = reinterpret_cast<float*>(host[1].data());
      for (int i = 0; i < 8; ++i) x[i] = 0.5f;
      Reference ref;
      ref.expected.assign(p.bufs.size(), {});
      ref.tol.assign(p.bufs.size(), {});
      p.reference(host, 1, ref);
      float y[4];
      std::memcpy(y, ref.expected[2].data(), 16);
      check(y[0] == 4.0f && y[1] == 4.0f && y[2] == 8.0f && y[3] == 8.0f, "mv_f16 reference known answer (4,4,8,8)");
    }
    k = Registry::instance().find("chain");
    if (k) {
      Rng rng(1);
      Params shape{{"links", 5}};
      Params v = k->default_variant();   // ping-pong
      Problem p = k->generate(GenCtx{shape, v, "random", rng});
      Blobs host(2, std::vector<uint8_t>(256, 0));
      Reference ref;
      ref.expected.assign(2, {});
      ref.tol.assign(2, {});
      p.reference(host, 5, ref);
      uint32_t a, b;
      std::memcpy(&a, ref.expected[0].data(), 4);
      std::memcpy(&b, ref.expected[1].data(), 4);
      check(b == 5 && a == 4, "chain ping-pong reference after 5 links: b = 5, a = 4");
    }
  }

  if (g_bad) {
    std::fprintf(stderr, "%d check(s) failed\n", g_bad);
    return 1;
  }
  std::puts("kernels unit: ok");
  return 0;
}
