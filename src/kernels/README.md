# src/kernels: GLSL kernels, their registry, and the parity/benchmark harness

Adding a kernel takes **one GLSL file, one small C++ file and a CPU reference**. Nothing else is edited: not CMake, not a list.

```
src/kernels/glsl/<name>.comp      the shader (compiled to SPIR-V at build time, embedded in the binary)
src/kernels/defs/<name>.cpp       registration: variants, shapes, data generator, launch, CPU reference
```

Both directories are globbed at every build (`CONFIGURE_DEPENDS`), so a new file is picked up by the next `tools/box build`.
A changed shader, and any file it `#include`s, rebuilds just that shader (glslc writes a depfile).

## The workflow, with a worked example

The example below is real and tested: `glsl/example_scale.comp` + `defs/example_scale.cpp` (y = alpha * x). Copy them.

**1. The shader.** Buffers are never bound: the kernel gets 64-bit device addresses in the push-constant block (at most 256
bytes, std430 layout) and reads and writes through `buffer_reference` types from `rue_bda.glsl` (`RoF32` read-only floats, `RwF32`
read-write floats, `RoU32`, `RoV4` for 128-bit loads, ... see `src/vk/glsl/include/rue_bda.glsl`). Variants are
specialization constants (`constant_id`), selected at pipeline creation; the subgroup size (32 = wave32, the default, or 64) is
chosen per pipeline by the harness, not by the shader.

```glsl
#version 450
#extension GL_GOOGLE_include_directive : require
#include "rue_bda.glsl"
layout(local_size_x_id = 0) in;                 // spec constant 0: workgroup size
layout(constant_id = 1) const uint PER = 1;     // spec constant 1: elements per thread
layout(push_constant, std430) uniform PC {
    RoF32 x;  RwF32 y;                          // 8-byte members first: the C++ mirror struct has no padding
    uint n;   float alpha;
} pc;
void main() {
    uint base = gl_GlobalInvocationID.x * PER;
    for (uint i = 0; i < PER; i++) { uint j = base + i; if (j < pc.n) pc.y.v[j] = pc.x.v[j] * pc.alpha; }
}
```

**2. The registration.** `RUE_KERNEL(name)` registers a kernel whose shader is `glsl/name.comp` (override with `k.shader`).
You declare the variant axes, a few small awkward shapes for parity and the production shapes for bench, and a generator that
builds a `Problem`: the buffers (with their data), how to launch on given addresses, and the CPU reference.

```cpp
struct PC { uint64_t x, y; uint32_t n; float alpha; };      // mirrors the shader's block

RUE_KERNEL(example_scale) {
  k.doc = "y = alpha * x for n floats";
  k.spec_axis("wg", 0, {64, 128, 256}, 256);                // axis name, constant_id, values, default
  k.spec_axis("per", 1, {1, 2, 4}, 1);
  k.subgroup_axis("wave", {32, 64}, 32);                    // required subgroup size
  k.valid = [](const Params& v, const Params&) { return v.get("wg") % v.get("wave") == 0; };   // skip impossible combinations
  k.parity_shapes = {Params{{"n", 1}}, Params{{"n", 1000}}, Params{{"n", 65537}}};              // small and awkward
  k.bench_shapes  = {Params{{"n", 64 << 20}}};                                                  // production-like
  k.generate = [](const GenCtx& c) {                        // c.shape, c.variant, c.kind ("random"/"adversarial"), c.rng
    Problem p;
    p.bufs.push_back(BufferSpec{"x", Role::Weights, n * 4, /*init*/ ...});   // Weights: replicated into a cold pool for bench
    p.bufs.push_back(BufferSpec{"y", Role::Output,  n * 4, {}});             // Output: poisoned first, guard bytes behind it
    p.checks = {Check{1, Elem::F32, /*abs*/ 0.0, /*rel*/ 1e-6}};             // compare buffer 1 as floats
    p.weight_bytes = n * 4;                                                  // bytes one call streams: bench prints GB/s
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {             // a[i] = device address of buffer i
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], n, alpha}, groups)}; };
    p.reference = [=](const Blobs& host, unsigned calls, Reference& out) {   // CPU oracle: fill out.expected[1]
      ... };
    return p;
  };
}
```

**3. Build and run** (GPU only through `tools/box gpu`, see docs/DEV.md):

```
BOX_CMAKE_ARGS='-DRUE_COMPONENTS=common,vk,kernels' tools/box build KEY
tools/box run KEY -- 'cd $RUE_BUILD && ctest -L unit'                 # CPU only: problems well formed, reference deterministic
tools/box gpu KEY -n par -- '$RUE_BUILD/src/kernels/rue-kbench parity example_scale'
tools/box gpu KEY -n ben -- '$RUE_BUILD/src/kernels/rue-kbench bench example_scale --sweep'
```

A problem may also set `p.validate = [](const Blobs& host, const Blobs& got, unsigned calls) -> std::string`: a custom
check of the read-back outputs for results that have more than one acceptable value (return "" when fine, else a message).
`support/act32.hpp` (`act32_valid`) is the usual companion: a kernel that writes activations in the act32 format is
validated with it instead of a byte comparison.

## What the harness does for you

* **parity NAME [--variant SPEC] [--shape SPEC] [--kind K]**: for every variant valid for the shape (all of them unless
  filtered), every parity shape and every data kind: generate, upload, run on the GPU, read back, compare with your reference.
  Integers are exact; floats use `abs_tol + rel_tol*|expected| + reference.tol[buffer][i]` (the reference may supply a per-element
  tolerance, e.g. `2e-5 * sum of |terms|` for dot products). NaN must match NaN, infinities must be equal. Every Output buffer
  has a 256-byte poisoned guard behind it: a kernel that writes out of bounds fails. Exit code 1 on any failure.
* **bench NAME [--variant SPEC] [--shape SPEC] [--sweep]**: all `Weights` buffers are replicated into a pool of `--pool-mib`
  (default 2048 MiB, 20x the 80 MB infinity cache) and consecutive calls cycle through the copies, so every call reads cold
  VRAM. `reps` calls are recorded into ONE command buffer with the narrowest compute barrier between them (decode-like dependent
  steps; `--no-barrier` to drop it), timed with GPU timestamps; the median of `--runs` (7) submissions is reported per call, with
  min..max and GB/s when `weight_bytes` is declared. A warm-up (`--warm-ms`) keeps the clocks up. After timing, the chain is
  run once more on fresh data and compared with the reference (`verified`), unless `--no-verify`.
  `--sweep` times every valid variant (each one first passes parity on the kernel's parity shapes) and prints the best `--top`.
  `--json` prints one JSON object per measurement on stdout (human text goes to stderr). `--mem local` allocates the pool in plain
  VRAM instead of BAR-mapped VRAM (measured: no difference).
* **SPEC** syntax: `name=value,name=a|b` (`--variant wg=128,lpr=16|32`; `--shape rows=512,k=2048`). Missing shape keys are taken
  from the kernel's first bench shape; missing variant axes are the default (bench) or all values (parity, sweep).
* **list [--json]** shows every kernel with its axes, defaults, shapes and the number of valid variants.

## Variants

| declare | meaning |
|---|---|
| `k.spec_axis(name, constant_id, values, default)` | a specialization constant of the shader |
| `k.subgroup_axis(name, values, default)` | required subgroup size (32 or 64), with REQUIRE_FULL_SUBGROUPS (so `local_size_x` must be a multiple) |
| `k.shader_axis(name, values, default)` | compile-time variants: the shader name becomes `<shader>_<name><value>` |
| `k.info_axis(name, values, default)` | no effect on the pipeline; read by your generator (data layout choices) |
| `k.valid = [](variant, shape) -> bool` | which combinations exist |

Compile-time (`-D`) variants live in the GLSL file itself, one comment line each, and the harness selects them with `shader_axis`
(`glsl/stream_read.comp` is the example: `stream_read_vec1/2/4`):

```glsl
// rue:variant stream_read_vec1 VEC=1
// rue:variant stream_read_vec2 VEC=2
// rue:base        (optional: also build the file without defines under its own stem)
```

A file with `rue:variant` lines is built only as those variants unless it also has `rue:base`. Prefer specialization constants:
they cost no extra SPIR-V and no CMake reconfigure.

## Rules that cost bandwidth when ignored

* **Do not index a reference with a runtime uint in a loop** (`pc.w.v[o + j]`): the compiler sign-extends and shifts to 64 bits per
  load and cannot merge neighbouring loads (measured: 17 separate dword loads instead of 4 x 128-bit, -2.4 % on the Q8_0
  mat-vec). Form one pointer with `RUE_PTR(RefType, base, byte_offset)` and read constant indices from it. See `glsl/mv_q8.comp`.
* Every sub-allocation is 256-byte aligned: `RoV4`/`RoF4` loads at 16-byte multiples are legal.
* A dependent dispatch costs about 0.5 us (`rue-kbench bench chain`): fuse small kernels, put independent work in one dispatch
  (the `nmat` shape of `mv_q8` runs 8 matrices in one dispatch, 735 vs 456 GB/s for one at a time).
* Bound every loop: a hung shader resets the driver and can take down the desktop on the same card.
* Mirror the push-constant block in C++ with a plain struct (8-byte members first), `static_assert`ed by `Launch::make`.

## Layout of the component

```
kernel.hpp/.cpp      Params, Rng, f16 helpers, Problem/KernelDef/Registry, RUE_KERNEL
runner.hpp/.cpp      Runner::parity and Runner::bench (allocation, recording, comparison, cold pool, timing)
kbench_main.cpp      rue-kbench
kernels.hpp          include this from the engine to get kernel_shaders() (the embedded SPIR-V table)
glsl/, defs/         one .comp and one .cpp per kernel; glsl/include/ for shared GLSL (rue_q8.glsl); rue_bda.glsl is in src/vk/glsl/include
kernels_unit_test.cpp   CPU-only tests (label unit); GPU tests are CTest entries running rue-kbench (label gpu)
```

Registered so far: `stream_read` (bandwidth roofline), `mv_q8` (Q8_0 mat-vec), `mv_f16` (fp16 mat-vec), `chain` (dependent-dispatch cost),
`example_scale` (the example above; delete it when you have your own).
