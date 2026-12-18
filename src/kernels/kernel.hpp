// Radeon Ultra Engine, kernels: the registry every GPU kernel is declared in, and the test/benchmark harness types.
// Workflow for adding a kernel: src/kernels/README.md (one GLSL file, one small .cpp, one CPU reference).
//
// A kernel is described by a KernelDef: its name, the GLSL shader it runs, its variant axes (specialization constants,
// required subgroup size, compile-time shader variants), and a generator that builds a Problem for a given shape,
// variant and data kind. A Problem is plain data plus two callbacks: how to launch the kernel on given buffer addresses
// and what the CPU reference says the outputs must be. The harness (kernels/runner.hpp, rue-kbench) does everything else:
// allocation, uploads, pipelines, recording, parity comparison, cold-pool timing.
#pragma once

#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/common.hpp"
#include "vk/pipeline.hpp"
#include "vk/shader_blob.hpp"

namespace rue::kernels {

// The embedded SPIR-V of every shader under src/kernels/glsl (generated at build time).
vk::ShaderSet kernel_shaders();

// ---- named integer parameters: used for shapes (rows, k, ...) and for variants (wg, lpr, ...) -----------------------
class Params {
 public:
  Params() = default;
  Params(std::initializer_list<std::pair<std::string, int64_t>> kv) {
    for (auto& p : kv) set(p.first, p.second);
  }
  bool has(const std::string& name) const;
  int64_t get(const std::string& name) const;                        // throws rue::Error when absent
  int64_t get(const std::string& name, int64_t fallback) const;
  uint32_t u32(const std::string& name) const { return static_cast<uint32_t>(get(name)); }
  Params& set(const std::string& name, int64_t value);               // keeps insertion order
  const std::vector<std::pair<std::string, int64_t>>& items() const { return items_; }
  bool empty() const { return items_.empty(); }
  std::string str() const;                                           // "rows=512,k=2048"
  bool operator==(const Params& o) const { return items_ == o.items_; }
  // Parses "a=1,b=2" (values: integers, or 0x.. hex; with allow_lists "a=1|2|4" yields several values: see parse_filter).
  static Params parse(const std::string& text);

 private:
  std::vector<std::pair<std::string, int64_t>> items_;
};

// "wg=128|256,lpr=32": for each axis a set of accepted values (used by --variant).
using ParamFilter = std::map<std::string, std::vector<int64_t>>;
ParamFilter parse_filter(const std::string& text);

// ---- deterministic random numbers (xoshiro256**) -----------------------------------------------------------------
class Rng {
 public:
  explicit Rng(uint64_t seed = 1);
  uint64_t u64();
  uint32_t u32() { return static_cast<uint32_t>(u64() >> 32); }
  uint32_t below(uint32_t n) { return n ? static_cast<uint32_t>((static_cast<uint64_t>(u32()) * n) >> 32) : 0; }
  int range(int lo, int hi) { return lo + static_cast<int>(below(static_cast<uint32_t>(hi - lo + 1))); }   // inclusive
  double uniform() { return static_cast<double>(u64() >> 11) * (1.0 / 9007199254740992.0); }              // [0, 1)
  double uniform(double lo, double hi) { return lo + (hi - lo) * uniform(); }
  double normal();                                                                                       // N(0, 1)
  void fill(void* p, size_t bytes);                                                                      // random bytes

 private:
  uint64_t s_[4];
};

// IEEE binary16 <-> binary32 (round to nearest even; NaN and Inf preserved) for CPU references.
uint16_t f32_to_f16(float f);
float f16_to_f32(uint16_t h);

// ---- one concrete problem instance -----------------------------------------------------------------------------
enum class Role {
  Weights,   // read-only, streamed from VRAM; replicated into a "cold pool" of copies when benchmarking
  Input,     // read by the kernel (and possibly modified: in-place kernels), initialised from `init`
  Output,    // written by the kernel; poisoned (0xCD) before the run, compared with the reference afterwards
};

enum class Elem { U8, I8, U16, F16, U32, I32, F32 };
size_t elem_size(Elem e);

struct BufferSpec {
  std::string name;
  Role role = Role::Input;
  size_t bytes = 0;                // size of the buffer's useful part (a 256-byte guard follows it on the device)
  std::vector<uint8_t> init;       // initial contents (at most `bytes`); Weights must give exactly `bytes`; empty = zeros (Output: poison)
};

// One dispatch: push-constant bytes (multiple of 4, at most 256, std430 layout of the shader's block) and group counts.
struct Launch {
  std::vector<uint8_t> push;
  uint32_t gx = 1, gy = 1, gz = 1;
  template <class PC>
  static Launch make(const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    static_assert(std::is_trivially_copyable_v<PC> && sizeof(PC) <= 256 && sizeof(PC) % 4 == 0, "push block: trivially copyable, multiple of 4, <= 256 bytes");
    Launch l;
    l.push.resize(sizeof(PC));
    std::memcpy(l.push.data(), &pc, sizeof(PC));
    l.gx = gx;
    l.gy = gy;
    l.gz = gz;
    return l;
  }
};

// What to compare after a run. `abs_tol`/`rel_tol` for floating-point elements: |got - expected| <= abs_tol + rel_tol * |expected|
// + the optional per-element tolerance the reference supplies. Integer elements are exact unless abs_tol > 0.
struct Check {
  size_t buffer = 0;      // index into Problem::bufs (must be an Output)
  Elem elem = Elem::F32;
  double abs_tol = 0, rel_tol = 0;
};

using Blobs = std::vector<std::vector<uint8_t>>;   // one byte vector per buffer, index = Problem::bufs index

struct Reference {
  Blobs expected;                           // sized by the harness (one entry per buffer); fill the Output buffers
  std::vector<std::vector<double>> tol;     // optional: tol[buffer][element] extra absolute tolerance (e.g. 2e-5 * sum |terms|)
};

struct Problem {
  std::vector<BufferSpec> bufs;
  // The launches of ONE call of the kernel. `addr[i]` is the device address of buffer i (for Weights: of the copy that
  // this call uses). `call` is the 0-based index of the call in the chain.
  std::function<std::vector<Launch>(const std::vector<uint64_t>& addr, unsigned call)> launches;
  // CPU reference. `host[i]` = the initial bytes of buffer i (zero padded to bytes). `calls` = how many times the kernel
  // runs in sequence on the same buffers (1 for the usual idempotent kernels; N for a dependent chain).
  std::function<void(const Blobs& host, unsigned calls, Reference& out)> reference;
  std::vector<Check> checks;
  // Optional custom validator for outputs that cannot be compared element by element with one expected value
  // (for example act32 produced on the GPU: several encodings are valid at a rounding tie). `got[i]` holds the bytes
  // read back from buffer i for every Output buffer (empty for the others). Return "" when the output is acceptable,
  // else a message naming the first problem. Runs after `checks`; a problem may have checks, a validator, or both.
  std::function<std::string(const Blobs& host, const Blobs& got, unsigned calls)> validate;
  uint64_t weight_bytes = 0;            // bytes of weights one call streams (for GB/s); 0 = report time only
  bool barrier_between_launches = false;   // true when the launches of one call depend on each other
  unsigned parity_calls = 1;            // calls in a parity run (> 1 for kernels whose result depends on the call count)
  std::string note;                     // shown next to results
};

// Returns an empty string when the problem is well-formed, else a description of what is wrong (used by rue-kbench
// before touching the GPU, and by the CPU-only unit test).
std::string validate_problem(const Problem& p);

// ---- the kernel definition ----------------------------------------------------------------------------------------
enum class AxisKind {
  Spec,       // a specialization constant (spec_id) of the shader
  Subgroup,   // the required subgroup size (32 or 64)
  Shader,     // chooses between compile-time variants: shader name becomes <shader>_<axis><value> (see rue:variant in the GLSL)
  Info,       // only visible to the generator (data layout choices and the like)
};

struct Axis {
  std::string name;
  AxisKind kind = AxisKind::Info;
  int spec_id = -1;
  std::vector<int64_t> values;
  int64_t def = 0;
};

struct GenCtx {
  const Params& shape;
  const Params& variant;
  const std::string& kind;   // "random", "adversarial", ... (KernelDef::kinds)
  Rng& rng;
};

struct KernelDef {
  std::string name;      // registry name, also the default shader name
  std::string shader;    // GLSL file stem (default: name)
  std::string doc;       // one line for `rue-kbench list`
  std::vector<Axis> axes;
  bool full_subgroups = true;   // pipelines require full subgroups (workgroup size a multiple of the subgroup size)
  std::vector<std::string> kinds = {"random", "adversarial"};
  std::vector<Params> parity_shapes;   // small, awkward sizes (odd row counts, one-group cases, ...)
  std::vector<Params> bench_shapes;    // production-like sizes
  // Is this variant usable for this shape? (default: always)
  std::function<bool(const Params& variant, const Params& shape)> valid;
  std::function<Problem(const GenCtx&)> generate;

  KernelDef& spec_axis(const std::string& axis, int spec_id, std::vector<int64_t> values, int64_t def);
  KernelDef& subgroup_axis(const std::string& axis, std::vector<int64_t> values, int64_t def);
  KernelDef& shader_axis(const std::string& axis, std::vector<int64_t> values, int64_t def);
  KernelDef& info_axis(const std::string& axis, std::vector<int64_t> values, int64_t def);

  Params default_variant() const;
  // Every combination of axis values accepted by `filter` (axes the filter does not mention: all values when
  // `unspecified_all`, else the default only) that is valid for `shape`.
  std::vector<Params> variants(const ParamFilter& filter, const Params& shape, bool unspecified_all) const;
  // The same variants in the same order without building the list: the product of the axes runs to tens of millions of combinations
  // for the widest kernels, and a list of them takes tens of gigabytes. `fn` gets the variant (valid only during the call) and its
  // index in the product, which variant_at turns back into the variant.
  void for_each_variant(const ParamFilter& filter, const Params& shape, bool unspecified_all, const std::function<void(const Params&, uint64_t)>& fn) const;
  Params variant_at(const ParamFilter& filter, bool unspecified_all, uint64_t index) const;
  size_t count_variants(const ParamFilter& filter, const Params& shape, bool unspecified_all) const;
  vk::PipelineDesc pipeline(const Params& variant) const;
  bool is_valid(const Params& variant, const Params& shape) const { return !valid || valid(variant, shape); }
  // `shape` filled up with the defaults of the first bench shape (or parity shape) for keys it does not mention.
  Params complete_shape(const Params& partial) const;

 private:
  std::vector<std::vector<int64_t>> axis_values(const ParamFilter& filter, bool unspecified_all) const;   // per axis, in axis order
};

class Registry {
 public:
  static Registry& instance();
  void add(KernelDef def);
  const KernelDef* find(const std::string& name) const;
  std::vector<const KernelDef*> all() const;   // sorted by name

 private:
  std::map<std::string, KernelDef> defs_;
};

struct Registrar {
  Registrar(const char* name, void (*define)(KernelDef&));
};

}  // namespace rue::kernels

// Declares and registers a kernel. Usage:   RUE_KERNEL(my_kernel) { k.doc = "..."; k.spec_axis(...); k.generate = ...; }
// The body gets the KernelDef as `k` (name and shader are preset to the identifier).
#define RUE_KERNEL(ident)                                                        \
  static void rue_kernel_def_##ident(::rue::kernels::KernelDef& k);              \
  static ::rue::kernels::Registrar rue_kernel_reg_##ident(#ident, rue_kernel_def_##ident); \
  static void rue_kernel_def_##ident(::rue::kernels::KernelDef& k)
