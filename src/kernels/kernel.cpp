#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace rue::kernels {

// ---- Params ----------------------------------------------------------------------------------------------------------
bool Params::has(const std::string& name) const {
  for (auto& p : items_)
    if (p.first == name) return true;
  return false;
}

int64_t Params::get(const std::string& name) const {
  for (auto& p : items_)
    if (p.first == name) return p.second;
  fail("parameter '%s' is not set (have: %s)", name.c_str(), str().c_str());
}

int64_t Params::get(const std::string& name, int64_t fallback) const {
  for (auto& p : items_)
    if (p.first == name) return p.second;
  return fallback;
}

Params& Params::set(const std::string& name, int64_t value) {
  for (auto& p : items_)
    if (p.first == name) {
      p.second = value;
      return *this;
    }
  items_.emplace_back(name, value);
  return *this;
}

std::string Params::str() const {
  std::string s;
  for (auto& p : items_) s += (s.empty() ? "" : ",") + p.first + "=" + std::to_string(p.second);
  return s;
}

static int64_t parse_int(const std::string& v, const std::string& what) {
  char* end = nullptr;
  long long x = std::strtoll(v.c_str(), &end, 0);
  if (v.empty() || !end || *end) fail("cannot parse '%s' as an integer in '%s'", v.c_str(), what.c_str());
  return x;
}

static std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i <= s.size()) {
    size_t j = s.find(sep, i);
    if (j == std::string::npos) j = s.size();
    if (j > i) out.push_back(s.substr(i, j - i));
    i = j + 1;
  }
  return out;
}

Params Params::parse(const std::string& text) {
  Params p;
  for (auto& kv : split(text, ',')) {
    size_t eq = kv.find('=');
    if (eq == std::string::npos) fail("expected name=value, got '%s'", kv.c_str());
    p.set(kv.substr(0, eq), parse_int(kv.substr(eq + 1), text));
  }
  return p;
}

ParamFilter parse_filter(const std::string& text) {
  ParamFilter f;
  for (auto& kv : split(text, ',')) {
    size_t eq = kv.find('=');
    if (eq == std::string::npos) fail("expected name=value or name=a|b, got '%s'", kv.c_str());
    std::vector<int64_t> vals;
    for (auto& v : split(kv.substr(eq + 1), '|')) vals.push_back(parse_int(v, text));
    f[kv.substr(0, eq)] = vals;
  }
  return f;
}

// ---- Rng -------------------------------------------------------------------------------------------------------------
static uint64_t splitmix(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

Rng::Rng(uint64_t seed) {
  uint64_t x = seed;
  for (auto& s : s_) s = splitmix(x);
}

uint64_t Rng::u64() {
  uint64_t r = rotl(s_[1] * 5, 7) * 9;
  uint64_t t = s_[1] << 17;
  s_[2] ^= s_[0];
  s_[3] ^= s_[1];
  s_[1] ^= s_[2];
  s_[0] ^= s_[3];
  s_[2] ^= t;
  s_[3] = rotl(s_[3], 45);
  return r;
}

double Rng::normal() {
  double u1 = uniform(), u2 = uniform();
  if (u1 < 1e-300) u1 = 1e-300;
  return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

void Rng::fill(void* p, size_t bytes) {
  uint8_t* d = static_cast<uint8_t*>(p);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    uint64_t v = u64();
    std::memcpy(d + i, &v, 8);
  }
  if (i < bytes) {
    uint64_t v = u64();
    std::memcpy(d + i, &v, bytes - i);
  }
}

// ---- binary16 ---------------------------------------------------------------------------------------------------------
float f16_to_f32(uint16_t h) {
  uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign << 31;
    } else {   // subnormal: normalise
      int e = -1;
      do {
        ++e;
        man <<= 1;
      } while (!(man & 0x400u));
      man &= 0x3FFu;
      bits = (sign << 31) | ((127 - 15 - e) << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = (sign << 31) | 0x7F800000u | (man << 13);
  } else {
    bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

uint16_t f32_to_f16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  uint32_t sign = (b >> 16) & 0x8000u;
  uint32_t abs = b & 0x7FFFFFFFu;
  if (abs > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs >> 13) & 0x3FFu));   // NaN (keep payload bits)
  if (abs >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);                            // overflow / Inf
  if (abs < 0x33000000u) return static_cast<uint16_t>(sign);                                       // rounds to zero
  uint32_t exp = abs >> 23;
  if (exp < 113) {   // subnormal half
    uint32_t man = (abs & 0x7FFFFFu) | 0x800000u;
    uint32_t shift = 126 - exp;   // 14..24
    uint32_t half = man >> shift;
    uint32_t rem = man & ((1u << shift) - 1u), mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = ((exp - 112) << 10) | ((abs >> 13) & 0x3FFu);
  uint32_t rem = abs & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;   // may carry into the exponent (correct)
  return static_cast<uint16_t>(sign | half);
}

size_t elem_size(Elem e) {
  switch (e) {
    case Elem::U8:
    case Elem::I8: return 1;
    case Elem::U16:
    case Elem::F16: return 2;
    default: return 4;
  }
}

// ---- Problem validation -----------------------------------------------------------------------------------------------
std::string validate_problem(const Problem& p) {
  if (p.bufs.empty()) return "no buffers";
  if (!p.launches) return "launches() is not set";
  if (!p.reference) return "reference() is not set";
  if (p.checks.empty() && !p.validate) return "no checks and no validate(): nothing would be compared";
  for (size_t i = 0; i < p.bufs.size(); ++i) {
    const BufferSpec& b = p.bufs[i];
    if (b.bytes == 0) return strf("buffer %zu '%s' has size 0", i, b.name.c_str());
    if (b.init.size() > b.bytes) return strf("buffer %zu '%s': init (%zu bytes) larger than bytes (%zu)", i, b.name.c_str(), b.init.size(), b.bytes);
    if (b.role == Role::Weights && b.init.size() != b.bytes) return strf("weights buffer %zu '%s': init must give exactly bytes", i, b.name.c_str());
  }
  for (auto& c : p.checks) {
    if (c.buffer >= p.bufs.size()) return "check refers to a buffer that does not exist";
    if (p.bufs[c.buffer].role != Role::Output) return strf("check on buffer '%s' which is not an Output", p.bufs[c.buffer].name.c_str());
    if (p.bufs[c.buffer].bytes % elem_size(c.elem)) return strf("buffer '%s': size not a multiple of its element size", p.bufs[c.buffer].name.c_str());
  }
  return {};
}

// ---- KernelDef ---------------------------------------------------------------------------------------------------------
static void add_axis(KernelDef& k, Axis a) {
  if (a.values.empty()) fail("kernel '%s': axis '%s' has no values", k.name.c_str(), a.name.c_str());
  if (std::find(a.values.begin(), a.values.end(), a.def) == a.values.end()) fail("kernel '%s': default of axis '%s' is not among its values", k.name.c_str(), a.name.c_str());
  for (auto& x : k.axes)
    if (x.name == a.name) fail("kernel '%s': axis '%s' declared twice", k.name.c_str(), a.name.c_str());
  k.axes.push_back(std::move(a));
}

KernelDef& KernelDef::spec_axis(const std::string& axis, int spec_id, std::vector<int64_t> values, int64_t def) {
  add_axis(*this, Axis{axis, AxisKind::Spec, spec_id, std::move(values), def});
  return *this;
}
KernelDef& KernelDef::subgroup_axis(const std::string& axis, std::vector<int64_t> values, int64_t def) {
  add_axis(*this, Axis{axis, AxisKind::Subgroup, -1, std::move(values), def});
  return *this;
}
KernelDef& KernelDef::shader_axis(const std::string& axis, std::vector<int64_t> values, int64_t def) {
  add_axis(*this, Axis{axis, AxisKind::Shader, -1, std::move(values), def});
  return *this;
}
KernelDef& KernelDef::info_axis(const std::string& axis, std::vector<int64_t> values, int64_t def) {
  add_axis(*this, Axis{axis, AxisKind::Info, -1, std::move(values), def});
  return *this;
}

Params KernelDef::default_variant() const {
  Params p;
  for (auto& a : axes) p.set(a.name, a.def);
  return p;
}

std::vector<std::vector<int64_t>> KernelDef::axis_values(const ParamFilter& filter, bool unspecified_all) const {
  for (auto& f : filter) {
    bool known = false;
    for (auto& a : axes) known |= a.name == f.first;
    if (!known) {
      std::string have;
      for (auto& a : axes) have += (have.empty() ? "" : ", ") + a.name;
      fail("kernel '%s' has no variant axis '%s' (axes: %s)", name.c_str(), f.first.c_str(), have.empty() ? "none" : have.c_str());
    }
  }
  std::vector<std::vector<int64_t>> out;
  for (auto& a : axes) {
    std::vector<int64_t> vals;
    auto it = filter.find(a.name);
    if (it != filter.end()) {
      for (int64_t v : it->second)
        if (std::find(a.values.begin(), a.values.end(), v) != a.values.end()) vals.push_back(v);
        else fail("kernel '%s': axis '%s' has no value %lld", name.c_str(), a.name.c_str(), static_cast<long long>(v));
    } else if (unspecified_all) {
      vals = a.values;
      // The column counts between the sampled ones (9..11, 13..15) are for the per-width row-exactness runs of the wide windows: they are in the axis, but a sweep that does not name
      // the axis leaves them out (it would multiply every sweep by six); `--variant cols=11` selects them.
      if (a.name == "cols")
        vals.erase(std::remove_if(vals.begin(), vals.end(), [](int64_t v) { return v == 9 || v == 10 || v == 11 || v == 13 || v == 14 || v == 15; }), vals.end());
    } else {
      vals = {a.def};
    }
    out.push_back(std::move(vals));
  }
  return out;
}

void KernelDef::for_each_variant(const ParamFilter& filter, const Params& shape, bool unspecified_all, const std::function<void(const Params&, uint64_t)>& fn) const {
  const std::vector<std::vector<int64_t>> vals = axis_values(filter, unspecified_all);
  Params v;
  for (size_t a = 0; a < axes.size(); ++a) {
    if (vals[a].empty()) return;
    v.set(axes[a].name, vals[a][0]);
  }
  std::vector<size_t> at(axes.size(), 0);
  for (uint64_t index = 0;; ++index) {
    if (is_valid(v, shape)) fn(v, index);
    size_t a = axes.size();   // the last axis runs fastest
    while (a > 0) {
      --a;
      if (++at[a] < vals[a].size()) {
        v.set(axes[a].name, vals[a][at[a]]);
        break;
      }
      at[a] = 0;
      v.set(axes[a].name, vals[a][0]);
      if (a == 0) return;
    }
    if (axes.empty()) return;
  }
}

Params KernelDef::variant_at(const ParamFilter& filter, bool unspecified_all, uint64_t index) const {
  const std::vector<std::vector<int64_t>> vals = axis_values(filter, unspecified_all);
  std::vector<int64_t> pick(axes.size());
  for (size_t a = axes.size(); a-- > 0;) {
    pick[a] = vals[a][index % vals[a].size()];
    index /= vals[a].size();
  }
  Params v;
  for (size_t a = 0; a < axes.size(); ++a) v.set(axes[a].name, pick[a]);
  return v;
}

size_t KernelDef::count_variants(const ParamFilter& filter, const Params& shape, bool unspecified_all) const {
  size_t n = 0;
  for_each_variant(filter, shape, unspecified_all, [&](const Params&, uint64_t) { ++n; });
  return n;
}

std::vector<Params> KernelDef::variants(const ParamFilter& filter, const Params& shape, bool unspecified_all) const {
  std::vector<Params> ok;
  for_each_variant(filter, shape, unspecified_all, [&](const Params& v, uint64_t) { ok.push_back(v); });
  return ok;
}

vk::PipelineDesc KernelDef::pipeline(const Params& variant) const {
  vk::PipelineDesc d;
  d.shader = shader.empty() ? name : shader;
  d.subgroup = 32;
  d.full_subgroups = full_subgroups;
  for (auto& a : axes) {
    int64_t v = variant.get(a.name, a.def);
    switch (a.kind) {
      case AxisKind::Spec: d.spec.set(static_cast<uint32_t>(a.spec_id), static_cast<uint32_t>(v)); break;
      case AxisKind::Subgroup: d.subgroup = static_cast<uint32_t>(v); break;
      case AxisKind::Shader: d.shader += "_" + a.name + std::to_string(v); break;
      case AxisKind::Info: break;
    }
  }
  return d;
}

Params KernelDef::complete_shape(const Params& partial) const {
  Params out = partial;
  const Params* base = !bench_shapes.empty() ? &bench_shapes.front() : (!parity_shapes.empty() ? &parity_shapes.front() : nullptr);
  if (base)
    for (auto& kv : base->items())
      if (!out.has(kv.first)) out.set(kv.first, kv.second);
  return out;
}

// ---- Registry ----------------------------------------------------------------------------------------------------------
Registry& Registry::instance() {
  static Registry r;
  return r;
}

void Registry::add(KernelDef def) {
  if (defs_.count(def.name)) fail("kernel '%s' is registered twice", def.name.c_str());
  std::string n = def.name;
  defs_.emplace(n, std::move(def));
}

const KernelDef* Registry::find(const std::string& name) const {
  auto it = defs_.find(name);
  return it == defs_.end() ? nullptr : &it->second;
}

std::vector<const KernelDef*> Registry::all() const {
  std::vector<const KernelDef*> v;
  for (auto& d : defs_) v.push_back(&d.second);
  return v;
}

Registrar::Registrar(const char* name, void (*define)(KernelDef&)) {
  KernelDef k;
  k.name = name;
  k.shader = name;
  define(k);
  if (!k.generate) fail("kernel '%s': generate is not set", name);
  // A kernel that works on real model data gives its shapes only when RUE_MODEL names a file; without one it is not registered
  // (otherwise the unit tests would abort at start-up on a machine that has no model file).
  if ((k.parity_shapes.empty() || k.bench_shapes.empty()) && !have_model()) return;
  if (k.parity_shapes.empty() || k.bench_shapes.empty()) fail("kernel '%s': give at least one parity shape and one bench shape", name);
  Registry::instance().add(std::move(k));
}

}  // namespace rue::kernels
