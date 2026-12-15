#include "gguf/gguf.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace rue::gguf {

namespace {

struct TypeRow {
  Type type;
  const char* name;
  uint32_t block_elems;
  uint32_t block_bytes;   // sizeof(block_*) in ggml-common.h (static_assert'ed there)
};

// One row per ggml type that can appear in a GGUF file.
constexpr TypeRow kTypes[] = {
    {Type::F32, "F32", 1, 4},         {Type::F16, "F16", 1, 2},       {Type::Q4_0, "Q4_0", 32, 18},
    {Type::Q4_1, "Q4_1", 32, 20},     {Type::Q5_0, "Q5_0", 32, 22},   {Type::Q5_1, "Q5_1", 32, 24},
    {Type::Q8_0, "Q8_0", 32, 34},     {Type::Q8_1, "Q8_1", 32, 36},   {Type::Q2_K, "Q2_K", 256, 84},
    {Type::Q3_K, "Q3_K", 256, 110},   {Type::Q4_K, "Q4_K", 256, 144}, {Type::Q5_K, "Q5_K", 256, 176},
    {Type::Q6_K, "Q6_K", 256, 210},   {Type::Q8_K, "Q8_K", 256, 292}, {Type::IQ2_XXS, "IQ2_XXS", 256, 66},
    {Type::IQ2_XS, "IQ2_XS", 256, 74}, {Type::IQ3_XXS, "IQ3_XXS", 256, 98}, {Type::IQ1_S, "IQ1_S", 256, 50},
    {Type::IQ4_NL, "IQ4_NL", 32, 18}, {Type::IQ3_S, "IQ3_S", 256, 110}, {Type::IQ2_S, "IQ2_S", 256, 82},
    {Type::IQ4_XS, "IQ4_XS", 256, 136}, {Type::I8, "I8", 1, 1},      {Type::I16, "I16", 1, 2},
    {Type::I32, "I32", 1, 4},         {Type::I64, "I64", 1, 8},       {Type::F64, "F64", 1, 8},
    {Type::IQ1_M, "IQ1_M", 256, 56},  {Type::BF16, "BF16", 1, 2},     {Type::TQ1_0, "TQ1_0", 256, 54},
    {Type::TQ2_0, "TQ2_0", 256, 66},  {Type::MXFP4, "MXFP4", 32, 17}, {Type::NVFP4, "NVFP4", 64, 36},
    {Type::Q1_0, "Q1_0", 128, 18},    {Type::Q2_0, "Q2_0", 64, 18},   {Type::F8_E4M3, "F8_E4M3", 1, 1},
};

const TypeRow* type_row(uint32_t raw) {
  for (const TypeRow& r : kTypes)
    if (static_cast<uint32_t>(r.type) == raw) return &r;
  return nullptr;
}

constexpr const char* kMetaNames[] = {"UINT8", "INT8", "UINT16", "INT16", "UINT32", "INT32", "FLOAT32",
                                      "BOOL",  "STRING", "ARRAY", "UINT64", "INT64", "FLOAT64"};

// Byte size of a fixed-size metadata scalar; 0 for String and Array.
uint64_t scalar_size(MetaType t) {
  switch (t) {
    case MetaType::U8: case MetaType::I8: case MetaType::Bool: return 1;
    case MetaType::U16: case MetaType::I16: return 2;
    case MetaType::U32: case MetaType::I32: case MetaType::F32: return 4;
    case MetaType::U64: case MetaType::I64: case MetaType::F64: return 8;
    default: return 0;
  }
}

bool is_int_type(MetaType t) {
  switch (t) {
    case MetaType::U8: case MetaType::I8: case MetaType::U16: case MetaType::I16: case MetaType::U32:
    case MetaType::I32: case MetaType::U64: case MetaType::I64: return true;
    default: return false;
  }
}

// Little-endian load of an unaligned scalar.
template <class T>
T load(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof(T));
  return v;
}

// Bounds-checked sequential reader over [0, size).
struct Cursor {
  const uint8_t* base;
  uint64_t size;
  uint64_t pos = 0;
  const std::string& path;

  uint64_t remaining() const { return size - pos; }

  [[noreturn]] void bad(const char* what) const {
    fail("%s: corrupt GGUF file: %s (at byte %llu of %llu)", path.c_str(), what, (unsigned long long)pos,
         (unsigned long long)size);
  }
  void need(uint64_t n, const char* what) const {
    if (n > remaining()) bad(what);
  }
  template <class T>
  T read(const char* what) {
    need(sizeof(T), what);
    T v = load<T>(base + pos);
    pos += sizeof(T);
    return v;
  }
  // GGUF string: u64 length + bytes. Returns the byte range.
  std::string_view read_string(const char* what) {
    uint64_t n = read<uint64_t>(what);
    need(n, what);
    std::string_view s(reinterpret_cast<const char*>(base + pos), n);
    pos += n;
    return s;
  }
  void skip(uint64_t n, const char* what) {
    need(n, what);
    pos += n;
  }
};

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

const char* type_name(Type t) {
  const TypeRow* r = type_row(static_cast<uint32_t>(t));
  return r ? r->name : "?";
}
bool type_known(uint32_t raw) { return type_row(raw) != nullptr; }
size_t type_block_elems(Type t) {
  const TypeRow* r = type_row(static_cast<uint32_t>(t));
  return r ? r->block_elems : 0;
}
size_t type_block_bytes(Type t) {
  const TypeRow* r = type_row(static_cast<uint32_t>(t));
  return r ? r->block_bytes : 0;
}
const char* meta_type_name(MetaType t) {
  uint32_t i = static_cast<uint32_t>(t);
  return i < sizeof(kMetaNames) / sizeof(kMetaNames[0]) ? kMetaNames[i] : "?";
}

uint64_t Tensor::n_elements() const {
  uint64_t n = 1;
  for (uint64_t d : dims) n *= d;   // overflow was excluded when the file was opened
  return n;
}
uint64_t Tensor::row_elems() const { return dims.empty() ? 1 : dims[0]; }
uint64_t Tensor::n_rows() const {
  uint64_t n = 1;
  for (size_t i = 1; i < dims.size(); i++) n *= dims[i];
  return n;
}
uint64_t Tensor::row_bytes() const {
  size_t be = type_block_elems(type);
  return be ? row_elems() / be * type_block_bytes(type) : 0;
}

File File::open(const std::string& path) {
  File f;
  f.map_ = MappedFile(path);
  const uint8_t* base = f.map_.data();
  const uint64_t fsize = f.map_.size();
  Cursor c{base, fsize, 0, path};

  if (fsize < 24) fail("%s: not a GGUF file (only %llu bytes)", path.c_str(), (unsigned long long)fsize);
  if (std::memcmp(base, "GGUF", 4) != 0) fail("%s: not a GGUF file (bad magic)", path.c_str());
  c.pos = 4;
  f.version_ = c.read<uint32_t>("version");
  if (f.version_ != 2 && f.version_ != 3)
    fail("%s: unsupported GGUF version %u (supported: 2, 3)", path.c_str(), f.version_);
  const uint64_t n_tensors = c.read<uint64_t>("tensor count");
  const uint64_t n_kv = c.read<uint64_t>("metadata count");
  // Smallest possible records: a key-value pair is 8 (key length) + 4 (type) + 1; a tensor info is
  // 8 (name length) + 4 (n_dims) + 4 (type) + 8 (offset). Reject counts the file cannot possibly hold before
  // reserving memory for them.
  if (n_kv > c.remaining() / 13) c.bad("metadata count larger than the file");
  if (n_tensors > c.remaining() / 24) c.bad("tensor count larger than the file");

  // ---- metadata ----
  f.entries_.reserve(n_kv);
  for (uint64_t i = 0; i < n_kv; i++) {
    Entry e;
    std::string_view key = c.read_string("metadata key");
    e.info.key.assign(key);
    uint32_t raw = c.read<uint32_t>("metadata value type");
    if (raw > static_cast<uint32_t>(MetaType::F64)) c.bad("invalid metadata value type");
    MetaType t = static_cast<MetaType>(raw);
    e.info.type = t;
    e.info.elem = t;
    e.info.count = 1;
    if (t == MetaType::Array) {
      uint32_t rawe = c.read<uint32_t>("array element type");
      if (rawe > static_cast<uint32_t>(MetaType::F64) || rawe == static_cast<uint32_t>(MetaType::Array))
        c.bad("invalid array element type");
      e.info.elem = static_cast<MetaType>(rawe);
      e.info.count = c.read<uint64_t>("array length");
    }
    const MetaType et = e.info.elem;
    e.value_off = c.pos;
    if (et == MetaType::String) {
      // each string is at least its 8-byte length
      uint64_t n = t == MetaType::Array ? e.info.count : 1;
      if (t == MetaType::Array && n > c.remaining() / 8) c.bad("array length larger than the file");
      for (uint64_t k = 0; k < n; k++) c.read_string("string value");
    } else {
      uint64_t sz = scalar_size(et);
      uint64_t n = t == MetaType::Array ? e.info.count : 1;
      if (n > c.remaining() / sz) c.bad("array larger than the file");
      if (et == MetaType::Bool) {
        const uint8_t* p = base + c.pos;
        for (uint64_t k = 0; k < n; k++)
          if (p[k] > 1) c.bad("bool value is neither 0 nor 1");
      }
      c.skip(n * sz, "value");
    }
    e.value_len = c.pos - e.value_off;
    if (!f.index_.emplace(e.info.key, f.entries_.size()).second)
      fail("%s: corrupt GGUF file: duplicate metadata key '%s'", path.c_str(), e.info.key.c_str());
    f.entries_.push_back(std::move(e));
  }

  // alignment
  if (const auto it = f.index_.find(std::string_view("general.alignment")); it != f.index_.end()) {
    const Entry& e = f.entries_[it->second];
    if (e.info.type != MetaType::U32) fail("%s: general.alignment must be UINT32", path.c_str());
    f.alignment_ = load<uint32_t>(base + e.value_off);
    if (f.alignment_ == 0 || (f.alignment_ & (f.alignment_ - 1)) != 0)
      fail("%s: general.alignment %llu is not a power of two", path.c_str(), (unsigned long long)f.alignment_);
  }

  // ---- tensor table ----
  f.tensors_.reserve(n_tensors);
  std::vector<uint64_t> rel_offsets;   // offsets relative to the data section, checked below
  rel_offsets.reserve(n_tensors);
  for (uint64_t i = 0; i < n_tensors; i++) {
    Tensor t;
    std::string_view name = c.read_string("tensor name");
    if (name.find('\0') != std::string_view::npos) c.bad("tensor name contains a NUL byte");
    t.name.assign(name);
    uint32_t n_dims = c.read<uint32_t>("tensor n_dims");
    if (n_dims > 4) fail("%s: tensor '%s' has %u dimensions (at most 4 supported)", path.c_str(), t.name.c_str(), n_dims);
    c.need(uint64_t(n_dims) * 8, "tensor dimensions");
    uint64_t n_el = 1;
    bool overflow = false;
    for (uint32_t d = 0; d < n_dims; d++) {
      uint64_t v = c.read<uint64_t>("tensor dimension");
      t.dims.push_back(v);
      if (v != 0 && n_el > std::numeric_limits<uint64_t>::max() / v) overflow = true;
      n_el *= v;
    }
    if (overflow || n_el > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      fail("%s: tensor '%s' has a shape whose element count overflows", path.c_str(), t.name.c_str());
    uint32_t raw = c.read<uint32_t>("tensor type");
    const TypeRow* row = type_row(raw);
    if (!row) fail("%s: tensor '%s' has unknown ggml type %u", path.c_str(), t.name.c_str(), raw);
    t.type = row->type;
    if (!t.dims.empty() && t.dims[0] % row->block_elems != 0)
      fail("%s: tensor '%s' (%s): %llu elements per row is not a multiple of the block size %u", path.c_str(),
           t.name.c_str(), row->name, (unsigned long long)t.dims[0], row->block_elems);
    if (t.dims.empty() && row->block_elems != 1)
      fail("%s: tensor '%s' (%s) is a scalar but the type needs blocks of %u", path.c_str(), t.name.c_str(),
           row->name, row->block_elems);
    uint64_t nblocks = n_el / row->block_elems;
    if (nblocks > std::numeric_limits<uint64_t>::max() / row->block_bytes)
      fail("%s: tensor '%s' has a byte size that overflows", path.c_str(), t.name.c_str());
    t.nbytes = nblocks * row->block_bytes;
    rel_offsets.push_back(c.read<uint64_t>("tensor offset"));
    if (!f.tensor_index_.emplace(t.name, f.tensors_.size()).second)
      fail("%s: corrupt GGUF file: duplicate tensor name '%s'", path.c_str(), t.name.c_str());
    f.tensors_.push_back(std::move(t));
  }

  // ---- data section ----
  if (c.pos > std::numeric_limits<uint64_t>::max() - f.alignment_) c.bad("header too large");
  f.data_offset_ = align_up(c.pos, f.alignment_);
  if (n_tensors == 0 && f.data_offset_ > fsize) f.data_offset_ = fsize;
  if (f.data_offset_ > fsize) fail("%s: corrupt GGUF file: header runs past the end of the file", path.c_str());
  const uint64_t data_size = fsize - f.data_offset_;
  for (uint64_t i = 0; i < n_tensors; i++) {
    Tensor& t = f.tensors_[i];
    uint64_t rel = rel_offsets[i];
    if (rel % f.alignment_ != 0)
      fail("%s: tensor '%s' offset %llu is not a multiple of the alignment %llu", path.c_str(), t.name.c_str(),
           (unsigned long long)rel, (unsigned long long)f.alignment_);
    if (rel > data_size || t.nbytes > data_size - rel)
      fail("%s: tensor '%s' (offset %llu, %llu bytes) lies outside the file (data section is %llu bytes)",
           path.c_str(), t.name.c_str(), (unsigned long long)rel, (unsigned long long)t.nbytes,
           (unsigned long long)data_size);
    t.offset = f.data_offset_ + rel;
    t.data = base + t.offset;
  }
  return f;
}

const Tensor* File::find(std::string_view name) const {
  auto it = tensor_index_.find(name);
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const Tensor& File::get(std::string_view name) const {
  const Tensor* t = find(name);
  if (!t) fail("%s: no tensor named '%.*s'", path().c_str(), (int)name.size(), name.data());
  return *t;
}

std::vector<std::string> File::keys() const {
  std::vector<std::string> k;
  k.reserve(entries_.size());
  for (const Entry& e : entries_) k.push_back(e.info.key);
  return k;
}

const File::Entry& File::entry_(std::string_view key) const {
  auto it = index_.find(key);
  if (it == index_.end()) fail("%s: no metadata key '%.*s'", path().c_str(), (int)key.size(), key.data());
  return entries_[it->second];
}

const MetaInfo& File::info(std::string_view key) const { return entry_(key).info; }

const File::Entry& File::scalar_(std::string_view key, MetaType want) const {
  const Entry& e = entry_(key);
  if (e.info.type != want)
    fail("%s: metadata key '%.*s' is %s%s%s, not %s", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.type), e.info.type == MetaType::Array ? " of " : "",
         e.info.type == MetaType::Array ? meta_type_name(e.info.elem) : "", meta_type_name(want));
  return e;
}

#define RUE_GGUF_SCALAR(NAME, CT, MT)                                  \
  CT File::NAME(std::string_view key) const {                          \
    return load<CT>(payload_(scalar_(key, MetaType::MT)));             \
  }
RUE_GGUF_SCALAR(get_u8, uint8_t, U8)
RUE_GGUF_SCALAR(get_i8, int8_t, I8)
RUE_GGUF_SCALAR(get_u16, uint16_t, U16)
RUE_GGUF_SCALAR(get_i16, int16_t, I16)
RUE_GGUF_SCALAR(get_u32, uint32_t, U32)
RUE_GGUF_SCALAR(get_i32, int32_t, I32)
RUE_GGUF_SCALAR(get_u64, uint64_t, U64)
RUE_GGUF_SCALAR(get_i64, int64_t, I64)
RUE_GGUF_SCALAR(get_f32, float, F32)
RUE_GGUF_SCALAR(get_f64, double, F64)
#undef RUE_GGUF_SCALAR

bool File::get_bool(std::string_view key) const { return payload_(scalar_(key, MetaType::Bool))[0] != 0; }

std::string_view File::get_string(std::string_view key) const {
  const Entry& e = scalar_(key, MetaType::String);
  const uint8_t* p = payload_(e);
  uint64_t n = load<uint64_t>(p);   // validated at open
  return std::string_view(reinterpret_cast<const char*>(p + 8), n);
}

namespace {

// Reads element i (fixed-size integer type) as a sign-aware 128-bit-free pair: value and "is negative".
struct IntVal {
  uint64_t bits;   // magnitude as two's complement for signed types (sign-extended), plain for unsigned
  bool neg;
};

IntVal read_int(MetaType t, const uint8_t* p) {
  switch (t) {
    case MetaType::U8: return {load<uint8_t>(p), false};
    case MetaType::U16: return {load<uint16_t>(p), false};
    case MetaType::U32: return {load<uint32_t>(p), false};
    case MetaType::U64: return {load<uint64_t>(p), false};
    case MetaType::I8: { int64_t v = load<int8_t>(p); return {static_cast<uint64_t>(v), v < 0}; }
    case MetaType::I16: { int64_t v = load<int16_t>(p); return {static_cast<uint64_t>(v), v < 0}; }
    case MetaType::I32: { int64_t v = load<int32_t>(p); return {static_cast<uint64_t>(v), v < 0}; }
    case MetaType::I64: { int64_t v = load<int64_t>(p); return {static_cast<uint64_t>(v), v < 0}; }
    default: return {0, false};
  }
}

}  // namespace

int64_t File::get_int(std::string_view key) const {
  const Entry& e = entry_(key);
  if (e.info.type == MetaType::Array || !is_int_type(e.info.type))
    fail("%s: metadata key '%.*s' is %s, not an integer", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.type));
  IntVal v = read_int(e.info.type, payload_(e));
  if (!v.neg && v.bits > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    fail("%s: metadata key '%.*s' = %llu does not fit in int64", path().c_str(), (int)key.size(), key.data(),
         (unsigned long long)v.bits);
  return static_cast<int64_t>(v.bits);
}

uint64_t File::get_uint(std::string_view key) const {
  const Entry& e = entry_(key);
  if (e.info.type == MetaType::Array || !is_int_type(e.info.type))
    fail("%s: metadata key '%.*s' is %s, not an integer", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.type));
  IntVal v = read_int(e.info.type, payload_(e));
  if (v.neg)
    fail("%s: metadata key '%.*s' is negative (%lld)", path().c_str(), (int)key.size(), key.data(),
         (long long)static_cast<int64_t>(v.bits));
  return v.bits;
}

double File::get_float(std::string_view key) const {
  const Entry& e = entry_(key);
  if (e.info.type == MetaType::F32) return load<float>(payload_(e));
  if (e.info.type == MetaType::F64) return load<double>(payload_(e));
  fail("%s: metadata key '%.*s' is %s, not a float", path().c_str(), (int)key.size(), key.data(),
       meta_type_name(e.info.type));
}

uint64_t File::array_size(std::string_view key) const {
  const Entry& e = entry_(key);
  if (e.info.type != MetaType::Array)
    fail("%s: metadata key '%.*s' is %s, not an array", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.type));
  return e.info.count;
}

std::vector<int64_t> File::array_ints(std::string_view key) const {
  const uint64_t n = array_size(key);
  const Entry& e = entry_(key);
  if (!is_int_type(e.info.elem))
    fail("%s: array '%.*s' has %s elements, not integers", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.elem));
  const uint64_t sz = scalar_size(e.info.elem);
  const uint8_t* p = payload_(e);
  std::vector<int64_t> out(n);
  for (uint64_t i = 0; i < n; i++) {
    IntVal v = read_int(e.info.elem, p + i * sz);
    if (!v.neg && v.bits > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
      fail("%s: array '%.*s'[%llu] = %llu does not fit in int64", path().c_str(), (int)key.size(), key.data(),
           (unsigned long long)i, (unsigned long long)v.bits);
    out[i] = static_cast<int64_t>(v.bits);
  }
  return out;
}

std::vector<uint64_t> File::array_uints(std::string_view key) const {
  const uint64_t n = array_size(key);
  const Entry& e = entry_(key);
  if (!is_int_type(e.info.elem))
    fail("%s: array '%.*s' has %s elements, not integers", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.elem));
  const uint64_t sz = scalar_size(e.info.elem);
  const uint8_t* p = payload_(e);
  std::vector<uint64_t> out(n);
  for (uint64_t i = 0; i < n; i++) {
    IntVal v = read_int(e.info.elem, p + i * sz);
    if (v.neg)
      fail("%s: array '%.*s'[%llu] is negative", path().c_str(), (int)key.size(), key.data(), (unsigned long long)i);
    out[i] = v.bits;
  }
  return out;
}

std::vector<double> File::array_floats(std::string_view key) const {
  const uint64_t n = array_size(key);
  const Entry& e = entry_(key);
  if (e.info.elem != MetaType::F32 && e.info.elem != MetaType::F64)
    fail("%s: array '%.*s' has %s elements, not floats", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.elem));
  const uint8_t* p = payload_(e);
  std::vector<double> out(n);
  if (e.info.elem == MetaType::F32)
    for (uint64_t i = 0; i < n; i++) out[i] = load<float>(p + i * 4);
  else
    for (uint64_t i = 0; i < n; i++) out[i] = load<double>(p + i * 8);
  return out;
}

std::vector<std::string_view> File::array_strings(std::string_view key) const {
  const uint64_t n = array_size(key);
  const Entry& e = entry_(key);
  if (e.info.elem != MetaType::String)
    fail("%s: array '%.*s' has %s elements, not strings", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.elem));
  const uint8_t* p = payload_(e);
  std::vector<std::string_view> out;
  out.reserve(n);
  for (uint64_t i = 0; i < n; i++) {   // lengths were validated when the file was opened
    uint64_t len = load<uint64_t>(p);
    out.emplace_back(reinterpret_cast<const char*>(p + 8), len);
    p += 8 + len;
  }
  return out;
}

std::string_view File::array_string_at(std::string_view key, uint64_t idx) const {
  const uint64_t n = array_size(key);
  const Entry& e = entry_(key);
  if (e.info.elem != MetaType::String)
    fail("%s: array '%.*s' has %s elements, not strings", path().c_str(), (int)key.size(), key.data(),
         meta_type_name(e.info.elem));
  if (idx >= n)
    fail("%s: array '%.*s' has %llu elements, index %llu is out of range", path().c_str(), (int)key.size(),
         key.data(), (unsigned long long)n, (unsigned long long)idx);
  const uint8_t* p = payload_(e);
  for (uint64_t i = 0; i < idx; i++) p += 8 + load<uint64_t>(p);
  return std::string_view(reinterpret_cast<const char*>(p + 8), load<uint64_t>(p));
}

std::pair<const uint8_t*, uint64_t> File::raw_value(std::string_view key) const {
  const Entry& e = entry_(key);
  return {payload_(e), e.value_len};
}

}  // namespace rue::gguf
