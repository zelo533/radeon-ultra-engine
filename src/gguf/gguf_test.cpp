// Unit test of the GGUF reader: a synthetic file written by this test (every metadata type, several tensor
// types and ranks), then corrupted variants. No model file needed.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <optional>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"

using namespace rue;
using namespace rue::gguf;

static int g_bad = 0;
static int g_checks = 0;
#define CHECK(cond)                                                             \
  do {                                                                          \
    ++g_checks;                                                                 \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_bad;                                                                  \
    }                                                                           \
  } while (0)

// The expression must throw rue::Error whose message contains `needle` (empty = any message).
#define CHECK_THROWS(expr, needle)                                                                  \
  do {                                                                                              \
    ++g_checks;                                                                                     \
    bool threw_ = false;                                                                            \
    std::string msg_;                                                                               \
    try {                                                                                           \
      (void)(expr);                                                                                 \
    } catch (const rue::Error& e_) {                                                                \
      threw_ = true;                                                                                \
      msg_ = e_.what();                                                                             \
    }                                                                                               \
    if (!threw_ || msg_.find(needle) == std::string::npos) {                                        \
      std::fprintf(stderr, "FAIL %s:%d: %s: expected Error containing '%s', got '%s'\n", __FILE__,  \
                   __LINE__, #expr, needle, threw_ ? msg_.c_str() : "(no exception)");              \
      ++g_bad;                                                                                      \
    }                                                                                               \
  } while (0)

// ---------------------------------------------------------------------------------------------------------
// A GGUF writer that can also write wrong files: every field can be overridden.
struct Buf {
  std::vector<uint8_t> b;
  template <class T> Buf& put(T v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
    return *this;
  }
  Buf& str(const std::string& s) {
    put<uint64_t>(s.size());
    b.insert(b.end(), s.begin(), s.end());
    return *this;
  }
  Buf& raw(const void* p, size_t n) {
    const uint8_t* q = static_cast<const uint8_t*>(p);
    b.insert(b.end(), q, q + n);
    return *this;
  }
};

struct TensorSpec {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type;
  std::optional<uint64_t> rel_offset;   // empty: next aligned slot
  uint64_t data_bytes = 0;       // bytes written into the data section for this tensor
  int n_dims_override = -1;
};

struct Spec {
  uint32_t version = 3;
  int64_t tensor_count_override = -1;   // -1: real count
  int64_t kv_count_override = -1;
  Buf kv;                               // pre-encoded key-value pairs
  uint64_t n_kv = 0;
  std::vector<TensorSpec> tensors;
  uint64_t alignment = 32;
  bool align_pad = true;
  const char* magic = "GGUF";
};

static void kv_scalar(Spec& s, const std::string& key, uint32_t type, const Buf& payload) {
  s.kv.str(key).put<uint32_t>(type);
  s.kv.b.insert(s.kv.b.end(), payload.b.begin(), payload.b.end());
  s.n_kv++;
}
template <class T> static Buf one(T v) { Buf b; b.put(v); return b; }

static std::vector<uint8_t> build(const Spec& s) {
  Buf out;
  out.raw(s.magic, 4);
  out.put<uint32_t>(s.version);
  out.put<uint64_t>(s.tensor_count_override >= 0 ? uint64_t(s.tensor_count_override) : s.tensors.size());
  out.put<uint64_t>(s.kv_count_override >= 0 ? uint64_t(s.kv_count_override) : s.n_kv);
  out.b.insert(out.b.end(), s.kv.b.begin(), s.kv.b.end());
  uint64_t next = 0, end = 0;
  std::vector<uint64_t> offs;
  for (const TensorSpec& t : s.tensors) {
    out.str(t.name);
    out.put<uint32_t>(t.n_dims_override >= 0 ? uint32_t(t.n_dims_override) : uint32_t(t.dims.size()));
    for (uint64_t d : t.dims) out.put<uint64_t>(d);
    out.put<uint32_t>(t.type);
    uint64_t off = t.rel_offset ? *t.rel_offset : next;
    out.put<uint64_t>(off);
    offs.push_back(off);
    // the data section ends at the last real byte of the sequential layout (no trailing padding)
    end = std::max(end, next + t.data_bytes);
    next = (next + t.data_bytes + s.alignment - 1) / s.alignment * s.alignment;
  }
  if (s.align_pad)
    while (out.b.size() % s.alignment) out.b.push_back(0);
  // data: the section is `end` bytes long; each tensor's bytes are a recognisable pattern
  size_t base = out.b.size();
  out.b.resize(base + end, 0);
  for (size_t i = 0; i < s.tensors.size(); i++)
    for (uint64_t k = 0; k < s.tensors[i].data_bytes; k++)
      if (offs[i] < end && k < end - offs[i]) out.b[base + offs[i] + k] = uint8_t((i + 1) * 37 + k * 7);
  return out.b;
}

static std::string g_dir;
static std::string write_file(const std::vector<uint8_t>& bytes, const char* tag) {
  std::string path = g_dir + "rue_gguf_test_" + tag + ".gguf";
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
  return path;
}

// A valid spec with a little of everything.
static Spec good_spec(uint64_t alignment = 32) {
  Spec s;
  s.alignment = alignment;
  if (alignment != 32) kv_scalar(s, "general.alignment", 4, one<uint32_t>(uint32_t(alignment)));
  kv_scalar(s, "t.u8", 0, one<uint8_t>(200));
  kv_scalar(s, "t.i8", 1, one<int8_t>(-100));
  kv_scalar(s, "t.u16", 2, one<uint16_t>(65000));
  kv_scalar(s, "t.i16", 3, one<int16_t>(-30000));
  kv_scalar(s, "t.u32", 4, one<uint32_t>(4000000000u));
  kv_scalar(s, "t.i32", 5, one<int32_t>(-2000000000));
  kv_scalar(s, "t.f32", 6, one<float>(1.5f));
  kv_scalar(s, "t.bool", 7, one<uint8_t>(1));
  kv_scalar(s, "t.bool0", 7, one<uint8_t>(0));
  { Buf p; p.str("hello \xc3\xa9 world"); kv_scalar(s, "t.str", 8, p); }
  { Buf p; p.str(""); kv_scalar(s, "t.empty", 8, p); }
  kv_scalar(s, "t.u64", 10, one<uint64_t>(18000000000000000000ull));
  kv_scalar(s, "t.i64", 11, one<int64_t>(-9000000000000000000ll));
  kv_scalar(s, "t.f64", 12, one<double>(-2.25));
  kv_scalar(s, "t.u64small", 10, one<uint64_t>(23703573157769ull));
  // arrays
  auto arr = [&](const std::string& key, uint32_t et, uint64_t n, const Buf& elems) {
    Buf p;
    p.put<uint32_t>(et).put<uint64_t>(n);
    p.b.insert(p.b.end(), elems.b.begin(), elems.b.end());
    kv_scalar(s, key, 9, p);
  };
  { Buf e; for (int i = 0; i < 4; i++) e.put<uint8_t>(uint8_t(250 + i)); arr("a.u8", 0, 4, e); }
  { Buf e; for (int i = 0; i < 3; i++) e.put<int8_t>(int8_t(-i - 1)); arr("a.i8", 1, 3, e); }
  { Buf e; for (int i = 0; i < 3; i++) e.put<uint16_t>(uint16_t(60000 + i)); arr("a.u16", 2, 3, e); }
  { Buf e; for (int i = 0; i < 3; i++) e.put<int16_t>(int16_t(-20000 - i)); arr("a.i16", 3, 3, e); }
  { Buf e; for (int i = 0; i < 3; i++) e.put<uint32_t>(uint32_t(4000000000u + i)); arr("a.u32", 4, 3, e); }
  { Buf e; e.put<int32_t>(11).put<int32_t>(11).put<int32_t>(10).put<int32_t>(0); arr("a.i32", 5, 4, e); }
  { Buf e; e.put<float>(0.5f).put<float>(-1.25f); arr("a.f32", 6, 2, e); }
  { Buf e; e.put<uint8_t>(1).put<uint8_t>(0).put<uint8_t>(1); arr("a.bool", 7, 3, e); }
  { Buf e; e.str("a").str("").str("ccc \xe2\x82\xac"); arr("a.str", 8, 3, e); }
  { Buf e; e.put<uint64_t>(23703573157769ull).put<uint64_t>(20109073645365ull).put<uint64_t>(18446744073709551615ull); arr("a.u64", 10, 3, e); }
  { Buf e; e.put<int64_t>(-1).put<int64_t>(9223372036854775807ll); arr("a.i64", 11, 2, e); }
  { Buf e; e.put<double>(3.5).put<double>(-0.125); arr("a.f64", 12, 2, e); }
  { Buf e; arr("a.empty", 4, 0, e); }
  // tensors: F32 [4,3] (48 B), Q8_0 [64,2] (2 rows x 2 blocks x 34 B = 136 B), IQ3_S [256,2,2] (4 blocks x 110 B =
  // 440 B), F32 [5] (20 B), BF16 [2,2] (8 B), Q6_K [512] (420 B)
  s.tensors.push_back({"a.weight", {4, 3}, 0, std::nullopt, 48});
  s.tensors.push_back({"b.weight", {64, 2}, 8, std::nullopt, 136});
  s.tensors.push_back({"experts.weight", {256, 2, 2}, 21, std::nullopt, 440});
  s.tensors.push_back({"vec", {5}, 0, std::nullopt, 20});
  s.tensors.push_back({"c.weight", {2, 2}, 30, std::nullopt, 8});
  s.tensors.push_back({"d.weight", {512}, 14, std::nullopt, 420});
  return s;
}

static void test_good(uint64_t alignment) {
  Spec s = good_spec(alignment);
  std::string path = write_file(build(s), alignment == 32 ? "good" : "good64");
  File f = File::open(path);
  CHECK(f.version() == 3);
  CHECK(f.alignment() == alignment);
  CHECK(f.data_offset() % alignment == 0);
  CHECK(f.n_keys() == s.n_kv);
  CHECK(f.tensors().size() == 6);
  {
    auto pad = [&](uint64_t x) { return (x + alignment - 1) / alignment * alignment; };
    CHECK(f.map().size() == f.data_offset() + pad(48) + pad(136) + pad(440) + pad(20) + pad(8) + 420);
  }

  // scalars, exact types
  CHECK(f.get_u8("t.u8") == 200);
  CHECK(f.get_i8("t.i8") == -100);
  CHECK(f.get_u16("t.u16") == 65000);
  CHECK(f.get_i16("t.i16") == -30000);
  CHECK(f.get_u32("t.u32") == 4000000000u);
  CHECK(f.get_i32("t.i32") == -2000000000);
  CHECK(f.get_f32("t.f32") == 1.5f);
  CHECK(f.get_bool("t.bool") && !f.get_bool("t.bool0"));
  CHECK(f.get_string("t.str") == "hello \xc3\xa9 world");
  CHECK(f.get_string("t.empty").empty());
  CHECK(f.get_u64("t.u64") == 18000000000000000000ull);
  CHECK(f.get_i64("t.i64") == -9000000000000000000ll);
  CHECK(f.get_f64("t.f64") == -2.25);
  CHECK(f.has("t.u8") && !f.has("t.nope"));
  CHECK(f.info("t.i16").type == MetaType::I16);
  CHECK(f.info("a.i32").type == MetaType::Array && f.info("a.i32").elem == MetaType::I32 && f.info("a.i32").count == 4);
  // type mismatches and missing keys
  CHECK_THROWS(f.get_u32("t.i32"), "INT32, not UINT32");
  CHECK_THROWS(f.get_u32("t.u8"), "UINT8, not UINT32");
  CHECK_THROWS(f.get_string("t.u8"), "not STRING");
  CHECK_THROWS(f.get_u32("a.i32"), "ARRAY of INT32");
  CHECK_THROWS(f.get_u32("t.nope"), "no metadata key");
  CHECK_THROWS(f.array_ints("t.u8"), "not an array");
  // widening
  CHECK(f.get_int("t.u8") == 200 && f.get_int("t.i8") == -100 && f.get_int("t.u32") == 4000000000ll);
  CHECK(f.get_int("t.u64small") == 23703573157769ll);
  CHECK_THROWS(f.get_int("t.u64"), "does not fit");
  CHECK(f.get_uint("t.u64") == 18000000000000000000ull && f.get_uint("t.u16") == 65000);
  CHECK_THROWS(f.get_uint("t.i8"), "negative");
  CHECK_THROWS(f.get_int("t.f32"), "not an integer");
  CHECK(f.get_float("t.f32") == 1.5 && f.get_float("t.f64") == -2.25);
  CHECK_THROWS(f.get_float("t.u8"), "not a float");
  // arrays
  CHECK((f.array_ints("a.u8") == std::vector<int64_t>{250, 251, 252, 253}));
  CHECK((f.array_ints("a.i8") == std::vector<int64_t>{-1, -2, -3}));
  CHECK((f.array_ints("a.u16") == std::vector<int64_t>{60000, 60001, 60002}));
  CHECK((f.array_ints("a.i16") == std::vector<int64_t>{-20000, -20001, -20002}));
  CHECK((f.array_ints("a.u32") == std::vector<int64_t>{4000000000, 4000000001, 4000000002}));
  CHECK((f.array_ints("a.i32") == std::vector<int64_t>{11, 11, 10, 0}));
  CHECK((f.array_ints("a.i64") == std::vector<int64_t>{-1, 9223372036854775807ll}));
  CHECK_THROWS(f.array_ints("a.u64"), "does not fit");
  CHECK((f.array_uints("a.u64") == std::vector<uint64_t>{23703573157769ull, 20109073645365ull, 18446744073709551615ull}));
  CHECK_THROWS(f.array_uints("a.i8"), "negative");
  CHECK((f.array_floats("a.f32") == std::vector<double>{0.5, -1.25}));
  CHECK((f.array_floats("a.f64") == std::vector<double>{3.5, -0.125}));
  CHECK_THROWS(f.array_floats("a.u8"), "not floats");
  CHECK_THROWS(f.array_ints("a.str"), "not integers");
  CHECK_THROWS(f.array_strings("a.u8"), "not strings");
  CHECK(f.array_size("a.empty") == 0 && f.array_ints("a.empty").empty());
  {
    auto v = f.array_strings("a.str");
    CHECK(v.size() == 3 && v[0] == "a" && v[1].empty() && v[2] == "ccc \xe2\x82\xac");
    // views point into the map
    const uint8_t* lo = f.map().data();
    const uint8_t* hi = lo + f.map().size();
    CHECK(reinterpret_cast<const uint8_t*>(v[2].data()) >= lo && reinterpret_cast<const uint8_t*>(v[2].data()) < hi);
    CHECK(f.array_string_at("a.str", 2) == v[2] && f.array_string_at("a.str", 0) == "a");
    CHECK_THROWS(f.array_string_at("a.str", 3), "out of range");
  }
  // keys in file order
  {
    auto k = f.keys();
    CHECK(k.size() == s.n_kv);
    CHECK(k.front() == (alignment == 32 ? "t.u8" : "general.alignment"));
    CHECK(k.back() == "a.empty");
  }
  // tensors
  const uint64_t A = alignment;
  CHECK(f.tensors().size() == 6);
  const Tensor& a = f.get("a.weight");
  CHECK(a.type == Type::F32 && a.dims == (std::vector<uint64_t>{4, 3}) && a.nbytes == 48 && a.n_elements() == 12);
  CHECK(a.offset == f.data_offset() && a.data == f.map().data() + a.offset);
  CHECK(a.row_elems() == 4 && a.n_rows() == 3 && a.row_bytes() == 16);
  const Tensor& b = f.get("b.weight");
  CHECK(b.type == Type::Q8_0 && b.nbytes == 136 && b.row_bytes() == 68 && b.n_rows() == 2);
  CHECK(b.offset == f.data_offset() + (48 + A - 1) / A * A);
  const Tensor& e = f.get("experts.weight");
  CHECK(e.type == Type::IQ3_S && e.dims.size() == 3 && e.nbytes == 440 && e.n_rows() == 4 && e.row_bytes() == 110);
  const Tensor& v = f.get("vec");
  CHECK(v.dims.size() == 1 && v.n_rows() == 1 && v.row_elems() == 5 && v.nbytes == 20);
  CHECK(f.get("c.weight").type == Type::BF16 && f.get("c.weight").nbytes == 8);
  CHECK(f.get("d.weight").type == Type::Q6_K && f.get("d.weight").nbytes == 420 && f.get("d.weight").row_bytes() == 420);
  for (const Tensor& t : f.tensors()) CHECK(t.offset % A == 0 || (t.offset - f.data_offset()) % A == 0);
  CHECK(f.find("nope") == nullptr);
  CHECK_THROWS(f.get("nope"), "no tensor named");
  // data content: recognisable pattern (tensor i, byte k -> (i+1)*37 + 7k)
  for (size_t i = 0; i < f.tensors().size(); i++) {
    const Tensor& t = f.tensors()[i];
    bool ok = true;
    for (uint64_t k = 0; k < t.nbytes; k++) ok = ok && t.data[k] == uint8_t((i + 1) * 37 + k * 7);
    CHECK(ok);
  }
  // move keeps pointers valid
  File g = std::move(f);
  CHECK(g.get("a.weight").data[1] == uint8_t(37 + 7));
  std::remove(path.c_str());
}

// The same bytes parse; with `mutate` applied to the spec the file must be rejected with `needle` in the message.
static void expect_reject(const char* tag, const char* needle, const std::function<void(Spec&)>& mutate) {
  Spec s = good_spec();
  mutate(s);
  std::string path = write_file(build(s), tag);
  bool threw = false;
  std::string msg;
  try {
    File f = File::open(path);
  } catch (const Error& e) {
    threw = true;
    msg = e.what();
  }
  ++g_checks;
  if (!threw || msg.find(needle) == std::string::npos) {
    std::fprintf(stderr, "FAIL reject[%s]: expected Error containing '%s', got '%s'\n", tag, needle,
                 threw ? msg.c_str() : "(opened fine)");
    ++g_bad;
  }
  std::remove(path.c_str());
}

static void test_rejects() {
  expect_reject("magic", "bad magic", [](Spec& s) { s.magic = "GGUX"; });
  expect_reject("v1", "unsupported GGUF version 1", [](Spec& s) { s.version = 1; });
  expect_reject("v4", "unsupported GGUF version 4", [](Spec& s) { s.version = 4; });
  expect_reject("bigtensors", "tensor count", [](Spec& s) { s.tensor_count_override = 1ll << 60; });
  expect_reject("bigkv", "metadata count", [](Spec& s) { s.kv_count_override = 1ll << 60; });
  expect_reject("morekv", "", [](Spec& s) { s.kv_count_override = long(s.n_kv) + 3; });
  expect_reject("fewerkv", "", [](Spec& s) { s.kv_count_override = long(s.n_kv) - 1; });   // misparses the rest
  expect_reject("hugestr", "string value", [](Spec& s) { Buf p; p.put<uint64_t>(~0ull); kv_scalar(s, "x.bad", 8, p); });
  expect_reject("hugestrbig", "", [](Spec& s) { Buf p; p.put<uint64_t>(1ull << 40); kv_scalar(s, "x.bad", 8, p); });
  expect_reject("hugearr", "array", [](Spec& s) {
    Buf p; p.put<uint32_t>(4).put<uint64_t>(~0ull); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("hugearr2", "array", [](Spec& s) {
    Buf p; p.put<uint32_t>(10).put<uint64_t>(1ull << 61); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("hugestrarr", "array", [](Spec& s) {
    Buf p; p.put<uint32_t>(8).put<uint64_t>(1ull << 60); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("badmeta", "invalid metadata value type", [](Spec& s) { kv_scalar(s, "x.bad", 99, one<uint32_t>(0)); });
  expect_reject("nested", "invalid array element type", [](Spec& s) {
    Buf p; p.put<uint32_t>(9).put<uint64_t>(0); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("badelem", "invalid array element type", [](Spec& s) {
    Buf p; p.put<uint32_t>(77).put<uint64_t>(0); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("badbool", "bool", [](Spec& s) { kv_scalar(s, "x.bad", 7, one<uint8_t>(2)); });
  expect_reject("badboolarr", "bool", [](Spec& s) {
    Buf p; p.put<uint32_t>(7).put<uint64_t>(2).put<uint8_t>(1).put<uint8_t>(5); kv_scalar(s, "x.bad", 9, p); });
  expect_reject("dupkey", "duplicate metadata key", [](Spec& s) { kv_scalar(s, "t.u8", 0, one<uint8_t>(1)); });
  expect_reject("align0", "power of two", [](Spec& s) { kv_scalar(s, "general.alignment", 4, one<uint32_t>(0)); });
  expect_reject("align3", "power of two", [](Spec& s) { kv_scalar(s, "general.alignment", 4, one<uint32_t>(3)); });
  expect_reject("aligntype", "must be UINT32", [](Spec& s) { kv_scalar(s, "general.alignment", 10, one<uint64_t>(32)); });
  expect_reject("duptensor", "duplicate tensor name", [](Spec& s) { s.tensors.push_back({"vec", {5}, 0, std::nullopt, 20}); });
  expect_reject("ndims5", "dimensions", [](Spec& s) { s.tensors.push_back({"x", {1, 1, 1, 1, 1}, 0, std::nullopt, 4}); });
  expect_reject("shapeoverflow", "overflow", [](Spec& s) { s.tensors.push_back({"x", {1ull << 40, 1ull << 40}, 0, std::nullopt, 0}); });
  expect_reject("shapeoverflow2", "overflow", [](Spec& s) { s.tensors.push_back({"x", {1ull << 32, 1ull << 32, 4}, 0, std::nullopt, 0}); });
  expect_reject("hugebytes", "outside the file", [](Spec& s) { s.tensors.push_back({"x", {1ull << 40}, 0, std::nullopt, 0}); });
  expect_reject("bytesoverflow", "overflow", [](Spec& s) { s.tensors.push_back({"x", {1ull << 62}, 0 /*F32: 2^64 bytes*/, std::nullopt, 0}); });
  expect_reject("rowblock", "not a multiple of the block size", [](Spec& s) { s.tensors.push_back({"x", {100, 2}, 21, std::nullopt, 0}); });
  expect_reject("scalarq", "scalar", [](Spec& s) { s.tensors.push_back({"x", {}, 8, std::nullopt, 0}); });
  expect_reject("badtype", "unknown ggml type 4", [](Spec& s) { s.tensors.push_back({"x", {4}, 4, std::nullopt, 16}); });
  expect_reject("badtype2", "unknown ggml type 99", [](Spec& s) { s.tensors.push_back({"x", {4}, 99, std::nullopt, 16}); });
  expect_reject("unaligned", "not a multiple of the alignment", [](Spec& s) { s.tensors.back().rel_offset = 5ull; });
  expect_reject("offpast", "outside the file", [](Spec& s) { s.tensors.back().rel_offset = 1ull << 20; });
  expect_reject("offhuge", "outside the file", [](Spec& s) { s.tensors.back().rel_offset = 1ull << 62; });
  expect_reject("offwrap", "outside the file", [](Spec& s) { s.tensors.back().rel_offset = 0xFFFFFFFFFFFFFFE0ull; });
  expect_reject("nulname", "NUL", [](Spec& s) { s.tensors.push_back({std::string("a\0b", 3), {4}, 0, std::nullopt, 16}); });
  expect_reject("fewdims", "", [](Spec& s) { s.tensors.back().n_dims_override = 3; });   // dims misparse: type/offset read from wrong place
  expect_reject("nodata", "outside the file", [](Spec& s) { s.tensors.push_back({"x", {64}, 0, 4096ull, 0}); });
}

static void test_truncation_and_fuzz() {
  Spec s = good_spec();
  std::vector<uint8_t> full = build(s);
  // every prefix of a valid file is rejected (header cut, or tensor data cut)
  {
    int accepted = 0;
    for (size_t n = 0; n < full.size(); n++) {
      std::vector<uint8_t> cut(full.begin(), full.begin() + n);
      if (cut.empty()) continue;   // MappedFile refuses an empty file: also an Error, covered below
      std::string path = write_file(cut, "trunc");
      try {
        File f = File::open(path);
        ++accepted;
      } catch (const Error&) {
      }
    }
    CHECK(accepted == 0);
    // a file that stops right at the end of the last tensor's real bytes is fine only if all tensors fit:
    std::string path = write_file(full, "trunc_full");
    CHECK_THROWS(File::open(path + ".missing"), "cannot open");
    File ok = File::open(path);
    CHECK(ok.tensors().size() == 6);
    std::remove(path.c_str());
  }
  {
    std::string path = write_file({}, "empty");
    CHECK_THROWS(File::open(path), "empty");
    std::remove(path.c_str());
    std::vector<uint8_t> tiny = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
    path = write_file(tiny, "tiny");
    CHECK_THROWS(File::open(path), "not a GGUF file");
    std::remove(path.c_str());
  }
  // random byte corruption of the header region: opening must either succeed or throw Error, and whatever opens
  // must be fully walkable without touching memory outside the map. (Run under ASan/UBSan on the box.)
  {
    // RUE_FUZZ_ITERS / RUE_FUZZ_SEED turn the default 4000 fixed iterations into a longer or different run
    const int iters = int(env_long("RUE_FUZZ_ITERS", 4000));
    std::mt19937_64 rng(uint64_t(env_long("RUE_FUZZ_SEED", 12345)));
    size_t header = full.size() - 0;
    int ok_n = 0, err_n = 0;
    for (int iter = 0; iter < iters; iter++) {
      std::vector<uint8_t> v = full;
      int nflip = 1 + int(rng() % 3);
      for (int k = 0; k < nflip; k++) {
        size_t pos = rng() % header;
        int mode = int(rng() % 3);
        if (mode == 0) v[pos] = uint8_t(rng());
        else if (mode == 1) v[pos] ^= uint8_t(1u << (rng() % 8));
        else v[pos] = (rng() & 1) ? 0xff : 0x00;
      }
      std::string path = write_file(v, "fuzz");
      try {
        File f = File::open(path);
        ++ok_n;
        uint64_t sum = 0;
        for (const Tensor& t : f.tensors()) {
          CHECK(t.data >= f.map().data() && t.data + t.nbytes <= f.map().data() + f.map().size());
          if (t.nbytes) sum += t.data[0] + t.data[t.nbytes - 1];
        }
        for (const std::string& k : f.keys()) {
          const MetaInfo& mi = f.info(k);
          try {
            if (mi.type == MetaType::Array) {
              if (mi.elem == MetaType::String) { auto a = f.array_strings(k); for (auto sv : a) sum += sv.size(); }
              else if (mi.elem == MetaType::F32 || mi.elem == MetaType::F64) sum += f.array_floats(k).size();
              else if (mi.elem != MetaType::Bool) sum += f.array_uints(k).size();
            } else if (mi.type == MetaType::String) sum += f.get_string(k).size();
          } catch (const Error&) {
          }
        }
        (void)sum;
      } catch (const Error&) {
        ++err_n;
      }
    }
    CHECK(ok_n + err_n == iters);
    CHECK(err_n > 0);
    std::printf("fuzz: %d opened, %d rejected\n", ok_n, err_n);
    std::remove((g_dir + "rue_gguf_test_fuzz.gguf").c_str());
    std::remove((g_dir + "rue_gguf_test_trunc.gguf").c_str());
  }
}

static void test_types() {
  // geometry of every type: ggml-common.h static_asserts / ggml.h numbering (the oracle test re-checks against libggml)
  struct Row { Type t; const char* n; size_t e, b; uint32_t raw; };
  const Row rows[] = {
      {Type::F32, "F32", 1, 4, 0}, {Type::F16, "F16", 1, 2, 1}, {Type::Q4_0, "Q4_0", 32, 18, 2},
      {Type::Q8_0, "Q8_0", 32, 34, 8}, {Type::Q4_K, "Q4_K", 256, 144, 12}, {Type::Q5_K, "Q5_K", 256, 176, 13},
      {Type::Q6_K, "Q6_K", 256, 210, 14}, {Type::IQ2_XXS, "IQ2_XXS", 256, 66, 16}, {Type::IQ2_XS, "IQ2_XS", 256, 74, 17},
      {Type::IQ3_XXS, "IQ3_XXS", 256, 98, 18}, {Type::IQ1_S, "IQ1_S", 256, 50, 19}, {Type::IQ4_NL, "IQ4_NL", 32, 18, 20},
      {Type::IQ3_S, "IQ3_S", 256, 110, 21}, {Type::IQ2_S, "IQ2_S", 256, 82, 22}, {Type::IQ4_XS, "IQ4_XS", 256, 136, 23},
      {Type::IQ1_M, "IQ1_M", 256, 56, 29}, {Type::BF16, "BF16", 1, 2, 30},
  };
  for (const Row& r : rows) {
    CHECK(uint32_t(r.t) == r.raw);
    CHECK(std::strcmp(type_name(r.t), r.n) == 0);
    CHECK(type_block_elems(r.t) == r.e && type_block_bytes(r.t) == r.b);
    CHECK(type_known(r.raw));
  }
  CHECK(!type_known(4) && !type_known(5) && !type_known(31) && !type_known(1000));
  CHECK(std::strcmp(type_name(Type(4)), "?") == 0 && type_block_bytes(Type(4)) == 0);
  CHECK(std::strcmp(meta_type_name(MetaType::U64), "UINT64") == 0 && std::strcmp(meta_type_name(MetaType(99)), "?") == 0);
}

int main() {
  const char* tmp = std::getenv("TMPDIR");
  g_dir = std::string(tmp && *tmp ? tmp : ".") + "/";
  test_types();
  test_good(32);
  test_good(64);
  test_rejects();
  test_truncation_and_fuzz();
  std::printf("gguf_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
