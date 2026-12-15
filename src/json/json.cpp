#include "json/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace rue::json {

const char* type_name(Type t) {
  switch (t) {
    case Type::Null: return "null";
    case Type::Bool: return "boolean";
    case Type::Int:
    case Type::UInt: return "integer";
    case Type::Double: return "number";
    case Type::String: return "string";
    case Type::Array: return "array";
    case Type::Object: return "object";
  }
  return "?";
}

// ---------------------------------------------------------------------------------------------------------------
// Object

static constexpr size_t kIndexThreshold = 24;
static constexpr size_t kNpos = static_cast<size_t>(-1);

Object::Object() = default;
Object::~Object() = default;
Object::Object(Object&&) noexcept = default;
Object& Object::operator=(Object&&) noexcept = default;

Object::Object(const Object& o) : members_(o.members_) {
  if (members_.size() >= kIndexThreshold) rebuild_index();
}

Object& Object::operator=(const Object& o) {
  if (this != &o) {
    members_ = o.members_;
    index_.reset();
    if (members_.size() >= kIndexThreshold) rebuild_index();
  }
  return *this;
}

void Object::rebuild_index() {
  index_ = std::make_unique<std::unordered_map<std::string, size_t>>();
  index_->reserve(members_.size() * 2);
  for (size_t i = 0; i < members_.size(); ++i) index_->emplace(members_[i].key, i);
}

size_t Object::index_of(std::string_view key) const {
  if (index_) {
    auto it = index_->find(std::string(key));
    return it == index_->end() ? kNpos : it->second;
  }
  for (size_t i = 0; i < members_.size(); ++i) {
    if (members_[i].key == key) return i;
  }
  return kNpos;
}

const Value* Object::find(std::string_view key) const {
  size_t i = index_of(key);
  return i == kNpos ? nullptr : &members_[i].value;
}

Value* Object::find(std::string_view key) {
  size_t i = index_of(key);
  return i == kNpos ? nullptr : &members_[i].value;
}

Value& Object::set(std::string key, Value value) {
  size_t i = index_of(key);
  if (i != kNpos) {
    members_[i].value = std::move(value);
    return members_[i].value;
  }
  members_.push_back(Member{std::move(key), std::move(value)});
  if (index_) {
    index_->emplace(members_.back().key, members_.size() - 1);
  } else if (members_.size() >= kIndexThreshold) {
    rebuild_index();
  }
  return members_.back().value;
}

Value& Object::operator[](std::string_view key) {
  size_t i = index_of(key);
  if (i != kNpos) return members_[i].value;
  return set(std::string(key), Value());
}

bool Object::erase(std::string_view key) {
  size_t i = index_of(key);
  if (i == kNpos) return false;
  members_.erase(members_.begin() + static_cast<std::ptrdiff_t>(i));
  index_.reset();
  if (members_.size() >= kIndexThreshold) rebuild_index();
  return true;
}

void Object::clear() {
  members_.clear();
  index_.reset();
}

void Object::reserve(size_t n) { members_.reserve(n); }

// ---------------------------------------------------------------------------------------------------------------
// Value

Value::Value() noexcept : v_(nullptr) {}
Value::Value(std::nullptr_t) noexcept : v_(nullptr) {}
Value::Value(bool b) : v_(b) {}
Value::Value(double d) : v_(d) {}
Value::Value(const char* s) : v_(std::string(s ? s : "")) {}
Value::Value(std::string s) : v_(std::move(s)) {}
Value::Value(std::string_view s) : v_(std::string(s)) {}
Value::Value(Array a) : v_(std::move(a)) {}
Value::Value(Object o) : v_(std::move(o)) {}
Value::Value(const Value&) = default;
Value::Value(Value&&) noexcept = default;
Value& Value::operator=(const Value&) = default;
Value& Value::operator=(Value&&) noexcept = default;
Value::~Value() = default;

void Value::set_int(int64_t v) { v_ = v; }
void Value::set_uint(uint64_t v) {
  if (v <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
    v_ = static_cast<int64_t>(v);
  } else {
    v_ = v;
  }
}

Value Value::array() { return Value(Array{}); }
Value Value::object() { return Value(Object{}); }

Value Value::object(std::initializer_list<std::pair<std::string, Value>> members) {
  Object o;
  o.reserve(members.size());
  for (const auto& m : members) o.set(m.first, m.second);
  return Value(std::move(o));
}

Value Value::array(std::initializer_list<Value> items) { return Value(Array(items)); }

Type Value::type() const { return static_cast<Type>(v_.index()); }

[[noreturn]] static void type_error(const char* wanted, Type got) {
  fail("json: expected %s, got %s", wanted, type_name(got));
}

bool Value::as_bool() const {
  if (const bool* p = std::get_if<bool>(&v_)) return *p;
  type_error("boolean", type());
}

int64_t Value::as_int() const {
  if (const int64_t* p = std::get_if<int64_t>(&v_)) return *p;
  if (std::holds_alternative<uint64_t>(v_)) fail("json: integer out of int64 range");
  if (const double* d = std::get_if<double>(&v_)) {
    if (std::isfinite(*d) && *d == std::floor(*d) && *d >= -9223372036854775808.0 && *d < 9223372036854775808.0) {
      return static_cast<int64_t>(*d);
    }
    fail("json: number %g is not an integer in int64 range", *d);
  }
  type_error("integer", type());
}

uint64_t Value::as_uint() const {
  if (const int64_t* p = std::get_if<int64_t>(&v_)) {
    if (*p < 0) fail("json: negative integer where unsigned expected");
    return static_cast<uint64_t>(*p);
  }
  if (const uint64_t* u = std::get_if<uint64_t>(&v_)) return *u;
  if (const double* d = std::get_if<double>(&v_)) {
    if (std::isfinite(*d) && *d == std::floor(*d) && *d >= 0 && *d < 18446744073709551616.0) {
      return static_cast<uint64_t>(*d);
    }
    fail("json: number %g is not an unsigned integer in range", *d);
  }
  type_error("integer", type());
}

double Value::as_double() const {
  if (const double* d = std::get_if<double>(&v_)) return *d;
  if (const int64_t* p = std::get_if<int64_t>(&v_)) return static_cast<double>(*p);
  if (const uint64_t* u = std::get_if<uint64_t>(&v_)) return static_cast<double>(*u);
  type_error("number", type());
}

const std::string& Value::as_string() const {
  if (const std::string* p = std::get_if<std::string>(&v_)) return *p;
  type_error("string", type());
}
std::string& Value::as_string() {
  if (std::string* p = std::get_if<std::string>(&v_)) return *p;
  type_error("string", type());
}
const Array& Value::as_array() const {
  if (const Array* p = std::get_if<Array>(&v_)) return *p;
  type_error("array", type());
}
Array& Value::as_array() {
  if (Array* p = std::get_if<Array>(&v_)) return *p;
  type_error("array", type());
}
const Object& Value::as_object() const {
  if (const Object* p = std::get_if<Object>(&v_)) return *p;
  type_error("object", type());
}
Object& Value::as_object() {
  if (Object* p = std::get_if<Object>(&v_)) return *p;
  type_error("object", type());
}

const Value* Value::find(std::string_view key) const {
  const Object* o = std::get_if<Object>(&v_);
  return o ? o->find(key) : nullptr;
}
Value* Value::find(std::string_view key) {
  Object* o = std::get_if<Object>(&v_);
  return o ? o->find(key) : nullptr;
}

static const Value& null_value() {
  static const Value n;
  return n;
}

const Value& Value::operator[](std::string_view key) const {
  const Value* p = find(key);
  return p ? *p : null_value();
}

const Value& Value::at(size_t i) const {
  const Array& a = as_array();
  if (i >= a.size()) fail("json: array index %zu out of range (size %zu)", i, a.size());
  return a[i];
}
Value& Value::at(size_t i) {
  Array& a = as_array();
  if (i >= a.size()) fail("json: array index %zu out of range (size %zu)", i, a.size());
  return a[i];
}

size_t Value::size() const {
  if (const Array* a = std::get_if<Array>(&v_)) return a->size();
  if (const Object* o = std::get_if<Object>(&v_)) return o->size();
  return 0;
}

Value& Value::set(std::string key, Value v) {
  if (is_null()) v_ = Object{};
  return as_object().set(std::move(key), std::move(v));
}

Value& Value::push_back(Value v) {
  if (is_null()) v_ = Array{};
  Array& a = as_array();
  a.push_back(std::move(v));
  return a.back();
}

// Wrong-kind errors name the key: "json: key 'max_tokens': expected integer, got string".
template <typename F>
static auto with_key(std::string_view key, F&& f) -> decltype(f()) {
  try {
    return f();
  } catch (const ParseError&) {
    throw;
  } catch (const Error& e) {
    throw Error("key '" + std::string(key) + "': " + e.what());
  }
}

std::string Value::get_string(std::string_view key, std::string fallback) const {
  const Value* p = find(key);
  if (!p || p->is_null()) return fallback;
  return with_key(key, [&] { return p->as_string(); });
}

int64_t Value::get_int(std::string_view key, int64_t fallback) const {
  const Value* p = find(key);
  if (!p || p->is_null()) return fallback;
  return with_key(key, [&] { return p->as_int(); });
}

double Value::get_double(std::string_view key, double fallback) const {
  const Value* p = find(key);
  if (!p || p->is_null()) return fallback;
  return with_key(key, [&] { return p->as_double(); });
}

bool Value::get_bool(std::string_view key, bool fallback) const {
  const Value* p = find(key);
  if (!p || p->is_null()) return fallback;
  return with_key(key, [&] { return p->as_bool(); });
}

const Array& Value::get_array(std::string_view key) const {
  static const Array empty;
  const Value* p = find(key);
  if (!p || p->is_null()) return empty;
  return with_key(key, [&]() -> const Array& { return p->as_array(); });
}

const Value& Value::get_object(std::string_view key) const {
  const Value* p = find(key);
  if (!p || p->is_null()) return null_value();
  with_key(key, [&] {
    if (!p->is_object()) type_error("object", p->type());
    return 0;
  });
  return *p;
}

bool operator==(const Value& a, const Value& b) {
  if (a.is_number() && b.is_number()) {
    if (a.is_integer() && b.is_integer()) {
      if (a.type() != b.type()) return false;   // Int vs UInt can never be equal (UInt is above INT64_MAX)
      return a.type() == Type::Int ? a.as_int() == b.as_int() : a.as_uint() == b.as_uint();
    }
    return a.as_double() == b.as_double();
  }
  if (a.type() != b.type()) return false;
  switch (a.type()) {
    case Type::Null: return true;
    case Type::Bool: return a.as_bool() == b.as_bool();
    case Type::String: return a.as_string() == b.as_string();
    case Type::Array: {
      const Array& x = a.as_array();
      const Array& y = b.as_array();
      if (x.size() != y.size()) return false;
      for (size_t i = 0; i < x.size(); ++i) {
        if (!(x[i] == y[i])) return false;
      }
      return true;
    }
    case Type::Object: {
      const Object& x = a.as_object();
      const Object& y = b.as_object();
      if (x.size() != y.size()) return false;
      for (const auto& m : x) {
        const Value* o = y.find(m.key);
        if (!o || !(m.value == *o)) return false;
      }
      return true;
    }
    default: return false;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// UTF-8

// Length of the well-formed UTF-8 sequence starting at s[i] (1..4), or 0 when it is malformed or truncated.
static size_t utf8_seq_len(const unsigned char* s, size_t i, size_t n) {
  unsigned char c = s[i];
  if (c < 0x80) return 1;
  size_t len;
  unsigned char lo = 0x80, hi = 0xBF;
  if (c >= 0xC2 && c <= 0xDF) {
    len = 2;
  } else if (c >= 0xE0 && c <= 0xEF) {
    len = 3;
    if (c == 0xE0) lo = 0xA0;
    if (c == 0xED) hi = 0x9F;   // no UTF-16 surrogates
  } else if (c >= 0xF0 && c <= 0xF4) {
    len = 4;
    if (c == 0xF0) lo = 0x90;
    if (c == 0xF4) hi = 0x8F;   // nothing above U+10FFFF
  } else {
    return 0;
  }
  if (i + len > n) return 0;
  if (s[i + 1] < lo || s[i + 1] > hi) return 0;
  for (size_t k = 2; k < len; ++k) {
    if ((s[i + k] & 0xC0) != 0x80) return 0;
  }
  return len;
}

bool valid_utf8(std::string_view sv) {
  const auto* s = reinterpret_cast<const unsigned char*>(sv.data());
  size_t n = sv.size(), i = 0;
  while (i < n) {
    if (s[i] < 0x80) {
      ++i;
      continue;
    }
    size_t l = utf8_seq_len(s, i, n);
    if (!l) return false;
    i += l;
  }
  return true;
}

std::string sanitize_utf8(std::string_view sv) {
  if (valid_utf8(sv)) return std::string(sv);
  std::string out;
  out.reserve(sv.size() + 8);
  const auto* s = reinterpret_cast<const unsigned char*>(sv.data());
  size_t n = sv.size(), i = 0;
  while (i < n) {
    size_t l = s[i] < 0x80 ? 1 : utf8_seq_len(s, i, n);
    if (!l) {
      out += "\xEF\xBF\xBD";
      ++i;
    } else {
      out.append(sv.data() + i, l);
      i += l;
    }
  }
  return out;
}

static void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Parser

namespace {

class Parser {
 public:
  Parser(std::string_view text, const ParseOptions& opt)
      : p_(text.data()), begin_(text.data()), end_(text.data() + text.size()),
        max_depth_(std::min<size_t>(opt.max_depth, 2048)) {}

  Value run() {
    skip_ws();
    if (p_ == end_) error("empty input, expected a value");
    Value v = parse_value(0);
    skip_ws();
    if (p_ != end_) error("unexpected data after the value");
    return v;
  }

 private:
  [[noreturn]] void error(const std::string& msg) const { error_at(static_cast<size_t>(p_ - begin_), msg); }
  [[noreturn]] void error_at(size_t off, const std::string& msg) const {
    throw ParseError(strf("json parse error at byte %zu: %s", off, msg.c_str()), off);
  }

  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }

  Value parse_value(size_t depth) {
    if (p_ == end_) error("unexpected end of input, expected a value");
    switch (*p_) {
      case '{': return parse_object(depth);
      case '[': return parse_array(depth);
      case '"': return Value(parse_string());
      case 't': expect_word("true"); return Value(true);
      case 'f': expect_word("false"); return Value(false);
      case 'n': expect_word("null"); return Value(nullptr);
      default:
        if (*p_ == '-' || (*p_ >= '0' && *p_ <= '9')) return parse_number();
        error(strf("unexpected character '%s'", printable(*p_).c_str()));
    }
  }

  static std::string printable(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    if (u >= 0x20 && u < 0x7f) return std::string(1, c);
    return strf("\\x%02x", u);
  }

  void expect_word(const char* w) {
    size_t n = std::strlen(w);
    if (static_cast<size_t>(end_ - p_) < n || std::memcmp(p_, w, n) != 0) {
      error(strf("invalid literal, expected '%s'", w));
    }
    p_ += n;
    // "truex" is an error at the 'x' (it can never be valid after a value)
  }

  Value parse_array(size_t depth) {
    if (depth + 1 > max_depth_) error(strf("nesting deeper than %zu", max_depth_));
    ++p_;   // [
    Array a;
    skip_ws();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return Value(std::move(a));
    }
    for (;;) {
      skip_ws();
      a.push_back(parse_value(depth + 1));
      skip_ws();
      if (p_ == end_) error("unterminated array");
      if (*p_ == ',') {
        ++p_;
        skip_ws();
        if (p_ < end_ && *p_ == ']') error("trailing comma in array");
        continue;
      }
      if (*p_ == ']') {
        ++p_;
        return Value(std::move(a));
      }
      error("expected ',' or ']' in array");
    }
  }

  Value parse_object(size_t depth) {
    if (depth + 1 > max_depth_) error(strf("nesting deeper than %zu", max_depth_));
    ++p_;   // {
    Object o;
    skip_ws();
    if (p_ < end_ && *p_ == '}') {
      ++p_;
      return Value(std::move(o));
    }
    for (;;) {
      skip_ws();
      if (p_ == end_) error("unterminated object");
      if (*p_ != '"') error("expected a string key in object");
      std::string key = parse_string();
      skip_ws();
      if (p_ == end_ || *p_ != ':') error("expected ':' after object key");
      ++p_;
      skip_ws();
      Value v = parse_value(depth + 1);
      o.set(std::move(key), std::move(v));
      skip_ws();
      if (p_ == end_) error("unterminated object");
      if (*p_ == ',') {
        ++p_;
        skip_ws();
        if (p_ < end_ && *p_ == '}') error("trailing comma in object");
        continue;
      }
      if (*p_ == '}') {
        ++p_;
        return Value(std::move(o));
      }
      error("expected ',' or '}' in object");
    }
  }

  uint32_t parse_hex4() {
    if (end_ - p_ < 4) error("truncated \\u escape");
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      char c = p_[i];
      uint32_t d;
      if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
      else error_at(static_cast<size_t>(p_ + i - begin_), "invalid hex digit in \\u escape");
      v = v * 16 + d;
    }
    p_ += 4;
    return v;
  }

  std::string parse_string() {
    ++p_;   // opening quote
    std::string out;
    for (;;) {
      // fast path: copy the run of plain ASCII bytes
      const char* run = p_;
      while (p_ < end_) {
        unsigned char c = static_cast<unsigned char>(*p_);
        if (c == '"' || c == '\\' || c < 0x20 || c >= 0x80) break;
        ++p_;
      }
      out.append(run, static_cast<size_t>(p_ - run));
      if (p_ == end_) error("unterminated string");
      unsigned char c = static_cast<unsigned char>(*p_);
      if (c == '"') {
        ++p_;
        return out;
      }
      if (c < 0x20) error(strf("unescaped control character 0x%02x in string", c));
      if (c >= 0x80) {
        size_t l = utf8_seq_len(reinterpret_cast<const unsigned char*>(p_), 0, static_cast<size_t>(end_ - p_));
        if (!l) error("invalid UTF-8 in string");
        out.append(p_, l);
        p_ += l;
        continue;
      }
      // backslash
      ++p_;
      if (p_ == end_) error("unterminated string");
      char e = *p_++;
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          size_t esc_at = static_cast<size_t>(p_ - begin_) - 2;
          uint32_t cp = parse_hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
              p_ += 2;
              uint32_t lo = parse_hex4();
              if (lo < 0xDC00 || lo > 0xDFFF) error_at(esc_at, "high surrogate not followed by a low surrogate");
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            } else {
              error_at(esc_at, "lone high surrogate in \\u escape");
            }
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            error_at(esc_at, "lone low surrogate in \\u escape");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          error_at(static_cast<size_t>(p_ - begin_) - 1, strf("invalid escape '\\%s'", printable(e).c_str()));
      }
    }
  }

  Value parse_number() {
    const char* start = p_;
    bool neg = false;
    if (*p_ == '-') {
      neg = true;
      ++p_;
    }
    if (p_ == end_) error("lone '-'");
    if (*p_ == '0') {
      ++p_;
      if (p_ < end_ && *p_ >= '0' && *p_ <= '9') error("leading zero in number");
    } else if (*p_ >= '1' && *p_ <= '9') {
      while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    } else {
      error("invalid number: digit expected after '-'");
    }
    bool is_float = false;
    if (p_ < end_ && *p_ == '.') {
      is_float = true;
      ++p_;
      if (p_ == end_ || *p_ < '0' || *p_ > '9') error("invalid number: digit expected after '.'");
      while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    }
    if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
      is_float = true;
      ++p_;
      if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
      if (p_ == end_ || *p_ < '0' || *p_ > '9') error("invalid number: digit expected in exponent");
      while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
    }
    if (!is_float) {
      if (neg && p_ - start == 2 && start[1] == '0') return Value(-0.0);   // "-0" keeps its sign
      int64_t i;
      auto r = std::from_chars(start, p_, i);
      if (r.ec == std::errc() && r.ptr == p_) return Value(i);
      if (!neg) {
        uint64_t u;
        auto r2 = std::from_chars(start, p_, u);
        if (r2.ec == std::errc() && r2.ptr == p_) return Value(u);
      }
      // beyond 64 bits: falls through to a double
    }
    double d;
    auto r = std::from_chars(start, p_, d);
    if (r.ec == std::errc() && r.ptr == p_) return Value(d);
    if (r.ec == std::errc::result_out_of_range) {
      std::string tok(start, p_);
      d = std::strtod(tok.c_str(), nullptr);   // C locale (the engine never calls setlocale)
      if (std::isinf(d)) error_at(static_cast<size_t>(start - begin_), "number out of range");
      return Value(d);   // underflow to zero / denormal
    }
    error_at(static_cast<size_t>(start - begin_), "invalid number");
  }

  const char* p_;
  const char* begin_;
  const char* end_;
  size_t max_depth_;
};

}  // namespace

Value parse(std::string_view text, const ParseOptions& opt) { return Parser(text, opt).run(); }

std::optional<Value> try_parse(std::string_view text, std::string* error, const ParseOptions& opt) {
  try {
    return Parser(text, opt).run();
  } catch (const Error& e) {
    if (error) *error = e.what();
    return std::nullopt;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Writer

static void append_u_escape(std::string& out, uint32_t u) {
  static const char hex[] = "0123456789abcdef";
  out += "\\u";
  out += hex[(u >> 12) & 15];
  out += hex[(u >> 8) & 15];
  out += hex[(u >> 4) & 15];
  out += hex[u & 15];
}

void write_string(std::string& out, std::string_view sv, bool ascii) {
  static const char hex[] = "0123456789abcdef";
  out += '"';
  const auto* s = reinterpret_cast<const unsigned char*>(sv.data());
  size_t n = sv.size(), i = 0, run = 0;
  auto flush = [&](size_t upto) {
    if (upto > run) out.append(sv.data() + run, upto - run);
  };
  while (i < n) {
    unsigned char c = s[i];
    if (c >= 0x20 && c != '"' && c != '\\' && c < 0x80) {
      ++i;
      continue;
    }
    if (c >= 0x80) {
      size_t l = utf8_seq_len(s, i, n);
      if (l && !ascii) {
        i += l;
        continue;
      }
      flush(i);
      if (!l) {
        if (ascii) append_u_escape(out, 0xFFFD);
        else out += "\xEF\xBF\xBD";
        ++i;
      } else {
        uint32_t cp = l == 2   ? ((c & 0x1Fu) << 6) | (s[i + 1] & 0x3Fu)
                      : l == 3 ? ((c & 0x0Fu) << 12) | ((s[i + 1] & 0x3Fu) << 6) | (s[i + 2] & 0x3Fu)
                               : ((c & 0x07u) << 18) | ((s[i + 1] & 0x3Fu) << 12) | ((s[i + 2] & 0x3Fu) << 6) | (s[i + 3] & 0x3Fu);
        if (cp >= 0x10000) {
          cp -= 0x10000;
          append_u_escape(out, 0xD800 + (cp >> 10));
          append_u_escape(out, 0xDC00 + (cp & 0x3FF));
        } else {
          append_u_escape(out, cp);
        }
        i += l;
      }
      run = i;
      continue;
    }
    flush(i);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        out += "\\u00";
        out += hex[c >> 4];
        out += hex[c & 15];
    }
    ++i;
    run = i;
  }
  flush(n);
  out += '"';
}

static void write_double(std::string& out, double d) {
  if (!std::isfinite(d)) {
    out += "null";
    return;
  }
  char buf[64];
  auto r = std::to_chars(buf, buf + sizeof(buf), d);
  std::string_view t(buf, static_cast<size_t>(r.ptr - buf));
  out.append(t);
  if (t.find_first_of(".eE") == std::string_view::npos) out += ".0";
}

static void write_int(std::string& out, int64_t v) {
  char buf[32];
  auto r = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, static_cast<size_t>(r.ptr - buf));
}

static void write_uint(std::string& out, uint64_t v) {
  char buf[32];
  auto r = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, static_cast<size_t>(r.ptr - buf));
}

static void newline(std::string& out, int indent, size_t level) {
  out += '\n';
  out.append(static_cast<size_t>(indent) * level, ' ');
}

static void dump_value(std::string& out, const Value& v, int indent, bool ascii, size_t level) {
  if (level > 1000) fail("json: refusing to write a value nested deeper than 1000");
  switch (v.type()) {
    case Type::Null: out += "null"; break;
    case Type::Bool: out += v.as_bool() ? "true" : "false"; break;
    case Type::Int: write_int(out, v.as_int()); break;
    case Type::UInt: write_uint(out, v.as_uint()); break;
    case Type::Double: write_double(out, v.as_double()); break;
    case Type::String: write_string(out, v.as_string(), ascii); break;
    case Type::Array: {
      const Array& a = v.as_array();
      if (a.empty()) {
        out += "[]";
        break;
      }
      out += '[';
      bool first = true;
      for (const Value& x : a) {
        if (!first) out += ',';
        first = false;
        if (indent >= 0) newline(out, indent, level + 1);
        dump_value(out, x, indent, ascii, level + 1);
      }
      if (indent >= 0) newline(out, indent, level);
      out += ']';
      break;
    }
    case Type::Object: {
      const Object& o = v.as_object();
      if (o.empty()) {
        out += "{}";
        break;
      }
      out += '{';
      bool first = true;
      for (const auto& m : o) {
        if (!first) out += ',';
        first = false;
        if (indent >= 0) newline(out, indent, level + 1);
        write_string(out, m.key, ascii);
        out += indent >= 0 ? ": " : ":";
        dump_value(out, m.value, indent, ascii, level + 1);
      }
      if (indent >= 0) newline(out, indent, level);
      out += '}';
      break;
    }
  }
}

void dump_to(std::string& out, const Value& v, int indent, bool ascii) { dump_value(out, v, indent, ascii, 0); }

std::string dump(const Value& v, int indent, bool ascii) {
  std::string out;
  dump_value(out, v, indent, ascii, 0);
  return out;
}

}  // namespace rue::json
