// Radeon Ultra Engine: small strict JSON value type, parser and writer.
//
//  * Objects keep insertion order; a duplicate key replaces the value and keeps the first position.
//  * Numbers: integers are exact (int64, or uint64 above INT64_MAX); anything with '.', 'e' or beyond 64 bits is a
//    double. Doubles are written with the shortest text that parses back to the same value, and always look like
//    doubles ("1.0", not "1"), so Int and Double survive a round trip as the same kind.
//  * Parser: RFC 8259 and nothing more (no comments, trailing commas, NaN, leading zeros, BOM). Invalid UTF-8,
//    lone \u surrogates and nesting deeper than ParseOptions::max_depth are errors. Errors are ParseError
//    (a rue::Error) and carry the byte offset.
//  * Writer: never emits invalid JSON. Invalid UTF-8 in a string becomes U+FFFD, NaN and infinity become null.
//
// Thread safety: const access of a Value from several threads is fine.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "common/common.hpp"

namespace rue::json {

class Value;

class ParseError : public Error {
 public:
  ParseError(const std::string& what, size_t offset) : Error(what), offset_(offset) {}
  size_t offset() const { return offset_; }

 private:
  size_t offset_;
};

struct ParseOptions {
  size_t max_depth = 128;   // nesting of arrays/objects; clamped to 2048
};

enum class Type { Null, Bool, Int, UInt, Double, String, Array, Object };
const char* type_name(Type t);

using Array = std::vector<Value>;

class Object {
 public:
  struct Member;                       // { std::string key; Value value; }
  using Members = std::vector<Member>;
  using iterator = Members::iterator;
  using const_iterator = Members::const_iterator;

  Object();
  ~Object();
  Object(const Object&);
  Object(Object&&) noexcept;
  Object& operator=(const Object&);
  Object& operator=(Object&&) noexcept;

  size_t size() const;
  bool empty() const;
  iterator begin();
  iterator end();
  const_iterator begin() const;
  const_iterator end() const;

  const Value* find(std::string_view key) const;
  Value* find(std::string_view key);
  Value& operator[](std::string_view key);              // inserts null when missing
  Value& set(std::string key, Value value);             // replaces in place or appends
  bool erase(std::string_view key);
  void clear();
  void reserve(size_t n);

 private:
  size_t index_of(std::string_view key) const;          // npos when missing
  void rebuild_index();
  Members members_;
  std::unique_ptr<std::unordered_map<std::string, size_t>> index_;   // only for large objects
};

class Value {
 public:
  Value() noexcept;
  Value(std::nullptr_t) noexcept;
  Value(bool b);
  template <typename T>
    requires(std::is_integral_v<T> && !std::is_same_v<T, bool>)
  Value(T v) {
    if constexpr (std::is_signed_v<T>) {
      set_int(static_cast<int64_t>(v));
    } else {
      set_uint(static_cast<uint64_t>(v));
    }
  }
  Value(double d);
  Value(const char* s);
  Value(std::string s);
  Value(std::string_view s);
  Value(Array a);
  Value(Object o);

  Value(const Value&);
  Value(Value&&) noexcept;
  Value& operator=(const Value&);
  Value& operator=(Value&&) noexcept;
  ~Value();

  static Value array();
  static Value object();
  static Value object(std::initializer_list<std::pair<std::string, Value>> members);
  static Value array(std::initializer_list<Value> items);

  Type type() const;
  bool is_null() const { return type() == Type::Null; }
  bool is_bool() const { return type() == Type::Bool; }
  bool is_integer() const { return type() == Type::Int || type() == Type::UInt; }
  bool is_number() const { return is_integer() || type() == Type::Double; }
  bool is_string() const { return type() == Type::String; }
  bool is_array() const { return type() == Type::Array; }
  bool is_object() const { return type() == Type::Object; }

  // Strict accessors: throw rue::Error naming both types when the kind does not fit.
  bool as_bool() const;
  int64_t as_int() const;       // integer kinds, or a double that is exactly an integer in range
  uint64_t as_uint() const;
  double as_double() const;     // any number (64-bit integers may round)
  const std::string& as_string() const;
  std::string& as_string();
  const Array& as_array() const;
  Array& as_array();
  const Object& as_object() const;
  Object& as_object();

  // Lookup. find() is null when this is not an object or the key is missing.
  const Value* find(std::string_view key) const;
  Value* find(std::string_view key);
  bool contains(std::string_view key) const { return find(key) != nullptr; }
  const Value& operator[](std::string_view key) const;   // a null Value when missing / not an object
  const Value& at(size_t i) const;                       // throws when not an array or out of range
  Value& at(size_t i);
  size_t size() const;                                   // array or object element count, else 0

  Value& set(std::string key, Value v);                  // this must be an object (or null: becomes one)
  Value& push_back(Value v);                             // this must be an array (or null: becomes one)

  // Accessors with defaults: a missing key or an explicit null gives the fallback; a value of the wrong kind
  // throws rue::Error (so a request with "max_tokens": "x" is an error, not a silent default).
  std::string get_string(std::string_view key, std::string fallback = {}) const;
  int64_t get_int(std::string_view key, int64_t fallback = 0) const;
  double get_double(std::string_view key, double fallback = 0) const;
  bool get_bool(std::string_view key, bool fallback = false) const;
  const Array& get_array(std::string_view key) const;     // empty array when missing
  const Value& get_object(std::string_view key) const;    // null Value when missing; throws if present and not object

  // Equality: objects ignore member order; 1 == 1.0.
  friend bool operator==(const Value& a, const Value& b);
  friend bool operator!=(const Value& a, const Value& b) { return !(a == b); }

 private:
  void set_int(int64_t v);
  void set_uint(uint64_t v);
  using Storage = std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object>;
  Storage v_;
};

struct Object::Member {
  std::string key;
  Value value;
};

inline size_t Object::size() const { return members_.size(); }
inline bool Object::empty() const { return members_.empty(); }
inline Object::iterator Object::begin() { return members_.begin(); }
inline Object::iterator Object::end() { return members_.end(); }
inline Object::const_iterator Object::begin() const { return members_.begin(); }
inline Object::const_iterator Object::end() const { return members_.end(); }

// Parsing. parse() throws ParseError; try_parse() returns nullopt and fills *error ("... at byte N").
Value parse(std::string_view text, const ParseOptions& opt = {});
std::optional<Value> try_parse(std::string_view text, std::string* error = nullptr, const ParseOptions& opt = {});

// Writing. indent < 0: compact; otherwise that many spaces per level.
// ascii: write every non-ASCII character as \uXXXX (surrogate pairs above U+FFFF) instead of raw UTF-8.
std::string dump(const Value& v, int indent = -1, bool ascii = false);
void dump_to(std::string& out, const Value& v, int indent = -1, bool ascii = false);
void write_string(std::string& out, std::string_view s, bool ascii = false);   // quoted + escaped, invalid UTF-8 -> U+FFFD

bool valid_utf8(std::string_view s);
std::string sanitize_utf8(std::string_view s);              // invalid bytes -> U+FFFD

}  // namespace rue::json
