// Minimal JSON reader for the policy tools (trace lines, gen.json, cost tables). Header only, no dependencies; numbers are doubles,
// objects keep insertion order. Not a general-purpose parser: it accepts what these tools write and rejects the rest with rue::Error.
#pragma once

#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "common/common.hpp"

namespace rue::draft {

struct JV {
  enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
  double num = 0;
  bool b = false;
  std::string str;
  std::vector<JV> arr;
  std::vector<std::pair<std::string, JV>> obj;

  const JV* get(const std::string& k) const {
    for (const auto& kv : obj)
      if (kv.first == k) return &kv.second;
    return nullptr;
  }
  double number(const std::string& k, double d) const {
    const JV* v = get(k);
    return v && v->type == Num ? v->num : d;
  }
  std::vector<int32_t> ints() const {
    std::vector<int32_t> r;
    r.reserve(arr.size());
    for (const auto& e : arr) r.push_back(static_cast<int32_t>(e.num));
    return r;
  }
  std::vector<double> doubles() const {
    std::vector<double> r;
    r.reserve(arr.size());
    for (const auto& e : arr) r.push_back(e.num);
    return r;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s) {}
  JV parse() {
    JV v = value();
    ws();
    if (i_ != s_.size()) fail("json: trailing characters at %zu", i_);
    return v;
  }

 private:
  const std::string& s_;
  size_t i_ = 0;
  void ws() {
    while (i_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[i_]))) ++i_;
  }
  char peek() {
    ws();
    if (i_ >= s_.size()) fail("json: unexpected end");
    return s_[i_];
  }
  JV value() {
    const char c = peek();
    JV v;
    if (c == '{') {
      ++i_;
      v.type = JV::Obj;
      if (peek() == '}') { ++i_; return v; }
      for (;;) {
        JV k = value();
        if (k.type != JV::Str) fail("json: object key must be a string");
        if (peek() != ':') fail("json: ':' expected at %zu", i_);
        ++i_;
        v.obj.emplace_back(k.str, value());
        const char d = peek();
        ++i_;
        if (d == '}') break;
        if (d != ',') fail("json: ',' or '}' expected at %zu", i_);
      }
    } else if (c == '[') {
      ++i_;
      v.type = JV::Arr;
      if (peek() == ']') { ++i_; return v; }
      for (;;) {
        v.arr.push_back(value());
        const char d = peek();
        ++i_;
        if (d == ']') break;
        if (d != ',') fail("json: ',' or ']' expected at %zu", i_);
      }
    } else if (c == '"') {
      ++i_;
      v.type = JV::Str;
      while (i_ < s_.size() && s_[i_] != '"') {
        if (s_[i_] == '\\' && i_ + 1 < s_.size()) ++i_;
        v.str.push_back(s_[i_++]);
      }
      if (i_ >= s_.size()) fail("json: unterminated string");
      ++i_;
    } else if (s_.compare(i_, 4, "true") == 0) {
      i_ += 4; v.type = JV::Bool; v.b = true;
    } else if (s_.compare(i_, 5, "false") == 0) {
      i_ += 5; v.type = JV::Bool; v.b = false;
    } else if (s_.compare(i_, 4, "null") == 0) {
      i_ += 4;
    } else {
      char* e = nullptr;
      v.type = JV::Num;
      v.num = std::strtod(s_.c_str() + i_, &e);
      if (e == s_.c_str() + i_) fail("json: bad value at %zu", i_);
      i_ = static_cast<size_t>(e - s_.c_str());
    }
    return v;
  }
};

inline JV parse_json(const std::string& s) { return JsonParser(s).parse(); }

}  // namespace rue::draft
