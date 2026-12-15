// Unit test for rue_json: nasty-input table, number exactness, strings, writer, accessors, mutation fuzz.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

#include "json/json.hpp"

using rue::json::Value;

static int g_bad = 0;
static int g_checks = 0;
#define CHECK(cond)                                                      \
  do {                                                                   \
    ++g_checks;                                                          \
    if (!(cond)) {                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_bad;                                                           \
    }                                                                    \
  } while (0)

static std::string compact(const char* text) { return rue::json::dump(rue::json::parse(text)); }

// Input that must be rejected, with the byte offset the error must report.
struct Bad {
  const char* text;
  long offset;   // -1 = do not check
  const char* note;
};

static void test_rejects() {
  const Bad bad[] = {
      {"", 0, "empty"},
      {"   ", 3, "only whitespace"},
      {"{", 1, "unterminated object"},
      {"[", 1, "unterminated array"},
      {"[1,]", 3, "trailing comma array"},
      {"{\"a\":1,}", 7, "trailing comma object"},
      {"[1 2]", 3, "missing comma"},
      {"{\"a\" 1}", 5, "missing colon"},
      {"{a:1}", 1, "unquoted key"},
      {"{'a':1}", 1, "single quotes"},
      {"[1]]", 3, "extra close"},
      {"[1] x", 4, "trailing garbage"},
      {"nul", 0, "truncated literal"},
      {"nulll", 4, "literal plus junk"},
      {"truE", 0, "case"},
      {"NaN", 0, "NaN"},
      {"Infinity", 0, "Infinity"},
      {"-Infinity", -1, "-Infinity"},
      {"+1", 0, "plus sign"},
      {"01", 1, "leading zero"},
      {"-01", 2, "negative leading zero"},
      {"00", 1, "double zero"},
      {"1.", 2, "dot without digit"},
      {".5", 0, "leading dot"},
      {"1e", 2, "exponent without digit"},
      {"1e+", 3, "exponent sign without digit"},
      {"-", 1, "lone minus"},
      {"--1", 1, "double minus"},
      {"0x10", 1, "hex"},
      {"1e999", 0, "double overflow"},
      {"-1e999", 0, "negative double overflow"},
      {"\"abc", 4, "unterminated string"},
      {"\"a\nb\"", 2, "raw newline in string"},
      {"\"a\tb\"", 2, "raw tab in string"},
      {"\"\x01\"", 1, "raw control character"},
      {"\"\\x41\"", 2, "bad escape"},
      {"\"\\u12\"", -1, "short \\u"},
      {"\"\\u12G4\"", 5, "bad hex digit"},
      {"\"\\ud800\"", 1, "lone high surrogate"},
      {"\"\\udc00\"", 1, "lone low surrogate"},
      {"\"\\ud800\\u0041\"", 1, "high surrogate then non-surrogate"},
      {"\"\\ud800x\"", 1, "high surrogate then char"},
      {"\"\\udbff\\udbff\"", 1, "two high surrogates"},
      {"\"\xff\"", 1, "invalid UTF-8 byte 0xff"},
      {"\"\xc0\xaf\"", 1, "overlong 2-byte"},
      {"\"\xe0\x80\xaf\"", 1, "overlong 3-byte"},
      {"\"\xf0\x80\x80\xaf\"", 1, "overlong 4-byte"},
      {"\"\xed\xa0\x80\"", 1, "UTF-8 encoded surrogate"},
      {"\"\xf4\x90\x80\x80\"", 1, "above U+10FFFF"},
      {"\"\xf8\x88\x80\x80\x80\"", 1, "5-byte form"},
      {"\"\xc3\"", 1, "truncated 2-byte"},
      {"\"\xe2\x82\"", 1, "truncated 3-byte"},
      {"\"\x80\"", 1, "lone continuation"},
      {"\"\xc3\x28\"", 1, "bad continuation"},
      {"\xEF\xBB\xBF[]", 0, "byte order mark"},
      {"[\"a\"\x00]", 4, "NUL byte after a string"},
      {"/* c */ 1", 0, "comment"},
      {"// c\n1", 0, "line comment"},
      {"[1,,2]", 3, "double comma"},
      {"{,}", 1, "comma in empty object"},
      {"{\"a\":}", 5, "missing value"},
      {"[\"a\":1]", 4, "colon in array"},
      {"\xc2\xa0[]", 0, "non-breaking space as whitespace"},
      {"\x0b[]", 0, "vertical tab"},
      {"\"abc\\", 5, "backslash at the end"},
  };
  for (const Bad& b : bad) {
    std::string text(b.text, b.text + std::strlen(b.text));
    if (std::strcmp(b.note, "NUL byte after a string") == 0) text = std::string("[\"a\"\0]", 6);
    bool threw = false;
    try {
      rue::json::parse(text);
    } catch (const rue::json::ParseError& e) {
      threw = true;
      if (b.offset >= 0 && e.offset() != static_cast<size_t>(b.offset)) {
        std::fprintf(stderr, "FAIL: %s: offset %zu, wanted %ld (%s)\n", b.note, e.offset(), b.offset, e.what());
        ++g_bad;
      }
      CHECK(std::strstr(e.what(), "byte") != nullptr);
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL: accepted invalid input: %s\n", b.note);
      ++g_bad;
    }
    std::string err;
    CHECK(!rue::json::try_parse(text, &err).has_value());
    CHECK(!err.empty());
  }
}

static void test_accepts() {
  CHECK(compact(" \t\r\n[ ] ") == "[]");
  CHECK(compact("{}") == "{}");
  CHECK(compact("[1,2,3]") == "[1,2,3]");
  CHECK(compact("{\"b\":1,\"a\":2}") == "{\"b\":1,\"a\":2}");   // insertion order kept
  CHECK(compact("true") == "true");
  CHECK(compact("false") == "false");
  CHECK(compact("null") == "null");
  CHECK(compact("\"\"") == "\"\"");
  CHECK(compact("-0") == "-0.0");
  CHECK(compact("0") == "0");
  CHECK(compact("-0.0") == "-0.0");
  CHECK(compact("[[],{}]") == "[[],{}]");
  CHECK(compact("\"\\u0000\"") == "\"\\u0000\"");     // NUL in a string is legal
  CHECK(compact("\"\\/\"") == "\"/\"");
  CHECK(compact("\"\xe2\x82\xac\"") == "\"\xe2\x82\xac\"");   // euro sign passes through
  CHECK(compact("\"\xf0\x9f\x98\x80\"") == "\"\xf0\x9f\x98\x80\"");
  CHECK(compact("{\"a\":1,\"a\":2}") == "{\"a\":2}");        // duplicate: last value wins
  CHECK(compact("{\"a\":1,\"b\":2,\"a\":3}") == "{\"a\":3,\"b\":2}");   // ... at the first position
  CHECK(compact("[true,false,null]") == "[true,false,null]");
  CHECK(compact("1E2") == "100.0");
  CHECK(compact("1e-2") == "0.01");
  CHECK(compact("1.5e300") == "1.5e+300");
  CHECK(compact("1e-999") == "0.0");   // underflow is not an error
}

static void test_numbers() {
  using rue::json::Type;
  Value v = rue::json::parse("[9223372036854775807,-9223372036854775808,9223372036854775808,18446744073709551615,"
                             "18446744073709551616,-9223372036854775809,1.0,1,0.1,123456789012345678]");
  const auto& a = v.as_array();
  CHECK(a[0].type() == Type::Int && a[0].as_int() == std::numeric_limits<int64_t>::max());
  CHECK(a[1].type() == Type::Int && a[1].as_int() == std::numeric_limits<int64_t>::min());
  CHECK(a[2].type() == Type::UInt && a[2].as_uint() == 9223372036854775808ull);
  CHECK(a[3].type() == Type::UInt && a[3].as_uint() == std::numeric_limits<uint64_t>::max());
  CHECK(a[4].type() == Type::Double);                  // beyond 64 bits: a double
  CHECK(a[5].type() == Type::Double);
  CHECK(a[6].type() == Type::Double && a[6].as_double() == 1.0);
  CHECK(a[7].type() == Type::Int);
  CHECK(a[9].as_int() == 123456789012345678ll);        // exact beyond 2^53
  CHECK(rue::json::dump(a[0]) == "9223372036854775807");
  CHECK(rue::json::dump(a[1]) == "-9223372036854775808");
  CHECK(rue::json::dump(a[3]) == "18446744073709551615");
  CHECK(rue::json::dump(a[6]) == "1.0");
  CHECK(rue::json::dump(a[9]) == "123456789012345678");

  // doubles round-trip exactly
  const double samples[] = {0.1, 0.2 + 0.1, 1.0 / 3.0, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
                            123456789.123456789, -1e-7, 100.0, 1e21, 1e22, 4.35, 9007199254740993.0};
  for (double d : samples) {
    std::string t = rue::json::dump(Value(d));
    Value back = rue::json::parse(t);
    CHECK(back.type() == Type::Double);
    CHECK(back.as_double() == d);
  }
  std::mt19937_64 rng(7);
  for (int i = 0; i < 20000; ++i) {
    uint64_t bits = rng();
    double d;
    std::memcpy(&d, &bits, 8);
    if (!std::isfinite(d)) continue;
    Value back = rue::json::parse(rue::json::dump(Value(d)));
    if (back.as_double() != d) {
      std::fprintf(stderr, "FAIL: double %a did not round-trip (%s)\n", d, rue::json::dump(Value(d)).c_str());
      ++g_bad;
      break;
    }
  }
  CHECK(rue::json::parse("-0").as_double() == 0.0 && std::signbit(rue::json::parse("-0").as_double()));
  // non-finite doubles never produce invalid JSON
  CHECK(rue::json::dump(Value(std::nan(""))) == "null");
  CHECK(rue::json::dump(Value(std::numeric_limits<double>::infinity())) == "null");
  CHECK(rue::json::dump(Value(-std::numeric_limits<double>::infinity())) == "null");

  // integer-valued doubles convert to integers; others do not
  CHECK(rue::json::parse("100.0").as_int() == 100);
  CHECK(rue::json::parse("1e3").as_int() == 1000);
  bool threw = false;
  try { rue::json::parse("1.5").as_int(); } catch (const rue::Error&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rue::json::parse("1e30").as_int(); } catch (const rue::Error&) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rue::json::parse("9223372036854775808").as_int(); } catch (const rue::Error&) { threw = true; }
  CHECK(threw);
  CHECK(Value(uint64_t{5}).type() == Type::Int);
  CHECK(Value(uint64_t{18446744073709551615ull}).type() == Type::UInt);
  CHECK(Value(5) == Value(5.0));
  CHECK(Value(5) != Value(6));
  CHECK(rue::json::parse("{\"a\":1,\"b\":2}") == rue::json::parse("{\"b\":2,\"a\":1}"));
}

static void test_strings() {
  // surrogate pairs decode to 4-byte UTF-8
  CHECK(rue::json::parse("\"\\ud83d\\ude00\"").as_string() == "\xf0\x9f\x98\x80");
  CHECK(rue::json::parse("\"\\uD83D\\uDE00\"").as_string() == "\xf0\x9f\x98\x80");
  CHECK(rue::json::parse("\"\\u00e9\\u20ac\"").as_string() == "\xc3\xa9\xe2\x82\xac");
  CHECK(rue::json::parse("\"a\\u0000b\"").as_string() == std::string("a\0b", 3));
  CHECK(rue::json::parse("\"\\b\\f\\n\\r\\t\\\"\\\\\"").as_string() == "\b\f\n\r\t\"\\");
  CHECK(rue::json::parse("\"\\uffff\"").as_string() == "\xef\xbf\xbf");
  CHECK(rue::json::parse("\"\\ud800\\udc00\"").as_string() == "\xf0\x90\x80\x80");       // U+10000
  CHECK(rue::json::parse("\"\\udbff\\udfff\"").as_string() == "\xf4\x8f\xbf\xbf");       // U+10FFFF
  // writer escapes control characters and quotes; the output parses back to the same string
  std::string s;
  for (int c = 0; c < 0x80; ++c) s += static_cast<char>(c);
  s += "\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80";
  std::string text = rue::json::dump(Value(s));
  CHECK(text.find('\n') == std::string::npos);
  CHECK(rue::json::parse(text).as_string() == s);
  CHECK(rue::json::dump(Value("\x1f")) == "\"\\u001f\"");
  CHECK(rue::json::dump(Value("\x7f")) == "\"\x7f\"");
  // invalid UTF-8 given to the writer is replaced, never passed through
  CHECK(rue::json::dump(Value(std::string("a\xff" "b"))) == "\"a\xef\xbf\xbd" "b\"");
  CHECK(rue::json::dump(Value(std::string("\xc3"))) == "\"\xef\xbf\xbd\"");
  CHECK(rue::json::dump(Value(std::string("\xed\xa0\x80"))) == "\"\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\"");
  CHECK(rue::json::valid_utf8("h\xc3\xa9llo"));
  CHECK(!rue::json::valid_utf8("h\xc3llo"));
  CHECK(rue::json::sanitize_utf8("a\x80z") == "a\xef\xbf\xbd" "z");
  // ascii mode: \u escapes with surrogate pairs; parses back to the same string
  {
    std::string u = "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80z\xff";
    std::string a = rue::json::dump(Value(u), -1, true);
    CHECK(a == "\"a\\u00e9\\u20ac\\ud83d\\ude00z\\ufffd\"");
    CHECK(rue::json::parse(a).as_string() == "a\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80z\xef\xbf\xbd");
    CHECK(rue::json::dump(Value::object({{"k\xc3\xa9", "\xf0\x9f\x98\x80"}}), -1, true) == "{\"k\\u00e9\":\"\\ud83d\\ude00\"}");
    std::string all;
    for (uint32_t cp : {0x7fu, 0x80u, 0x7ffu, 0x800u, 0xfffdu, 0xffffu, 0x10000u, 0x10ffffu}) {
      std::string one;
      if (cp < 0x80) one += static_cast<char>(cp);
      else if (cp < 0x800) { one += static_cast<char>(0xC0 | (cp >> 6)); one += static_cast<char>(0x80 | (cp & 0x3F)); }
      else if (cp < 0x10000) { one += static_cast<char>(0xE0 | (cp >> 12)); one += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); one += static_cast<char>(0x80 | (cp & 0x3F)); }
      else { one += static_cast<char>(0xF0 | (cp >> 18)); one += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); one += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); one += static_cast<char>(0x80 | (cp & 0x3F)); }
      CHECK(rue::json::parse(rue::json::dump(Value(one), -1, true)).as_string() == one);
      all += one;
    }
    CHECK(rue::json::parse(rue::json::dump(Value(all), -1, true)).as_string() == all);
  }
  // keys are escaped too
  Value o = Value::object();
  o.set("k\"\n", 1);
  CHECK(rue::json::dump(o) == "{\"k\\\"\\n\":1}");
  // long strings
  std::string big(1 << 20, 'x');
  big[12345] = '"';
  CHECK(rue::json::parse(rue::json::dump(Value(big))).as_string() == big);
}

static void test_depth() {
  auto nest = [](size_t n, char open, char close) {
    return std::string(n, open) + std::string(n, close);
  };
  rue::json::ParseOptions opt;
  opt.max_depth = 64;
  CHECK(rue::json::try_parse(nest(64, '[', ']'), nullptr, opt).has_value());
  std::string err;
  CHECK(!rue::json::try_parse(nest(65, '[', ']'), &err, opt).has_value());
  CHECK(err.find("nesting") != std::string::npos);
  CHECK(rue::json::try_parse(nest(128, '[', ']')).has_value());
  CHECK(!rue::json::try_parse(nest(129, '[', ']')).has_value());
  // 100,000 opening brackets must be rejected cleanly, not blow the stack
  CHECK(!rue::json::try_parse(std::string(100000, '[')).has_value());
  std::string objs;
  for (int i = 0; i < 5000; ++i) objs += "{\"a\":";
  CHECK(!rue::json::try_parse(objs).has_value());
  opt.max_depth = 1000000;   // clamped
  CHECK(!rue::json::try_parse(std::string(100000, '['), nullptr, opt).has_value());
}

static void test_accessors() {
  Value v = rue::json::parse(
      R"({"s":"x","i":7,"d":2.5,"b":true,"n":null,"arr":[1,2],"obj":{"k":"v"},"big":18446744073709551615})");
  CHECK(v.get_string("s") == "x");
  CHECK(v.get_string("missing", "fb") == "fb");
  CHECK(v.get_string("n", "fb") == "fb");   // null counts as missing
  CHECK(v.get_int("i") == 7);
  CHECK(v.get_int("missing", -3) == -3);
  CHECK(v.get_double("d") == 2.5);
  CHECK(v.get_double("i") == 7.0);
  CHECK(v.get_bool("b") == true);
  CHECK(v.get_bool("missing", true) == true);
  CHECK(v.get_array("arr").size() == 2);
  CHECK(v.get_array("missing").empty());
  CHECK(v.get_object("obj").get_string("k") == "v");
  CHECK(v.get_object("missing").is_null());
  CHECK(v["obj"]["k"].as_string() == "v");
  CHECK(v["missing"]["deeper"].is_null());   // const chain through missing keys is safe
  CHECK(v.contains("s") && !v.contains("zzz"));
  CHECK(v.find("nope") == nullptr);
  CHECK(v["big"].as_uint() == std::numeric_limits<uint64_t>::max());
  CHECK(v["arr"].at(1).as_int() == 2);
  CHECK(v.size() == 8 && v["arr"].size() == 2 && v["s"].size() == 0);
  auto throws = [](auto&& f) {
    try { f(); } catch (const rue::Error&) { return true; }
    return false;
  };
  CHECK(throws([&] { v.get_int("s"); }));          // wrong kind is an error, not the fallback
  CHECK(throws([&] { v.get_string("i"); }));
  CHECK(throws([&] { v.get_bool("i"); }));
  CHECK(throws([&] { v.get_array("obj"); }));
  CHECK(throws([&] { v.get_object("arr"); }));
  CHECK(throws([&] { v["arr"].at(2); }));
  CHECK(throws([&] { v["s"].as_int(); }));
  CHECK(throws([&] { v.as_array(); }));
  try {
    v.get_int("s");
  } catch (const rue::Error& e) {
    CHECK(std::strstr(e.what(), "'s'") != nullptr);
    CHECK(std::strstr(e.what(), "integer") != nullptr);
  }

  // building
  Value o = Value::object({{"a", 1}, {"b", "two"}, {"c", Value::array({1, 2.5, "x", nullptr, true})}});
  CHECK(rue::json::dump(o) == R"({"a":1,"b":"two","c":[1,2.5,"x",null,true]})");
  Value n;
  n.set("x", Value()).set("y", 3);   // set() grows null into an object; chain through the returned reference
  CHECK(rue::json::dump(n) == R"({"x":{"y":3}})");
  Value arr;
  arr.push_back(1);
  arr.push_back("z");
  CHECK(rue::json::dump(arr) == R"([1,"z"])");
  o.set("a", 99);   // replace keeps the position
  CHECK(rue::json::dump(o).rfind(R"({"a":99,"b")", 0) == 0);
  CHECK(o.as_object().erase("b"));
  CHECK(!o.as_object().erase("b"));
  CHECK(rue::json::dump(o) == R"({"a":99,"c":[1,2.5,"x",null,true]})");
  Value copy = o;
  copy.set("a", 0);
  CHECK(o["a"].as_int() == 99);   // deep copy

  // pretty printing
  CHECK(rue::json::dump(rue::json::parse(R"({"a":[1,{"b":2}],"e":[],"f":{}})"), 2) ==
        "{\n  \"a\": [\n    1,\n    {\n      \"b\": 2\n    }\n  ],\n  \"e\": [],\n  \"f\": {}\n}");
  CHECK(rue::json::parse(rue::json::dump(v, 2)) == v);
}

static void test_big_object() {
  // 200,000 keys incl. duplicates: must not be quadratic
  std::string text = "{";
  for (int i = 0; i < 200000; ++i) {
    if (i) text += ',';
    text += "\"key" + std::to_string(i % 150000) + "\":" + std::to_string(i);
  }
  text += "}";
  double t0 = rue::now_s();
  Value v = rue::json::parse(text);
  double dt = rue::now_s() - t0;
  CHECK(v.size() == 150000);
  CHECK(v["key5"].as_int() == 150005);   // the later duplicate won
  CHECK(v["key149999"].as_int() == 149999);
  CHECK(dt < 5.0);
  std::printf("json: 200k-key object parsed in %.3f s\n", dt);
  Value c = v;   // copy rebuilds the index
  CHECK(c["key77"].as_int() == v["key77"].as_int());
  CHECK(c.as_object().erase("key77") && !c.contains("key77") && v.contains("key77"));
  CHECK(c["key78"].as_int() == v["key78"].as_int());
}

static void test_roundtrip_fuzz() {
  // Mutate valid documents at random. Parsing must never crash or hang; whatever parses must dump to text that
  // parses back to an equal value (and is itself valid).
  const std::string seeds[] = {
      R"({"model":"x","messages":[{"role":"user","content":"hi \u00e9 \ud83d\ude00"}],"stream":true,"n":[1,2.5e3,-0,null]})",
      R"([[[[{"a":[true,false,null,"\\\"\/\b\f\n\r\t"]}]]]])",
      R"({"big":18446744073709551615,"neg":-9223372036854775808,"f":1.7976931348623157e308,"z":0.0})",
  };
  std::mt19937 rng(1234);
  int parsed = 0, rejected = 0;
  for (int iter = 0; iter < 60000; ++iter) {
    std::string t = seeds[rng() % 3];
    int muts = 1 + static_cast<int>(rng() % 4);
    for (int m = 0; m < muts && !t.empty(); ++m) {
      size_t pos = rng() % t.size();
      switch (rng() % 5) {
        case 0: t[pos] = static_cast<char>(rng() & 0xff); break;
        case 1: t.erase(pos, 1 + rng() % 3); break;
        case 2: {
          static const std::string alphabet = "{}[]\",:\\ue0123456789-+.\xc3\xa9\xff";
          t.insert(pos, 1, alphabet[rng() % alphabet.size()]);
          break;
        }
        case 3: t.resize(pos); break;
        case 4: t.insert(pos, t.substr(rng() % t.size(), 1 + rng() % 8)); break;
      }
    }
    std::string err;
    auto v = rue::json::try_parse(t, &err);
    if (!v) {
      ++rejected;
      CHECK(!err.empty());
      continue;
    }
    ++parsed;
    std::string out = rue::json::dump(*v);
    auto back = rue::json::try_parse(out, &err);
    if (!back || !(*back == *v)) {
      std::fprintf(stderr, "FAIL: fuzz round trip broke for input %s\n", t.c_str());
      ++g_bad;
      break;
    }
    CHECK(rue::json::valid_utf8(out));
  }
  std::printf("json: fuzz %d parsed, %d rejected\n", parsed, rejected);
  CHECK(parsed > 100 && rejected > 100);
}

static void bench() {
  std::string doc = "[";
  for (int i = 0; i < 20000; ++i) {
    if (i) doc += ',';
    doc += R"({"id":)" + std::to_string(i) +
           R"(,"role":"user","content":"The quick brown fox jumps over the lazy dog, again and again.","x":[1.5,2,3]})";
  }
  doc += "]";
  double t0 = rue::now_s();
  Value v = rue::json::parse(doc);
  double t1 = rue::now_s();
  std::string out = rue::json::dump(v);
  double t2 = rue::now_s();
  CHECK(out == doc);
  std::printf("json: parse %.0f MB/s, write %.0f MB/s (%zu bytes)\n", doc.size() / 1e6 / (t1 - t0),
              doc.size() / 1e6 / (t2 - t1), doc.size());
}

int main() {
  test_rejects();
  test_accepts();
  test_numbers();
  test_strings();
  test_depth();
  test_accessors();
  test_big_object();
  test_roundtrip_fuzz();
  bench();
  if (g_bad) {
    std::fprintf(stderr, "json: %d of %d checks FAILED\n", g_bad, g_checks);
    return 1;
  }
  std::printf("json: ok (%d checks)\n", g_checks);
  return 0;
}
