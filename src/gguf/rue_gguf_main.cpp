// rue-gguf: dump the tensor table or the metadata of a GGUF file.
//   rue-gguf tensors FILE   TSV, one line per tensor in file order: name, dims (file order, joined by x), type, nbytes, offset
//   rue-gguf meta FILE      one line per key: key, type, value (arrays: length and the first 8 values; long strings cut)
//   rue-gguf info FILE      version, alignment, data offset, counts, bytes per tensor type
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "gguf/gguf.hpp"

using namespace rue;
using namespace rue::gguf;

namespace {

// Quote a byte string for display; non-printable bytes become \xNN, at most `limit` input bytes are shown.
std::string quote(std::string_view s, size_t limit = 240) {
  std::string out = "'";
  size_t n = std::min(s.size(), limit);
  for (size_t i = 0; i < n; i++) {
    unsigned char ch = static_cast<unsigned char>(s[i]);
    if (ch == '\n') out += "\\n";
    else if (ch == '\t') out += "\\t";
    else if (ch == '\r') out += "\\r";
    else if (ch == '\\') out += "\\\\";
    else if (ch == '\'') out += "\\'";
    else if (ch < 0x20 || ch == 0x7f) out += strf("\\x%02x", ch);
    else out += static_cast<char>(ch);
  }
  out += "'";
  if (s.size() > n) out += strf("...(%zu bytes)", s.size());
  return out;
}

std::string scalar_text(const File& f, const std::string& key, MetaType t) {
  switch (t) {
    case MetaType::U8: return strf("%u", f.get_u8(key));
    case MetaType::I8: return strf("%d", f.get_i8(key));
    case MetaType::U16: return strf("%u", f.get_u16(key));
    case MetaType::I16: return strf("%d", f.get_i16(key));
    case MetaType::U32: return strf("%u", f.get_u32(key));
    case MetaType::I32: return strf("%d", f.get_i32(key));
    case MetaType::U64: return strf("%llu", (unsigned long long)f.get_u64(key));
    case MetaType::I64: return strf("%lld", (long long)f.get_i64(key));
    case MetaType::F32: return strf("%.9g", (double)f.get_f32(key));
    case MetaType::F64: return strf("%.17g", f.get_f64(key));
    case MetaType::Bool: return f.get_bool(key) ? "true" : "false";
    case MetaType::String: return quote(f.get_string(key));
    default: return "?";
  }
}

std::string array_text(const File& f, const std::string& key, const MetaInfo& mi) {
  const size_t show = static_cast<size_t>(std::min<uint64_t>(mi.count, 8));
  std::string out = strf("[%llu]", (unsigned long long)mi.count);
  bool first = true;
  auto add = [&](const std::string& s) {
    out += (first ? " " : ", ") + s;
    first = false;
  };
  switch (mi.elem) {
    case MetaType::String:
      for (size_t i = 0; i < show; i++) add(quote(f.array_string_at(key, i), 60));
      break;
    case MetaType::F32: case MetaType::F64: {
      auto v = f.array_floats(key);
      for (size_t i = 0; i < show; i++) add(strf("%.9g", v[i]));
      break;
    }
    case MetaType::Bool: {
      auto p = f.raw_value(key);
      for (size_t i = 0; i < show; i++) add(p.first[i] ? "true" : "false");
      break;
    }
    default: {
      // integers: signed types print signed, unsigned print unsigned
      const bool sgn = mi.elem == MetaType::I8 || mi.elem == MetaType::I16 || mi.elem == MetaType::I32 ||
                       mi.elem == MetaType::I64;
      if (sgn) {
        auto v = f.array_ints(key);
        for (size_t i = 0; i < show; i++) add(strf("%lld", (long long)v[i]));
      } else {
        auto v = f.array_uints(key);
        for (size_t i = 0; i < show; i++) add(strf("%llu", (unsigned long long)v[i]));
      }
    }
  }
  if (mi.count > show) out += ", ...";
  return out;
}

int cmd_tensors(const File& f) {
  std::printf("name\tshape\ttype\tn_bytes\toffset\n");
  for (const Tensor& t : f.tensors()) {
    std::string shape;
    for (size_t i = 0; i < t.dims.size(); i++) shape += (i ? "x" : "") + std::to_string(t.dims[i]);
    std::printf("%s\t%s\t%s\t%llu\t%llu\n", t.name.c_str(), shape.c_str(), type_name(t.type),
                (unsigned long long)t.nbytes, (unsigned long long)t.offset);
  }
  return 0;
}

int cmd_meta(const File& f) {
  for (size_t i = 0; i < f.n_keys(); i++) {
    const MetaInfo& mi = f.info_at(i);
    if (mi.type == MetaType::Array) {
      std::printf("%s\tARRAY<%s>\t%s\n", mi.key.c_str(), meta_type_name(mi.elem), array_text(f, mi.key, mi).c_str());
    } else {
      std::printf("%s\t%s\t%s\n", mi.key.c_str(), meta_type_name(mi.type), scalar_text(f, mi.key, mi.type).c_str());
    }
  }
  return 0;
}

int cmd_info(const File& f) {
  std::printf("file\t%s\nsize\t%zu\nversion\t%u\nalignment\t%llu\ndata_offset\t%llu\nkeys\t%zu\ntensors\t%zu\n",
              f.path().c_str(), f.map().size(), f.version(), (unsigned long long)f.alignment(),
              (unsigned long long)f.data_offset(), f.n_keys(), f.tensors().size());
  struct Acc { uint64_t n = 0, bytes = 0, elems = 0; };
  std::map<std::string, Acc> by;
  for (const Tensor& t : f.tensors()) {
    Acc& a = by[type_name(t.type)];
    a.n++;
    a.bytes += t.nbytes;
    a.elems += t.n_elements();
  }
  std::printf("type\ttensors\tbytes\telements\n");
  for (const auto& [name, a] : by)
    std::printf("%s\t%llu\t%llu\t%llu\n", name.c_str(), (unsigned long long)a.n, (unsigned long long)a.bytes,
                (unsigned long long)a.elems);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || (std::strcmp(argv[1], "tensors") && std::strcmp(argv[1], "meta") && std::strcmp(argv[1], "info"))) {
    std::fprintf(stderr, "usage: rue-gguf tensors|meta|info FILE\n");
    return 2;
  }
  try {
    File f = File::open(argv[2]);
    if (!std::strcmp(argv[1], "tensors")) return cmd_tensors(f);
    if (!std::strcmp(argv[1], "meta")) return cmd_meta(f);
    return cmd_info(f);
  } catch (const Error& e) {
    std::fprintf(stderr, "rue-gguf: %s\n", e.what());
    return 1;
  }
}
