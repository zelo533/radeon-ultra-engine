// GGUF (v2/v3) reader on top of rue::MappedFile: metadata, tensor table, tensor data pointers into the map.
//
// Everything read from the file is validated (bounds, counts, overflow, alignment); a corrupt or truncated file
// gives a rue::Error from File::open, never an out-of-bounds read. Nothing is copied from the data section.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/common.hpp"

namespace rue::gguf {

// ggml's tensor type numbering (ggml.h enum ggml_type); the values are what the file stores.
// Numbers that ggml has retired (4, 5, 31..33, 36..38) are rejected by File::open.
enum class Type : uint32_t {
  F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
  Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
  IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
  I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29, BF16 = 30,
  TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40, Q1_0 = 41, Q2_0 = 42, F8_E4M3 = 43,
};

const char* type_name(Type t);                 // "IQ3_S", ...; "?" for a number that is not a Type
bool type_known(uint32_t raw);                 // is `raw` one of the Type values above
size_t type_block_elems(Type t);               // elements per block: 1 for F32/F16/BF16/I*, 32 Q4_0/Q8_0, 256 K- and i-quants
size_t type_block_bytes(Type t);               // bytes per block (sizeof(block_*) in ggml-common.h)

// Metadata value types (gguf.h enum gguf_type).
enum class MetaType : uint32_t {
  U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, Bool = 7, String = 8, Array = 9,
  U64 = 10, I64 = 11, F64 = 12,
};
const char* meta_type_name(MetaType t);        // "UINT32", "ARRAY", ...

struct Tensor {
  std::string name;
  Type type = Type::F32;
  std::vector<uint64_t> dims;   // file order: dims[0] is the innermost, fastest-varying dimension (ggml's ne[])
  uint64_t offset = 0;          // from the start of the file
  uint64_t nbytes = 0;
  const uint8_t* data = nullptr;   // points into the file map; valid as long as the File lives

  uint64_t n_elements() const;     // product of dims (1 for a scalar, 0 if any dim is 0)
  uint64_t row_elems() const;      // dims[0] (1 when there are no dims)
  uint64_t n_rows() const;         // product of dims[1..]: rows are numbered across all higher dimensions
  uint64_t row_bytes() const;      // bytes of one row (rows are contiguous, no padding)
  // dims without trailing 1s (at least one dim when there are any), as ggml sees the shape: some writers store every
  // tensor with 4 dims ([3072, 262144, 1, 1]); llama.cpp's writer stores ggml_n_dims dims.
  std::vector<uint64_t> shape() const {
    std::vector<uint64_t> s = dims;
    while (s.size() > 1 && s.back() == 1) s.pop_back();
    return s;
  }
};

// Description of one metadata entry (for dumps).
struct MetaInfo {
  std::string key;
  MetaType type = MetaType::U8;    // Array for arrays
  MetaType elem = MetaType::U8;    // element type when type == Array, else == type
  uint64_t count = 1;              // number of elements when type == Array, else 1
};

class File {
 public:
  static File open(const std::string& path);   // throws rue::Error

  File() = default;
  File(File&&) noexcept = default;
  File& operator=(File&&) noexcept = default;
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  const std::string& path() const { return map_.path(); }
  uint32_t version() const { return version_; }
  uint64_t alignment() const { return alignment_; }       // general.alignment, default 32
  uint64_t data_offset() const { return data_offset_; }   // file offset of the tensor data section
  const MappedFile& map() const { return map_; }

  // ---- tensors (in file order) ----
  const std::vector<Tensor>& tensors() const { return tensors_; }
  const Tensor* find(std::string_view name) const;         // nullptr when absent
  const Tensor& get(std::string_view name) const;          // throws rue::Error when absent

  // ---- metadata ----
  bool has(std::string_view key) const { return index_.find(key) != index_.end(); }
  size_t n_keys() const { return entries_.size(); }
  std::vector<std::string> keys() const;                   // in file order
  const MetaInfo& info(std::string_view key) const;        // throws when absent
  const MetaInfo& info_at(size_t i) const { return entries_.at(i).info; }

  // Exact-type scalar getters: throw rue::Error when the key is missing or stored with another type.
  uint8_t get_u8(std::string_view key) const;
  int8_t get_i8(std::string_view key) const;
  uint16_t get_u16(std::string_view key) const;
  int16_t get_i16(std::string_view key) const;
  uint32_t get_u32(std::string_view key) const;
  int32_t get_i32(std::string_view key) const;
  uint64_t get_u64(std::string_view key) const;
  int64_t get_i64(std::string_view key) const;
  float get_f32(std::string_view key) const;
  double get_f64(std::string_view key) const;
  bool get_bool(std::string_view key) const;
  std::string_view get_string(std::string_view key) const;   // view into the map (bytes as stored, not NUL-terminated)

  // Widening getters: any integer type -> int64 / uint64 (range checked), F32/F64 -> double.
  int64_t get_int(std::string_view key) const;
  uint64_t get_uint(std::string_view key) const;
  double get_float(std::string_view key) const;

  // Array getters: throw when the key is missing, is not an array, or has an unsuitable element type.
  uint64_t array_size(std::string_view key) const;
  std::vector<int64_t> array_ints(std::string_view key) const;      // any integer element type, widened (u64 > INT64_MAX throws)
  std::vector<uint64_t> array_uints(std::string_view key) const;    // any integer element type, negative values throw
  std::vector<double> array_floats(std::string_view key) const;     // F32 or F64 elements, widened
  std::vector<std::string_view> array_strings(std::string_view key) const;   // views into the map

  // Element i of a string array without materialising the others (O(i): strings are variable length).
  // Prefer array_strings when more than a few are needed.
  std::string_view array_string_at(std::string_view key, uint64_t i) const;

  // Raw payload of a scalar or array value (for tools): pointer into the map and its size in bytes.
  std::pair<const uint8_t*, uint64_t> raw_value(std::string_view key) const;

 private:
  struct Entry {
    MetaInfo info;
    uint64_t value_off = 0;   // file offset of the value payload (after the count for arrays)
    uint64_t value_len = 0;   // payload bytes
  };
  struct SvHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
  };
  struct SvEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const { return a == b; }
  };

  const Entry& entry_(std::string_view key) const;
  const Entry& scalar_(std::string_view key, MetaType want) const;
  const uint8_t* payload_(const Entry& e) const { return map_.data() + e.value_off; }

  MappedFile map_;
  uint32_t version_ = 0;
  uint64_t alignment_ = 32;
  uint64_t data_offset_ = 0;
  std::vector<Entry> entries_;
  std::unordered_map<std::string, size_t, SvHash, SvEq> index_;
  std::vector<Tensor> tensors_;
  std::unordered_map<std::string, size_t, SvHash, SvEq> tensor_index_;
};

}  // namespace rue::gguf
