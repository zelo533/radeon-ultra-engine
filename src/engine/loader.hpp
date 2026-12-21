// Radeon Ultra Engine, engine: the model loader.
//
// Walks the manifest (engine/manifest.hpp), creates the weight arenas (<= 2 GiB each) with the planned fill, converts
// tensors with the layout codec of quant/ltl.hpp when one exists for the type, and uploads through the mapped device
// memory (the card has a full-size BAR) with several threads. Nothing is staged in anonymous host memory except one
// small bounce buffer per thread for codec output; the file is read through its mmap.
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/manifest.hpp"
#include "engine/sysinfo.hpp"
#include "vk/memory.hpp"

namespace rue::engine {

enum class Verify { None, Sample, All };

struct LoadOptions {
  bool include_mtp = false;
  bool host_head = false;                 // output.weight is not uploaded (see ManifestOptions::host_head)
  bool use_codecs = true;
  unsigned threads = 8;
  uint64_t chunk_bytes = 8ull << 20;      // upload work item (rounded down to a whole number of codec tiles)
  Verify verify = Verify::Sample;
  uint64_t reserve = vk::Context::default_reserve();   // VRAM left alone
  bool drop_cache = false;                // fadvise(DONTNEED) the weights file first (cold-cache measurement)
  bool will_need = true;                  // madvise(WILLNEED) the file before uploading
  bool release_host_mappings = true;      // after the upload: madvise(DONTNEED) the weights ranges (drops our page-table mappings: RSS falls by the model size; the page cache keeps them for a warm restart)
  bool populate_source = true;            // each worker maps its source range in bulk (MADV_POPULATE_READ) before copying
  // Weights that do not fit the card: the routed-expert tensors (ffn_*_exps, 83 % of the file) of the last layers stay in system memory and the card reads them
  // over PCIe (every token reads 8 of 256 experts of a layer, so the cost is the share of the experts that is on the host). Output is bit-identical to the all-VRAM
  // load: the same kernels read the same bytes.
  //   host_weights_mib < 0: auto (default): only when the weights plus `rest_bytes` do not fit the device-memory budget minus `reserve`; then as much as is missing;
  //   0: never (a model that does not fit is refused with the numbers); > 0: exactly that many MiB, rounded up to whole layers (measuring).
  long host_weights_mib = -1;
  uint64_t rest_bytes = 0;                // what the caller must allocate on the card after the weights (sequence state, head, workspaces): counted by the auto mode
  uint64_t optional_bytes = 0;            // what it would like to allocate besides (the drafters): counted only when the weights have to move anyway, so that they still fit then;
                                          // a card that holds the weights and the mandatory part keeps its experts and the optional parts are left out as they always were
};

struct VerifyReport {
  size_t tensors = 0, mismatches = 0;
  uint64_t bytes = 0;
  double seconds = 0;
  std::vector<std::string> failed;        // names
};

struct LoadReport {
  double plan_s = 0, alloc_s = 0, upload_s = 0, verify_s = 0, total_s = 0;
  double convert_cpu_s = 0;               // CPU seconds spent in layout codecs, summed over threads
  uint64_t uploaded_bytes = 0, converted_bytes = 0;
  double upload_gbps = 0;
  unsigned threads = 0;
  size_t arenas = 0, tensors = 0;
  bool direct_mapped = false;
  uint64_t arena_bytes = 0;               // total capacity of the weight arenas in device memory
  uint64_t host_weight_bytes = 0;         // weight arenas kept in system memory (LoadOptions::host_weights_mib); 0 = everything is on the card
  int host_layers = 0;                    // layers whose routed experts are among them
  MemStatus peak;                         // peaks of the host memory counters during the load
  uint64_t rss_after_release_kb = 0;      // VmRSS when the load returned
  uint64_t device_allocated = 0;          // our own counter, device-local heap
  uint64_t device_driver_usage = 0, device_budget = 0;   // driver view (VK_EXT_memory_budget)
  double cache_before = 0, cache_after = 0;   // fraction of the weights file in the page cache before / after the upload
  VerifyReport verify;
};

struct DevTensor {
  vk::Allocation alloc;                   // arena + offset + stored bytes + device address
  const gguf::Tensor* src = nullptr;
  int layer = -1;
  std::string role;
  uint32_t arena = 0;
  bool ltl = false;                       // stored in the layout of the codec (else GGUF bytes)
  uint64_t address() const { return alloc.address; }
};

class DeviceModel {
 public:
  // Throws rue::Error with numbers when the device does not have the memory (nothing is allocated in that case).
  static std::unique_ptr<DeviceModel> load(vk::Context& ctx, const gguf::File& model, const LoadOptions& opts, LoadReport* report = nullptr);

  const ModelPlan& plan() const { return plan_; }
  size_t arena_count() const { return arenas_.size(); }
  vk::Arena& arena(size_t i) { return *arenas_[i]; }
  const DevTensor* find(const std::string& name) const;
  const DevTensor& get(const std::string& name) const;                    // throws when the tensor is not on the device
  const DevTensor& get(int layer, const char* role) const;                // get(12, "ffn_gate_exps.weight")
  const std::vector<DevTensor>& tensors() const { return tensors_; }

  // Reads tensor bytes back (staged copy) and returns the GGUF-layout bytes (the codec is undone).
  std::vector<uint8_t> read_back(const DevTensor& t) const;

 private:
  DeviceModel() = default;
  ModelPlan plan_;
  std::vector<std::unique_ptr<vk::Arena>> arenas_;
  std::vector<DevTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
};

// The smallest number of tiles a codec call may cover so that converting a tensor in chunks of a multiple of it gives the
// same bytes as converting it in one call (the K-quant codecs work on 2-tile sectors and leave an odd trailing tile alone, so
// the loader must never cut a tensor at an odd tile). Measured on random data, once per codec; 0 = no chunking possible
// (the loader then converts such a tensor in one piece).
uint64_t codec_chunk_tiles(const quant::LtlCodec& codec);

// 64-bit checksum of a byte range (4 interleaved multiply-rotate lanes); the same function is used on both sides of a verification.
uint64_t checksum64(const uint8_t* p, size_t n);

}  // namespace rue::engine
