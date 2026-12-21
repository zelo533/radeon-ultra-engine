// Radeon Ultra Engine, engine: the tensor manifest (what the GPU decode path needs) and the arena plan (where it goes).
// Host-only code: no Vulkan, so `rue info` and the unit tests run anywhere.
//
// The manifest is derived from docs/MODEL.md section 2 and the role table of docs/FORMATS.md:
//   * every tensor of the weights file goes to the GPU, EXCEPT token_embd.weight (a row per token is gathered on the host)
//     and the MTP block blk.40 (optional: Options::include_mtp);
//   * the n-gram table lives in the second shard and is never part of the plan (it stays an mmap on the host).
// The plan packs the device tensors into arenas of at most 2 GiB: a tensor never straddles two arenas, the three expert
// tensors of a layer sit in one arena (a layer is the packing unit: best fit decreasing over layers), every tensor
// starts at a multiple of 256 bytes. When a layout codec exists for the tensor's type (quant/ltl.hpp) the tensor is
// stored converted; the converted size equals the GGUF size (LTL is a permutation), so a codec appearing later changes
// no offset and no byte count.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "quant/ltl.hpp"

namespace rue::engine {

constexpr uint64_t kArenaBytes = 2ull << 30;
constexpr uint64_t kTensorAlign = 256;
constexpr int kTrunkLayers = 40;
constexpr int kMtpLayer = 40;

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

enum class Where {
  Device,      // uploaded to a weight arena
  HostOnly,    // stays in the mmap (token_embd)
  Skipped,     // not part of this plan (MTP block when not requested)
};

struct ManifestEntry {
  const gguf::Tensor* tensor = nullptr;
  int layer = -1;            // -1 global, 0..39 trunk block, 40 MTP block
  std::string role;          // name without "blk.N.": "attn_qkv_gate.weight", "ffn_gate_exps.weight", "ssm_a", ...
  bool expert = false;       // routed-expert tensor (ffn_{gate,up,down}_exps)
  Where where = Where::Device;
  const char* why = "";      // short reason for HostOnly / Skipped
};

struct Manifest {
  std::vector<ManifestEntry> entries;           // in file order
  std::vector<std::string> missing;             // required tensors that the file does not have (an error for loading)
  std::vector<std::string> unexpected;          // tensors of the file that are in no role of MODEL.md (loaded anyway)
  int gdn_layers = 0, attn_layers = 0;
  uint64_t device_bytes = 0, host_bytes = 0, skipped_bytes = 0;
  int device_tensors = 0;
};

struct ManifestOptions {
  bool include_mtp = false;
  bool host_head = false;    // output.weight stays on the host (the GPU engine builds the split head arrays "pre" + "low" from the mmap)
};

// Splits "blk.12.ffn_gate_exps.weight" into layer 12 and role "ffn_gate_exps.weight"; globals give layer -1 and the full name.
void split_tensor_name(const std::string& name, int* layer, std::string* role);

// Builds the manifest and checks it against MODEL.md section 2 (layer kinds from the presence of ssm_out / attn_q).
Manifest build_manifest(const gguf::File& model, const ManifestOptions& opts = {});

// ---- the arena plan -----------------------------------------------------------------------------------------------------
struct PlacedTensor {
  uint32_t entry = 0;        // index into Manifest::entries
  uint64_t offset = 0;       // inside the arena, multiple of kTensorAlign
  uint64_t bytes = 0;        // stored bytes (== GGUF bytes)
  const quant::LtlCodec* codec = nullptr;   // non-null: stored in lane-tile layout (decided when the plan was made)
};

struct ArenaPlan {
  std::vector<PlacedTensor> tensors;
  uint64_t used = 0;                 // bytes up to the end of the last tensor (the arena is created at this size)
  std::vector<int> layers;           // layer units placed here, in placement order (-1 = global)
  bool resident = false;             // the extra arena of PlanOptions::resident tensors (kept allocating in the Infinity Cache)
  bool host = false;                 // arenas of PlanOptions::host tensors: system memory that the card reads over PCIe (loader.cpp)
};

struct PlanOptions {
  uint64_t arena_bytes = kArenaBytes;
  bool use_codecs = true;            // false: keep the GGUF layout everywhere
  // Optional per-tensor veto (e.g. a role whose kernel reads the GGUF layout): return false to keep the GGUF layout.
  std::function<bool(const ManifestEntry&)> use_codec;
  // Optional: tensors that go to one extra arena at the end of the plan (ArenaPlan::resident), which the loader maps as ordinary
  // allocating memory while the other weight arenas are streaming memory (vk/cache_policy.hpp). The extra arena is not split.
  std::function<bool(const ManifestEntry&)> resident;
  // Optional: tensors that stay in system memory (ArenaPlan::host arenas, packed like the others but separately). The card reads them over PCIe; used when the
  // weights do not fit the card (DeviceModel::load, LoadOptions::host_weights). ModelPlan::total_bytes counts the device arenas only; host_bytes the others.
  std::function<bool(const ManifestEntry&)> host;
};

struct ModelPlan {
  Manifest manifest;
  std::vector<ArenaPlan> arenas;
  uint64_t total_bytes = 0;          // sum of arena `used` of the arenas in device memory
  uint64_t host_bytes = 0;           // sum of arena `used` of the ArenaPlan::host arenas
  uint64_t payload_bytes = 0;        // sum of tensor bytes (without alignment padding)
  uint64_t converted_bytes = 0;      // bytes that go through a layout codec
  // Where tensor `entry` lives: arena index and PlacedTensor index (valid for Device entries, else -1).
  std::vector<int32_t> arena_of, slot_of;
};

ModelPlan plan_model(const gguf::File& model, const ManifestOptions& mo = {}, const PlanOptions& po = {});

// "role table" text: tensors by role (type, count, bytes) and the arenas with their fill. Used by `rue info`.
std::string describe_plan(const ModelPlan& plan);

}  // namespace rue::engine
