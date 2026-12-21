// nc_experts: the ExpertStore of the Mistral 5 Nano card engine (research/m5n/DESIGN.md W2-store, milestone 1).
//
// The routed experts (MXFP4, 3.34 MB each, 512 per MoE layer: ~48 GB on the real model) live in three places:
//   VRAM pool    slots of one expert each (up tensor, then down tensor, in card tiles: nc::mx_to_card), as many as
//                RUE_M5N_CACHE_MIB allows, in arenas of <= 2 GiB; the card finds slot s at pdir[s] (u64, absolute address)
//   host tier    card-readable host memory (GTT), slots of the same layout, as many as RUE_M5N_HOST_MIB allows; the card finds
//                expert e of MoE layer l at hdir[l][e] (u64, absolute address; a zero dummy slot when e is not there)
//   the GGUF     everything else ("cold"): read with pread + posix_fadvise(DONTNEED) into a host-tier slot when a token picks it
// The card's routers look up table[l][e] (u32 VRAM slot or 0xFFFFFFFF) and write it into the mail; nc_moe_up / nc_moe_down read
// a hit from the pool and a miss from the host tier over PCIe (mode 0).
//
// The GTT limit of the box (32.46 GB, ttm pages_limit) is below the 48 GB of experts, so the host tier cannot hold all of them:
// after every router the engine stops (the decode is submitted in segments that end at a router), on_mail() makes every pick
// readable (cold ones are loaded) and, with policy lru, assigns VRAM slots to the misses (LRU over (layer, expert)), returning
// the copies host tier -> VRAM that the engine records before (fill=before: the experts are then computed from VRAM) or after
// (fill=after: computed from the host tier, copied for later tokens) the expert kernels of that layer.
// fill=async: the copies go to a second queue (vk::Context::copy_queue) right away and run beside the decode; the misses are
// computed from the host tier this token (like fill=after). Every slot remembers the copy-queue timeline value of its last copy:
// host-tier slots with copies in flight are never chosen for cold loads, a pick whose host-tier slot is still being written is
// waited for on the host, and a hit on a slot still being filled makes the next main-queue submit wait (take_gpu_wait).
// Policy static: the VRAM pool is filled once (RUE_M5N_RANK counts, else by expert id) and never changes.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "vk/context.hpp"
#include "vk/memory.hpp"

namespace rue::gguf { class File; }

namespace rue::nc {

struct ExpertStoreOptions {
  std::string policy = "lru";     // lru | static
  std::string fill = "before";    // before | after | async: where the VRAM fill copies of policy lru go
  uint64_t cache_bytes = 0;       // VRAM for slots
  uint64_t host_bytes = 0;        // card-readable host memory for the host tier
  std::string rank_file;          // u32 [n_moe][512] pick counts: warm start order (static and lru); empty = the built-in rank
                                  // (src/nc/data/m5n-rank.u32); "none" = by expert id
  long fill_max = -1;             // at most this many fills per token (-1: no limit)
  int threads = 8;                // loader threads
  bool verbose = false;
};

struct ExpertStats {
  uint64_t tokens = 0, picks = 0, vram_hits = 0, host_hits = 0, cold = 0, fills = 0, demotes = 0;
  double cold_ms = 0, mail_ms = 0;
  uint64_t copy_batches = 0, host_waits = 0, gpu_waits = 0;   // fill=async: copy-queue submits, host waits for a copy, main submits that wait
  double host_wait_ms = 0;
  uint64_t reseeds = 0, reseed_moved = 0;   // reseed(): calls, experts moved into VRAM
  double reseed_ms = 0;
  void add(const ExpertStats& o);
};

struct ExpertCopy {
  const vk::Arena* src = nullptr;
  size_t src_off = 0;
  const vk::Arena* dst = nullptr;
  size_t dst_off = 0;
  bool demote = false;   // VRAM -> host tier (an evicted expert that has no host copy): record before the fills, barrier between
};

class ExpertStore {
 public:
  // moe_blocks: the block index of every MoE layer, in order (MoE layer l = block moe_blocks[l])
  ExpertStore(vk::Context& ctx, const gguf::File& f, const std::vector<int>& moe_blocks, const ExpertStoreOptions& o);
  ~ExpertStore();
  ExpertStore(const ExpertStore&) = delete;
  ExpertStore& operator=(const ExpertStore&) = delete;

  static constexpr uint32_t kExperts = 512, kUsed = 10, kMiss = 0xFFFFFFFFu;
  static uint64_t slot_bytes();          // 2 x 1,671,168
  static uint64_t down_off();            // offset of the down tensor in a slot

  int n_moe() const { return static_cast<int>(moe_blocks_.size()); }
  uint32_t vram_slots() const { return static_cast<uint32_t>(slot_owner_.size()); }
  uint32_t host_slots() const { return static_cast<uint32_t>(hslot_owner_.size()); }
  uint64_t table_addr(int l) const;      // u32 [512] of MoE layer l (host written, card read by nc_router)
  uint64_t hdir_addr(int l) const;       // u64 [512]
  uint64_t pdir_addr() const;            // u64 [vram slots]
  bool all_resident() const { return cold_total_ == 0; }   // every expert is in VRAM or the host tier (no cold loads possible)

  void begin_token();
  // After router l: mail = the router's 33 words (ids 0..9, slots 20..29, ...), host visible. Makes every pick readable by the
  // card; policy lru: assigns VRAM slots to misses and appends the copies to `copies` (fill=before also rewrites the mail's slot
  // words, so the expert kernels read the copies).
  void on_mail(int l, uint32_t* mail, std::vector<ExpertCopy>& copies);
  // Prefill (nc_core prefill over a batch): the routers' mails of n tokens for MoE layer l (u32 [n][64], host visible). Makes every
  // pick readable where it is (cold ones are loaded into the host tier; none of the batch's experts of this layer is evicted for
  // them), counts the picks and refreshes the LRU stamps; never assigns VRAM slots (no fills: the mails' slot words stay valid).
  // fill=async: waits for every copy in flight first.
  void prepare_batch(int l, const uint32_t* mails, size_t n);
  // After a prefill (every policy): moves the most picked experts into VRAM. Every pick (prepare_batch and on_mail) adds to a
  // per-expert count (the rank file, when given, seeds the counts as 256 tokens' worth of picks); reseed() wants the vram_slots()
  // experts with the highest counts in VRAM (ties: the ones already there), fills each wanted expert that has a host-tier copy
  // into the VRAM slot of the least picked unwanted one (demoting that one into the host tier when it has no copy there), in one
  // blocking submit on the main queue, then halves every count (recent prompts weigh more). Needs an idle card (the engine calls
  // it between tokens). Returns the number of experts moved into VRAM.
  uint32_t reseed();
  // CPU pointer of expert e of MoE layer l in the host tier (card tile layout, up then down at down_off), null when not there
  const uint8_t* host_ptr(int l, int e) const {
    const int32_t h = host_of_[static_cast<size_t>(l) * kExperts + static_cast<size_t>(e)];
    return h < 0 ? nullptr : hslot_at_[static_cast<size_t>(h)].first->host(hslot_at_[static_cast<size_t>(h)].second);
  }
  bool fill_before() const { return lru_ && fill_ == 0; }
  bool fill_after() const { return lru_ && fill_ == 1; }
  bool fill_async() const { return lru_ && fill_ == 2; }
  // fill=async: the copy queue's timeline semaphore and the value the next main-queue submit must wait for (0: nothing to wait
  // for); reading it clears it
  VkSemaphore copy_semaphore() const { return tl_; }
  // fill=async: the last submitted copy value when copies are still in flight, else 0 (a submit that must see every fill so far)
  uint64_t pending_copies() { return tl_sub_ > copies_done() ? tl_sub_ : 0; }
  uint64_t take_gpu_wait() {
    const uint64_t v = gpu_wait_;
    gpu_wait_ = 0;
    return v;
  }

  const ExpertStats& stats() const { return st_; }
  void reset_stats() { st_ = {}; }
  std::string describe() const;

 private:
  void load_into(uint8_t* dst, int l, int e, uint8_t* tmp) const;   // GGUF -> card layout (pread + fadvise)
  void load_cold(int l, const std::vector<std::pair<uint32_t, int>>& cold, uint64_t* hdir);   // into the assigned host slots
  int host_victim(uint64_t stamp_now) const;
  int host_victim_wait(uint64_t stamp_now);
  void drop_host(int h, uint64_t* hdir);
  int vram_victim(uint64_t stamp_now) const;
  uint64_t copies_done();                                         // fill=async: completed timeline value (refreshes tl_done_)
  void wait_copies(uint64_t value);                               // host wait (counted)
  void submit_copies(const std::vector<ExpertCopy>& copies);      // fill=async: one copy-queue submit

  vk::Context& ctx_;
  std::vector<int> moe_blocks_;
  ExpertStoreOptions o_;
  bool lru_ = true;
  int fill_ = 0;
  int fd_ = -1;
  std::vector<uint64_t> up_off_, down_off_;     // file offset of expert 0's up / down tensor per MoE layer
  std::vector<std::unique_ptr<vk::Arena>> pool_, host_;
  std::unique_ptr<vk::Arena> meta_;             // table u32 [n_moe][512], hdir u64 [n_moe][512] (host written)
  std::unique_ptr<vk::Arena> pdir_;             // u64 [slots] (device)
  size_t table_off_ = 0, hdir_off_ = 0;
  // slot bookkeeping
  std::vector<int32_t> slot_owner_;             // VRAM slot -> key (l * 512 + e) or -1
  std::vector<uint64_t> slot_stamp_;
  std::vector<std::pair<vk::Arena*, size_t>> slot_at_;
  std::vector<int32_t> hslot_owner_;
  std::vector<uint64_t> hslot_stamp_;
  std::vector<std::pair<vk::Arena*, size_t>> hslot_at_;
  std::vector<int32_t> vram_of_, host_of_;      // key -> slot / host slot or -1
  uint64_t dummy_addr_ = 0;
  uint64_t stamp_ = 1;
  long fills_this_token_ = 0;
  uint64_t cold_total_ = 0;
  std::vector<uint8_t> tmp_;
  std::vector<float> count_;                    // key -> picks (halved at every reseed)
  ExpertStats st_;
  // fill=async
  VkCommandPool cpool_ = VK_NULL_HANDLE;
  std::vector<VkCommandBuffer> ccb_;
  std::vector<uint64_t> ccb_val_;
  size_t ccb_i_ = 0;
  VkSemaphore tl_ = VK_NULL_HANDLE;
  uint64_t tl_sub_ = 0, tl_done_ = 0, gpu_wait_ = 0;
  std::vector<uint64_t> slot_busy_, hslot_busy_;                 // timeline value of the last copy that touches the slot
};

}  // namespace rue::nc
