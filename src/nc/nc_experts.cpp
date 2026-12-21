#include "nc/nc_experts.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <numeric>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "ref/threads.hpp"

namespace rue::nc {

namespace {
constexpr uint64_t kTensorBytes = 4096ull * 768 / 32 * 17;   // one expert's up (or down) tensor, MXFP4: 1,671,168 bytes
constexpr uint32_t kTileBytes = 544;                         // MX tile: 32 blocks x 16 nibble bytes, then 32 scale bytes
constexpr uint64_t kMaxArena = 2ull << 30;

// GGUF MXFP4 blocks (17 bytes: scale byte, 16 nibble bytes) -> MX tiles (include/nc_mxfp4.glsl; nc::mx_to_card in place)
void mx_tiles(const uint8_t* g, uint8_t* out, size_t n_blocks) {
  for (size_t b = 0; b < n_blocks; ++b) {
    uint8_t* tile = out + (b / 32) * kTileBytes;
    const uint8_t* blk = g + b * 17;
    tile[512 + b % 32] = blk[0];
    std::memcpy(tile + 16 * (b % 32), blk + 1, 16);
  }
}

void pread_all(int fd, uint8_t* dst, size_t n, uint64_t off, const std::string& path) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pread(fd, dst + done, n - done, static_cast<off_t>(off + done));
    if (r <= 0) fail("%s: read of %zu bytes at %llu failed", path.c_str(), n, static_cast<unsigned long long>(off + done));
    done += static_cast<size_t>(r);
  }
}
}  // namespace

void ExpertStats::add(const ExpertStats& o) {
  tokens += o.tokens; picks += o.picks; vram_hits += o.vram_hits; host_hits += o.host_hits; cold += o.cold; fills += o.fills; demotes += o.demotes;
  cold_ms += o.cold_ms; mail_ms += o.mail_ms;
  copy_batches += o.copy_batches; host_waits += o.host_waits; gpu_waits += o.gpu_waits; host_wait_ms += o.host_wait_ms;
  reseeds += o.reseeds; reseed_moved += o.reseed_moved; reseed_ms += o.reseed_ms;
}

uint64_t ExpertStore::slot_bytes() { return 2 * kTensorBytes; }
uint64_t ExpertStore::down_off() { return kTensorBytes; }

ExpertStore::ExpertStore(vk::Context& ctx, const gguf::File& f, const std::vector<int>& moe_blocks, const ExpertStoreOptions& o)
    : ctx_(ctx), moe_blocks_(moe_blocks), o_(o) {
  if (o.policy == "lru") lru_ = true;
  else if (o.policy == "static") lru_ = false;
  else fail("RUE_M5N_POLICY=%s: expected lru or static", o.policy.c_str());
  if (o.fill == "before") fill_ = 0;
  else if (o.fill == "after") fill_ = 1;
  else if (o.fill == "async") fill_ = 2;
  else fail("RUE_M5N_FILL=%s: expected before, after or async", o.fill.c_str());
  if (fill_ == 2 && lru_ && ctx.copy_queue() == VK_NULL_HANDLE)
    fail("RUE_M5N_FILL=async: the device has no second queue family for the copies (the context must be created with copy_queue)");
  const int L = n_moe();
  const uint64_t SB = slot_bytes();
  for (int b : moe_blocks_) {
    const std::string n = "blk." + std::to_string(b) + ".";
    const gguf::Tensor& up = f.get(n + "ffn_up_exps.weight");
    const gguf::Tensor& dn = f.get(n + "ffn_down_exps.weight");
    for (const gguf::Tensor* t : {&up, &dn})
      if (t->type != gguf::Type::MXFP4 || t->nbytes != kTensorBytes * kExperts)
        fail("%s: %s is not 512 MXFP4 experts of 4096 x 768 (type %s, %llu bytes)", f.path().c_str(), t->name.c_str(),
             gguf::type_name(t->type), static_cast<unsigned long long>(t->nbytes));
    if (up.shape() != std::vector<uint64_t>{768, 4096, kExperts} || dn.shape() != std::vector<uint64_t>{4096, 768, kExperts})
      fail("%s: unexpected expert tensor dims in block %d", f.path().c_str(), b);
    up_off_.push_back(up.offset);
    down_off_.push_back(dn.offset);
  }
  fd_ = ::open(f.path().c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) fail("%s: cannot open for reading experts", f.path().c_str());

  const uint64_t total = static_cast<uint64_t>(L) * kExperts;
  uint64_t nv = std::min<uint64_t>(o.cache_bytes / SB, total);
  uint64_t nh = std::min<uint64_t>(o.host_bytes / SB, total - nv);
  if (nv + nh < total && nh < 2 * kUsed)
    fail("ExpertStore: the host tier holds %llu experts; cold loads need at least %u (RUE_M5N_HOST_MIB)",
         static_cast<unsigned long long>(nh), 2 * kUsed);
  // arenas: VRAM pool (device, not mapped) and host tier (card-readable host memory)
  auto make_slots = [&](uint64_t n, vk::Arena::Kind kind, const char* name, std::vector<std::unique_ptr<vk::Arena>>& arenas,
                        std::vector<std::pair<vk::Arena*, size_t>>& at) {
    const uint64_t per = kMaxArena / SB;
    for (uint64_t done = 0; done < n;) {
      const uint64_t k = std::min(per, n - done);
      vk::Arena::Options ao;
      ao.bytes = k * SB;
      ao.kind = kind;
      ao.prefer_mapped = false;
      ao.concurrent = fill_ == 2 && lru_;   // read and written by the copy queue too
      ao.name = strf("%s%zu", name, arenas.size());
      arenas.push_back(std::make_unique<vk::Arena>(ctx, ao));
      for (uint64_t i = 0; i < k; ++i) at.emplace_back(arenas.back().get(), arenas.back()->alloc(SB).offset);
      done += k;
    }
  };
  make_slots(nv, vk::Arena::Kind::Device, "m5n-pool", pool_, slot_at_);
  make_slots(nh, vk::Arena::Kind::DeviceToHost, "m5n-host", host_, hslot_at_);
  slot_owner_.assign(nv, -1);
  slot_stamp_.assign(nv, 0);
  hslot_owner_.assign(nh, -1);
  hslot_stamp_.assign(nh, 0);
  slot_busy_.assign(nv, 0);
  hslot_busy_.assign(nh, 0);
  vram_of_.assign(total, -1);
  host_of_.assign(total, -1);

  {   // metadata: table u32 [L][512], hdir u64 [L][512], the zero dummy slot; pdir u64 [nv] on the card
    vk::Arena::Options ao;
    table_off_ = 0;
    hdir_off_ = (total * 4 + 255) / 256 * 256;
    ao.bytes = hdir_off_ + total * 8 + 256;
    ao.kind = vk::Arena::Kind::HostToDevice;
    ao.name = "m5n-expert-meta";
    meta_ = std::make_unique<vk::Arena>(ctx, ao);
    meta_->alloc(ao.bytes - 256);
    vk::Arena::Options d;
    d.bytes = SB;
    d.kind = vk::Arena::Kind::DeviceToHost;
    d.name = "m5n-dummy";
    host_.push_back(std::make_unique<vk::Arena>(ctx, d));   // last host arena = the dummy (not a slot)
    host_.back()->alloc(SB);
    std::memset(host_.back()->host(0), 0, SB);
    dummy_addr_ = host_.back()->address(0);
    uint32_t* table = reinterpret_cast<uint32_t*>(meta_->host(table_off_));
    uint64_t* hdir = reinterpret_cast<uint64_t*>(meta_->host(hdir_off_));
    for (uint64_t k = 0; k < total; ++k) {
      table[k] = kMiss;
      hdir[k] = dummy_addr_;
    }
    vk::Arena::Options p;
    p.bytes = std::max<uint64_t>(nv, 1) * 8 + 256;
    p.kind = vk::Arena::Kind::Device;
    p.name = "m5n-pdir";
    pdir_ = std::make_unique<vk::Arena>(ctx, p);
    pdir_->alloc(p.bytes - 256);
    std::vector<uint64_t> pd(std::max<uint64_t>(nv, 1), 0);
    for (uint64_t s = 0; s < nv; ++s) pd[s] = slot_at_[s].first->address(slot_at_[s].second);
    pdir_->upload(0, pd.data(), pd.size() * 8);
  }

  // warm-start order: by the rank's counts (descending, stable), else expert-major (every layer's expert 0, then 1, ...)
  std::vector<uint32_t> order(total), cnt;
  if (o.rank_file != "none") {
    cnt.resize(total);
    if (o.rank_file.empty()) {   // the built-in rank
      static const unsigned char kRank[] = {
#include "m5n_rank.inc"
      };
      if (sizeof kRank == total * 4) std::memcpy(cnt.data(), kRank, sizeof kRank);
      else cnt.clear();   // not Mistral 5 Nano's 28 MoE layers (a test model): by expert id
    } else {
      std::ifstream in(o.rank_file, std::ios::binary);
      if (!in.read(reinterpret_cast<char*>(cnt.data()), static_cast<std::streamsize>(total * 4)))
        fail("RUE_M5N_RANK=%s: expected %llu u32 counts (%d MoE layers x 512)", o.rank_file.c_str(),
             static_cast<unsigned long long>(total), L);
    }
  }
  if (!cnt.empty()) {
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
  } else {
    size_t i = 0;
    for (uint32_t e = 0; e < kExperts; ++e)
      for (int l = 0; l < L; ++l) order[i++] = static_cast<uint32_t>(l) * kExperts + e;
  }
  cold_total_ = total - nv - nh;
  count_.assign(total, 0.0f);
  if (!cnt.empty()) {   // the rank seeds the counts as if 256 tokens had been read (per layer: 2560 picks)
    for (int l = 0; l < L; ++l) {
      double sum = 0;
      for (uint32_t e = 0; e < kExperts; ++e) sum += cnt[static_cast<size_t>(l) * kExperts + e];
      if (sum > 0)
        for (uint32_t e = 0; e < kExperts; ++e)
          count_[static_cast<size_t>(l) * kExperts + e] = static_cast<float>(cnt[static_cast<size_t>(l) * kExperts + e] / sum * 256.0 * kUsed);
    }
  }

  // fill: VRAM experts are staged through the (still empty) host tier slots, then the host tier gets its own
  const double t0 = now_s();
  ref::ThreadPool pool(std::max(1, o.threads));
  auto load_batch = [&](const std::vector<std::pair<uint32_t, uint8_t*>>& items) {
    pool.parallel_for(items.size(), 1, [&](size_t b, size_t e) {
      thread_local std::vector<uint8_t> tmp;
      tmp.resize(kTensorBytes);
      for (size_t i = b; i < e; ++i)
        load_into(items[i].second, static_cast<int>(items[i].first / kExperts), static_cast<int>(items[i].first % kExperts), tmp.data());
    });
  };
  uint32_t* table = reinterpret_cast<uint32_t*>(meta_->host(table_off_));
  uint64_t* hdir = reinterpret_cast<uint64_t*>(meta_->host(hdir_off_));
  std::vector<uint8_t> stage_buf;
  const uint64_t stage_n = nh ? std::min<uint64_t>(nh, 256) : 0;
  if (nv && !stage_n) stage_buf.resize(SB * 16);
  for (uint64_t done = 0; done < nv;) {
    const uint64_t k = stage_n ? std::min(stage_n, nv - done) : std::min<uint64_t>(16, nv - done);
    std::vector<std::pair<uint32_t, uint8_t*>> items;
    for (uint64_t i = 0; i < k; ++i)
      items.emplace_back(order[done + i], stage_n ? hslot_at_[i].first->host(hslot_at_[i].second) : stage_buf.data() + i * SB);
    load_batch(items);
    if (stage_n) {
      ctx.one_shot([&](VkCommandBuffer cb) {
        for (uint64_t i = 0; i < k; ++i) {
          VkBufferCopy c{hslot_at_[i].second, slot_at_[done + i].second, SB};
          vkCmdCopyBuffer(cb, hslot_at_[i].first->buffer(), slot_at_[done + i].first->buffer(), 1, &c);
        }
      });
    } else {
      for (uint64_t i = 0; i < k; ++i) slot_at_[done + i].first->upload(slot_at_[done + i].second, stage_buf.data() + i * SB, SB);
    }
    for (uint64_t i = 0; i < k; ++i) {
      const uint32_t key = order[done + i];
      slot_owner_[done + i] = static_cast<int32_t>(key);
      vram_of_[key] = static_cast<int32_t>(done + i);
      table[key] = static_cast<uint32_t>(done + i);
    }
    done += k;
  }
  {
    std::vector<std::pair<uint32_t, uint8_t*>> items;
    for (uint64_t h = 0; h < nh; ++h) items.emplace_back(order[nv + h], hslot_at_[h].first->host(hslot_at_[h].second));
    load_batch(items);
    for (uint64_t h = 0; h < nh; ++h) {
      const uint32_t key = order[nv + h];
      hslot_owner_[h] = static_cast<int32_t>(key);
      host_of_[key] = static_cast<int32_t>(h);
      hdir[key] = hslot_at_[h].first->address(hslot_at_[h].second);
    }
  }
  tmp_.resize(kTensorBytes);
  if (o.verbose)
    std::fprintf(stderr, "m5n experts: %d MoE layers, %llu experts: %llu in VRAM, %llu in the host tier, %llu cold; loaded in %.1f s\n", L,
                 static_cast<unsigned long long>(total), static_cast<unsigned long long>(nv), static_cast<unsigned long long>(nh),
                 static_cast<unsigned long long>(cold_total_), now_s() - t0);
}

ExpertStore::~ExpertStore() {
  if (tl_ != VK_NULL_HANDLE) {
    if (tl_sub_ > 0) {
      VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
      wi.semaphoreCount = 1;
      wi.pSemaphores = &tl_;
      wi.pValues = &tl_sub_;
      vkWaitSemaphores(ctx_.device(), &wi, 10ull * 1000000000ull);
    }
    vkDestroySemaphore(ctx_.device(), tl_, nullptr);
  }
  if (cpool_ != VK_NULL_HANDLE) vkDestroyCommandPool(ctx_.device(), cpool_, nullptr);
  if (fd_ >= 0) ::close(fd_);
}

uint64_t ExpertStore::copies_done() {
  if (tl_ == VK_NULL_HANDLE || tl_done_ >= tl_sub_) return tl_done_;
  uint64_t v = 0;
  RUE_VK(vkGetSemaphoreCounterValue(ctx_.device(), tl_, &v));
  tl_done_ = v;
  return v;
}

void ExpertStore::wait_copies(uint64_t value) {
  if (value <= tl_done_ || value <= copies_done()) return;
  const double t0 = now_s();
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1;
  wi.pSemaphores = &tl_;
  wi.pValues = &value;
  const VkResult r = vkWaitSemaphores(ctx_.device(), &wi, 10ull * 1000000000ull);
  if (r != VK_SUCCESS) fail("ExpertStore: expert copies did not finish within 10 s (vkWaitSemaphores %d)", static_cast<int>(r));
  copies_done();
  ++st_.host_waits;
  st_.host_wait_ms += (now_s() - t0) * 1000.0;
}

// One submit on the copy queue: a barrier against the copies submitted before (same queue), the demotes, a barrier, the fills,
// and a barrier that makes the host-tier writes visible to the host; signals tl_ = ++tl_sub_.
void ExpertStore::submit_copies(const std::vector<ExpertCopy>& copies) {
  VkDevice dev = ctx_.device();
  if (tl_ == VK_NULL_HANDLE) {
    VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    si.pNext = &ti;
    RUE_VK(vkCreateSemaphore(dev, &si, nullptr, &tl_));
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = ctx_.copy_queue_family();
    RUE_VK(vkCreateCommandPool(dev, &pi, nullptr, &cpool_));
    ccb_.resize(64);
    ccb_val_.assign(ccb_.size(), 0);
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = cpool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = static_cast<uint32_t>(ccb_.size());
    RUE_VK(vkAllocateCommandBuffers(dev, &ai, ccb_.data()));
  }
  const size_t i = ccb_i_;
  ccb_i_ = (ccb_i_ + 1) % ccb_.size();
  wait_copies(ccb_val_[i]);   // the buffer's previous use
  VkCommandBuffer cb = ccb_[i];
  RUE_VK(vkResetCommandBuffer(cb, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  RUE_VK(vkBeginCommandBuffer(cb, &bi));
  auto bar = [&](VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
  };
  const VkAccessFlags2 rw = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  bar(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rw);
  const size_t SB = slot_bytes();
  bool dem = false;
  for (const ExpertCopy& c : copies)
    if (c.demote) {
      VkBufferCopy r{c.src_off, c.dst_off, SB};
      vkCmdCopyBuffer(cb, c.src->buffer(), c.dst->buffer(), 1, &r);
      dem = true;
    }
  if (dem) bar(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, rw);
  for (const ExpertCopy& c : copies)
    if (!c.demote) {
      VkBufferCopy r{c.src_off, c.dst_off, SB};
      vkCmdCopyBuffer(cb, c.src->buffer(), c.dst->buffer(), 1, &r);
    }
  bar(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
  RUE_VK(vkEndCommandBuffer(cb));
  const uint64_t v = ++tl_sub_;
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = cb;
  VkSemaphoreSubmitInfo sg{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  sg.semaphore = tl_;
  sg.value = v;
  sg.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &ci;
  si.signalSemaphoreInfoCount = 1;
  si.pSignalSemaphoreInfos = &sg;
  RUE_VK(vkQueueSubmit2(ctx_.copy_queue(), 1, &si, VK_NULL_HANDLE));
  ccb_val_[i] = v;
  ++st_.copy_batches;
}

uint64_t ExpertStore::table_addr(int l) const { return meta_->address(table_off_ + static_cast<size_t>(l) * kExperts * 4); }
uint64_t ExpertStore::hdir_addr(int l) const { return meta_->address(hdir_off_ + static_cast<size_t>(l) * kExperts * 8); }
uint64_t ExpertStore::pdir_addr() const { return pdir_->address(0); }

void ExpertStore::load_into(uint8_t* dst, int l, int e, uint8_t* tmp) const {
  const uint64_t offs[2] = {up_off_[l] + static_cast<uint64_t>(e) * kTensorBytes, down_off_[l] + static_cast<uint64_t>(e) * kTensorBytes};
  for (int t = 0; t < 2; ++t) {
    pread_all(fd_, tmp, kTensorBytes, offs[t], "expert source");
    mx_tiles(tmp, dst + t * kTensorBytes, kTensorBytes / 17);
    ::posix_fadvise(fd_, static_cast<off_t>(offs[t]), static_cast<off_t>(kTensorBytes), POSIX_FADV_DONTNEED);
  }
}

// host-tier victim: a slot not touched by this mail (stamp < now); a copy of an expert that also sits in VRAM goes first (dropping
// it loses nothing), then the least recently used. With policy lru the tiers stay nearly exclusive this way: VRAM + host tier
// hold vram_slots + host_slots distinct experts instead of host_slots (VRAM victims without a host copy are demoted, on_mail).
int ExpertStore::host_victim(uint64_t now) const {
  int best = -1;
  uint64_t bs = UINT64_MAX;
  for (size_t h = 0; h < hslot_stamp_.size(); ++h) {
    if (hslot_stamp_[h] >= now || hslot_busy_[h] > tl_done_) continue;   // this mail's picks; copies in flight (fill=async)
    const int32_t o = hslot_owner_[h];
    const uint64_t k = (o >= 0 && vram_of_[static_cast<size_t>(o)] >= 0) ? 0 : hslot_stamp_[h] + 1;
    if (k < bs) {
      bs = k;
      best = static_cast<int>(h);
      if (k == 0) break;
    }
  }
  return best;
}

// the same; fill=async: when every candidate has copies in flight, wait for the copy queue and look again
int ExpertStore::host_victim_wait(uint64_t now) {
  int h = host_victim(now);
  if (h < 0 && tl_sub_ > tl_done_) {
    wait_copies(tl_sub_);
    h = host_victim(now);
  }
  return h;
}

int ExpertStore::vram_victim(uint64_t now) const {
  int best = -1;
  uint64_t bs = UINT64_MAX;
  for (size_t s = 0; s < slot_stamp_.size(); ++s)
    if (slot_stamp_[s] < now && slot_stamp_[s] < bs) {
      bs = slot_stamp_[s];
      best = static_cast<int>(s);
    }
  return best;
}

void ExpertStore::begin_token() {
  ++st_.tokens;
  fills_this_token_ = 0;
}

void ExpertStore::load_cold(int l, const std::vector<std::pair<uint32_t, int>>& cold, uint64_t* hdir) {
  if (cold.empty()) return;
  const double tc = now_s();
  if (cold.size() == 1) {
    load_into(hslot_at_[cold[0].second].first->host(hslot_at_[cold[0].second].second), l, static_cast<int>(cold[0].first % kExperts), tmp_.data());
  } else {
    static ref::ThreadPool pool(static_cast<int>(kUsed));
    pool.parallel_for(cold.size(), 1, [&](size_t b, size_t e) {
      thread_local std::vector<uint8_t> tmp;
      tmp.resize(kTensorBytes);
      for (size_t i = b; i < e; ++i)
        load_into(hslot_at_[cold[i].second].first->host(hslot_at_[cold[i].second].second), l, static_cast<int>(cold[i].first % kExperts), tmp.data());
    });
  }
  for (auto& c : cold) hdir[c.first] = hslot_at_[c.second].first->address(hslot_at_[c.second].second);
  st_.cold_ms += (now_s() - tc) * 1000.0;
}

void ExpertStore::prepare_batch(int l, const uint32_t* mails, size_t n) {
  const double t0 = now_s();
  if (fill_ == 2 && lru_ && tl_sub_ > copies_done()) wait_copies(tl_sub_);
  const uint64_t now = ++stamp_;
  uint64_t* hdir = reinterpret_cast<uint64_t*>(meta_->host(hdir_off_));
  // stamp every pick first: no expert of this layer's batch can be the victim of a cold load
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* mail = mails + t * 64;
    for (uint32_t j = 0; j < kUsed; ++j) {
      const uint32_t id = mail[j];
      if (id >= kExperts) fail("m5n router of MoE layer %d picked expert %u (prefill token %zu, mail flags %08x)", l, id, t, mail[32]);
      const uint32_t key = static_cast<uint32_t>(l) * kExperts + id;
      if (vram_of_[key] >= 0) slot_stamp_[vram_of_[key]] = now;
      if (host_of_[key] >= 0) hslot_stamp_[host_of_[key]] = now;
    }
  }
  std::vector<std::pair<uint32_t, int>> cold;
  std::vector<uint8_t> seen(kExperts, 0);
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* mail = mails + t * 64;
    for (uint32_t j = 0; j < kUsed; ++j) {
      const uint32_t key = static_cast<uint32_t>(l) * kExperts + mail[j];
      ++st_.picks;
      count_[key] += 1.0f;
      if (mail[20 + j] != kMiss) {
        ++st_.vram_hits;
        continue;
      }
      if (host_of_[key] >= 0 && !seen[mail[j]]) {
        ++st_.host_hits;
        continue;
      }
      ++st_.cold;   // a pick of an expert that was cold when the batch reached this layer
      if (seen[mail[j]]) continue;
      seen[mail[j]] = 1;
      const int h = host_victim_wait(now);
      if (h < 0)
        fail("ExpertStore: prefill: the host tier (%u slots) cannot hold the cold experts of MoE layer %d next to the batch's other picks "
             "(%zu tokens); use a smaller RUE_M5N_PREFILL or a larger host tier", host_slots(), l, n);
      drop_host(h, hdir);
      hslot_owner_[h] = static_cast<int32_t>(key);
      hslot_stamp_[h] = now;
      host_of_[key] = h;
      cold.emplace_back(key, h);
    }
  }
  load_cold(l, cold, hdir);
  st_.mail_ms += (now_s() - t0) * 1000.0;
}

void ExpertStore::on_mail(int l, uint32_t* mail, std::vector<ExpertCopy>& copies) {
  const double t0 = now_s();
  const uint64_t now = ++stamp_;
  uint32_t* table = reinterpret_cast<uint32_t*>(meta_->host(table_off_));
  uint64_t* hdir = reinterpret_cast<uint64_t*>(meta_->host(hdir_off_));
  uint32_t keys[kUsed];
  for (uint32_t j = 0; j < kUsed; ++j) {
    const uint32_t id = mail[j];
    if (id >= kExperts) fail("m5n router of MoE layer %d picked expert %u (mail flags %08x)", l, id, mail[32]);
    keys[j] = static_cast<uint32_t>(l) * kExperts + id;
    count_[keys[j]] += 1.0f;
    if (vram_of_[keys[j]] >= 0) slot_stamp_[vram_of_[keys[j]]] = now;
    if (host_of_[keys[j]] >= 0) hslot_stamp_[host_of_[keys[j]]] = now;
  }
  st_.picks += kUsed;
  if (fill_ == 2 && lru_) {   // copies in flight: a hit's slot still being filled -> the next main submit waits; a host-tier
    copies_done();            // slot still being written (a demote) -> the host waits (the host workers may read it)
    for (uint32_t j = 0; j < kUsed; ++j) {
      const int32_t s = vram_of_[keys[j]], h = host_of_[keys[j]];
      if (mail[20 + j] != kMiss) {
        if (slot_busy_[static_cast<size_t>(s)] > tl_done_) gpu_wait_ = std::max(gpu_wait_, slot_busy_[static_cast<size_t>(s)]);
      } else if (h >= 0 && hslot_busy_[static_cast<size_t>(h)] > tl_done_) {
        wait_copies(hslot_busy_[static_cast<size_t>(h)]);
      }
    }
    if (gpu_wait_ > tl_done_) ++st_.gpu_waits;
    else gpu_wait_ = 0;
  }
  // cold picks: into the least recently used host-tier slots (not one of this layer's picks), loaded in parallel
  std::vector<std::pair<uint32_t, int>> cold;
  for (uint32_t j = 0; j < kUsed; ++j) {
    const uint32_t key = keys[j];
    if (mail[20 + j] != kMiss) {
      ++st_.vram_hits;
      continue;
    }
    if (host_of_[key] >= 0) {
      ++st_.host_hits;
      continue;
    }
    const int h = host_victim_wait(now);
    if (h < 0) fail("ExpertStore: no host-tier slot free for a cold expert");
    drop_host(h, hdir);
    hslot_owner_[h] = static_cast<int32_t>(key);
    hslot_stamp_[h] = now;
    host_of_[key] = h;
    cold.emplace_back(key, h);
    ++st_.cold;
  }
  load_cold(l, cold, hdir);
  // policy lru: every miss gets the least recently used VRAM slot (not one of this layer's picks); the copy comes from its host-tier slot
  if (lru_ && !slot_owner_.empty()) {
    for (uint32_t j = 0; j < kUsed; ++j) {
      if (mail[20 + j] != kMiss) continue;
      if (o_.fill_max >= 0 && fills_this_token_ >= o_.fill_max) break;
      const int s = vram_victim(now);
      if (s < 0) break;
      const uint32_t key = keys[j];
      if (slot_owner_[s] >= 0) {
        const int32_t o = slot_owner_[s];
        vram_of_[o] = -1;
        table[o] = kMiss;
        if (host_of_[o] < 0) {   // demote: the evicted expert's only copy is this slot; copy it into the host tier first
          const int h2 = host_victim_wait(now);
          if (h2 >= 0) {
            drop_host(h2, hdir);
            hslot_owner_[h2] = o;
            hslot_stamp_[h2] = now;   // keeps later victim searches of this mail off it
            host_of_[o] = h2;
            hdir[o] = hslot_at_[h2].first->address(hslot_at_[h2].second);
            copies.push_back(ExpertCopy{slot_at_[s].first, slot_at_[s].second, hslot_at_[h2].first, hslot_at_[h2].second, true});
            if (fill_ == 2) hslot_busy_[static_cast<size_t>(h2)] = tl_sub_ + 1;
            ++st_.demotes;
          }
        }
      }
      slot_owner_[s] = static_cast<int32_t>(key);
      slot_stamp_[s] = now;
      vram_of_[key] = s;
      table[key] = static_cast<uint32_t>(s);
      const int h = host_of_[key];
      copies.push_back(ExpertCopy{hslot_at_[h].first, hslot_at_[h].second, slot_at_[s].first, slot_at_[s].second});
      if (fill_ == 2) slot_busy_[static_cast<size_t>(s)] = hslot_busy_[static_cast<size_t>(h)] = tl_sub_ + 1;
      if (fill_ == 0) {   // before: the expert kernels of this layer read the new slot
        mail[20 + j] = static_cast<uint32_t>(s);
        mail[30] &= ~(1u << j);
        mail[31] -= 1;
      }
      ++fills_this_token_;
      ++st_.fills;
    }
    if (fill_ == 2 && !copies.empty()) {
      submit_copies(copies);
      copies.clear();
    }
  }
  st_.mail_ms += (now_s() - t0) * 1000.0;
}

uint32_t ExpertStore::reseed() {
  if (slot_owner_.empty()) return 0;
  const double t0 = now_s();
  if (fill_ == 2 && lru_ && tl_sub_ > copies_done()) wait_copies(tl_sub_);
  const size_t total = vram_of_.size(), nv = slot_owner_.size();
  uint32_t* table = reinterpret_cast<uint32_t*>(meta_->host(table_off_));
  uint64_t* hdir = reinterpret_cast<uint64_t*>(meta_->host(hdir_off_));
  // wanted: the nv highest counts (ties: already in VRAM, then the lower key)
  std::vector<uint32_t> keys(total);
  std::iota(keys.begin(), keys.end(), 0u);
  auto better = [&](uint32_t a, uint32_t b) {
    if (count_[a] != count_[b]) return count_[a] > count_[b];
    const bool va = vram_of_[a] >= 0, vb = vram_of_[b] >= 0;
    if (va != vb) return va;
    return a < b;
  };
  std::nth_element(keys.begin(), keys.begin() + static_cast<long>(nv), keys.end(), better);
  std::vector<uint8_t> want(total, 0);
  for (size_t i = 0; i < nv; ++i) want[keys[i]] = 1;
  // incoming: wanted, not in VRAM, with a host-tier copy (the copy source), most picked first
  std::vector<uint32_t> in;
  for (size_t i = 0; i < nv; ++i)
    if (vram_of_[keys[i]] < 0 && host_of_[keys[i]] >= 0) in.push_back(keys[i]);
  std::sort(in.begin(), in.end(), better);
  // victims: VRAM slots that hold an unwanted expert (or none), least picked first
  std::vector<uint32_t> vic;
  for (size_t s = 0; s < nv; ++s)
    if (slot_owner_[s] < 0 || !want[static_cast<size_t>(slot_owner_[s])]) vic.push_back(static_cast<uint32_t>(s));
  std::sort(vic.begin(), vic.end(), [&](uint32_t a, uint32_t b) {
    const float ca = slot_owner_[a] < 0 ? -1.0f : count_[static_cast<size_t>(slot_owner_[a])];
    const float cb = slot_owner_[b] < 0 ? -1.0f : count_[static_cast<size_t>(slot_owner_[b])];
    return ca != cb ? ca < cb : a < b;
  });
  const size_t m = std::min(in.size(), vic.size());
  std::vector<uint8_t> is_vic(nv, 0), is_src(hslot_owner_.size(), 0);
  for (size_t i = 0; i < m; ++i) {
    is_vic[vic[i]] = 1;
    is_src[static_cast<size_t>(host_of_[in[i]])] = 1;
  }
  // demote targets for victims without a host copy: host slots that are free, hold a copy of an expert that stays in VRAM, or hold
  // the least picked host-only experts that are not wanted (never a fill source)
  std::vector<uint32_t> dt;
  for (size_t h = 0; h < hslot_owner_.size(); ++h) {
    if (is_src[h]) continue;
    const int32_t o = hslot_owner_[h];
    if (o >= 0 && want[static_cast<size_t>(o)] && vram_of_[static_cast<size_t>(o)] < 0) continue;   // a wanted expert's only copy
    if (o >= 0 && vram_of_[static_cast<size_t>(o)] >= 0 && is_vic[static_cast<size_t>(vram_of_[static_cast<size_t>(o)])]) continue;
    dt.push_back(static_cast<uint32_t>(h));
  }
  auto dkey = [&](uint32_t h) -> float {
    const int32_t o = hslot_owner_[h];
    if (o < 0) return -2.0f;
    if (vram_of_[static_cast<size_t>(o)] >= 0) return -1.0f;
    return count_[static_cast<size_t>(o)];
  };
  std::sort(dt.begin(), dt.end(), [&](uint32_t a, uint32_t b) { return dkey(a) != dkey(b) ? dkey(a) < dkey(b) : a < b; });
  size_t di = 0;
  std::vector<ExpertCopy> dem, fil;
  const uint64_t now = ++stamp_;
  uint32_t moved = 0;
  for (size_t i = 0; i < m; ++i) {
    const uint32_t s = vic[i], key = in[i];
    const int32_t o = slot_owner_[s];
    if (o >= 0 && host_of_[static_cast<size_t>(o)] < 0) {   // demote first: the victim's only copy
      if (di >= dt.size()) continue;                          // nowhere to keep it: leave this slot alone
      const uint32_t h2 = dt[di++];
      drop_host(static_cast<int>(h2), hdir);
      hslot_owner_[h2] = o;
      hslot_stamp_[h2] = now;
      host_of_[static_cast<size_t>(o)] = static_cast<int32_t>(h2);
      hdir[o] = hslot_at_[h2].first->address(hslot_at_[h2].second);
      dem.push_back(ExpertCopy{slot_at_[s].first, slot_at_[s].second, hslot_at_[h2].first, hslot_at_[h2].second, true});
    }
    if (o >= 0) {
      vram_of_[static_cast<size_t>(o)] = -1;
      table[o] = kMiss;
    }
    const int32_t h = host_of_[key];
    fil.push_back(ExpertCopy{hslot_at_[static_cast<size_t>(h)].first, hslot_at_[static_cast<size_t>(h)].second, slot_at_[s].first, slot_at_[s].second});
    slot_owner_[s] = static_cast<int32_t>(key);
    slot_stamp_[s] = now;
    vram_of_[key] = static_cast<int32_t>(s);
    table[key] = s;
    ++moved;
  }
  if (!fil.empty()) {
    const size_t SB = slot_bytes();
    ctx_.one_shot([&](VkCommandBuffer cb) {
      for (const ExpertCopy& c : dem) {
        VkBufferCopy r{c.src_off, c.dst_off, SB};
        vkCmdCopyBuffer(cb, c.src->buffer(), c.dst->buffer(), 1, &r);
      }
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo di2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di2.memoryBarrierCount = 1;
      di2.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(cb, &di2);
      for (const ExpertCopy& c : fil) {
        VkBufferCopy r{c.src_off, c.dst_off, SB};
        vkCmdCopyBuffer(cb, c.src->buffer(), c.dst->buffer(), 1, &r);
      }
      vkCmdPipelineBarrier2(cb, &di2);
    });
  }
  for (float& c : count_) c *= 0.5f;
  ++st_.reseeds;
  st_.reseed_moved += moved;
  st_.reseed_ms += (now_s() - t0) * 1000.0;
  return moved;
}

// forget host-tier slot h's owner (it stays reachable if it also sits in VRAM, else it becomes cold)
void ExpertStore::drop_host(int h, uint64_t* hdir) {
  const int32_t o = hslot_owner_[h];
  if (o < 0) return;
  host_of_[o] = -1;
  hdir[o] = dummy_addr_;
  hslot_owner_[h] = -1;
}

std::string ExpertStore::describe() const {
  const double gb = 1e9, SB = static_cast<double>(slot_bytes());
  return strf("experts: policy %s%s, %d MoE layers x 512; VRAM %u slots (%.2f GB), host tier %u slots (%.2f GB), %llu cold",
              lru_ ? "lru" : "static", lru_ ? (fill_ == 0 ? " fill=before" : fill_ == 1 ? " fill=after" : " fill=async") : "", n_moe(), vram_slots(),
              vram_slots() * SB / gb, host_slots(), host_slots() * SB / gb, static_cast<unsigned long long>(cold_total_));
}

}  // namespace rue::nc
