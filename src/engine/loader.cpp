#include "engine/loader.hpp"
#include "vk/cache_policy.hpp"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <cmath>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace rue::engine {

uint64_t checksum64(const uint8_t* p, size_t n) {
  constexpr uint64_t k1 = 0x9E3779B97F4A7C15ull, k2 = 0xC2B2AE3D27D4EB4Full;
  uint64_t a = 0x1234, b = 0x5678, c = 0x9abc, d = 0xdef0;
  size_t i = 0;
  auto rotl = [](uint64_t x, int r) { return (x << r) | (x >> (64 - r)); };
  for (; i + 32 <= n; i += 32) {
    uint64_t w[4];
    std::memcpy(w, p + i, 32);
    a = rotl(a ^ (w[0] * k2), 29) * k1;
    b = rotl(b ^ (w[1] * k2), 31) * k1;
    c = rotl(c ^ (w[2] * k2), 33) * k1;
    d = rotl(d ^ (w[3] * k2), 37) * k1;
  }
  uint64_t tail = 0;
  for (; i < n; ++i) tail = (tail << 8 | p[i]) * k1 + i;
  return rotl(a, 1) + rotl(b, 7) + rotl(c, 12) + rotl(d, 18) + tail * k2 + n;
}

uint64_t codec_chunk_tiles(const quant::LtlCodec& codec) {
  static std::mutex mu;
  static std::unordered_map<const quant::LtlCodec*, uint64_t> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(&codec);
  if (it != cache.end()) return it->second;
  const uint64_t total = 192;   // tiles of the probe tensor (a multiple of every candidate)
  std::vector<uint8_t> src(total * codec.tile_bytes), whole(src.size()), part(src.size());
  uint64_t x = 0x9E3779B97F4A7C15ull ^ static_cast<uint64_t>(codec.type);
  for (auto& b : src) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    b = static_cast<uint8_t>(x >> 24);
  }
  codec.repack(src.data(), whole.data(), total);
  uint64_t found = 0;
  for (uint64_t g : {1ull, 2ull, 4ull, 8ull, 16ull, 32ull, 64ull}) {
    std::fill(part.begin(), part.end(), 0);
    for (uint64_t a = 0; a < total; a += g) codec.repack(src.data() + a * codec.tile_bytes, part.data() + a * codec.tile_bytes, std::min(g, total - a));
    if (part == whole) {
      found = g;
      break;
    }
  }
  cache[&codec] = found;
  return found;
}

const DevTensor* DeviceModel::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}
const DevTensor& DeviceModel::get(const std::string& name) const {
  const DevTensor* t = find(name);
  if (!t) fail("tensor '%s' is not on the device (not in the manifest, or host-only / skipped)", name.c_str());
  return *t;
}
const DevTensor& DeviceModel::get(int layer, const char* role) const { return get(layer < 0 ? std::string(role) : strf("blk.%d.%s", layer, role)); }

std::vector<uint8_t> DeviceModel::read_back(const DevTensor& t) const {
  std::vector<uint8_t> out(t.alloc.size);
  t.alloc.download(out.data(), out.size());
  if (t.ltl) {
    const quant::LtlCodec* c = quant::ltl_codec(t.src->type);
    std::vector<uint8_t> g(out.size());
    c->unrepack(out.data(), g.data(), out.size() / c->tile_bytes);
    return g;
  }
  return out;
}

namespace {
struct Chunk {
  uint32_t tensor;    // index into DeviceModel::tensors_
  uint64_t off, len;  // inside the tensor
  uint64_t src_key;   // order key: position in the file
};
}  // namespace

std::unique_ptr<DeviceModel> DeviceModel::load(vk::Context& ctx, const gguf::File& model, const LoadOptions& opts, LoadReport* report) {
  LoadReport local;
  LoadReport& rep = report ? *report : local;
  rep = LoadReport{};
  RssSampler sampler;
  const double t_start = now_s();
  std::unique_ptr<DeviceModel> dm(new DeviceModel());

  // ---- plan, then refuse early when the card cannot hold it ----------------------------------------------------------
  double t0 = now_s();
  ManifestOptions mo;
  mo.include_mtp = opts.include_mtp;
  mo.host_head = opts.host_head;
  PlanOptions po;
  po.use_codecs = opts.use_codecs;
  // Study switch: the hyper-connection matrices of the first N blocks (about 8.6 MiB per block) stay allocating in the Infinity Cache
  // while the rest of the weights stream past it. Default 1 block (25 us of a 3,711 us token with the two kernel switches RUE_R3_GATE and RUE_MOE_PRO; 5 blocks cost more than they save).
  if (const int keep = static_cast<int>(env_long("RUE_IC_RESIDENT_HC", 1)); keep > 0 && vk::icache::enabled())
    po.resident = [keep](const ManifestEntry& e) { return e.layer >= 0 && e.layer < keep && e.role.compare(0, 3, "hc_") == 0; };
  dm->plan_ = plan_model(model, mo, po);
  uint64_t avail = ctx.device_memory_available(opts.reserve);
  {
    // weights that do not fit: the routed experts of the last layers stay in system memory (LoadOptions::host_weights_mib)
    uint64_t want = 0;
    if (opts.host_weights_mib > 0) want = static_cast<uint64_t>(opts.host_weights_mib) << 20;
    else if (opts.host_weights_mib < 0 && dm->plan_.total_bytes + opts.rest_bytes > avail) want = dm->plan_.total_bytes + opts.rest_bytes + opts.optional_bytes - avail;
    if (want > 0) {
      std::map<int, uint64_t> by_layer;   // routed-expert bytes of each layer
      uint64_t experts = 0;
      for (const ManifestEntry& e : dm->plan_.manifest.entries)
        if (e.where == Where::Device && e.expert && e.layer >= 0) {
          by_layer[e.layer] += (e.tensor->nbytes + 255) / 256 * 256;
          experts += e.tensor->nbytes;
        }
      const uint64_t must = dm->plan_.total_bytes + opts.rest_bytes > avail && opts.host_weights_mib <= 0 ? dm->plan_.total_bytes + opts.rest_bytes - avail : want;   // without the optional parts
      if (must > experts)
        throw Error(strf("device memory is short: the model needs %.2f GiB on the card (%.2f GiB with the sequence state and workspaces), the card has %.2f GiB available after a %.0f MiB reserve; "
                         "even with every routed expert (%.2f GiB) in system memory it does not fit: this model needs a card with at least %.0f GiB",
                         dm->plan_.total_bytes / 1073741824.0, (dm->plan_.total_bytes + opts.rest_bytes) / 1073741824.0, avail / 1073741824.0, opts.reserve / 1048576.0,
                         experts / 1073741824.0, std::ceil((dm->plan_.total_bytes + opts.rest_bytes - experts + opts.reserve) / 1073741824.0 / 0.97)));
      // (the card size named above is for the weights, the state and the workspaces; the optional parts are not counted in it)
      want = std::min(want, experts);   // the optional parts do not make the load fail: with all experts moved they are left out as they always were when they do not fit
      std::set<int> chosen;
      uint64_t got = 0;
      for (auto it = by_layer.rbegin(); it != by_layer.rend() && got < want; ++it) {
        chosen.insert(it->first);
        got += it->second;
      }
      po.host = [chosen](const ManifestEntry& e) { return e.expert && e.layer >= 0 && chosen.count(e.layer) != 0; };
      dm->plan_ = plan_model(model, mo, po);
      rep.host_layers = static_cast<int>(chosen.size());
      if (opts.host_weights_mib > 0)
        RUE_WARN("--offload %ld: the routed experts of %zu layers (%.2f GiB) stay in system memory and are read over PCIe, so decoding is slower", opts.host_weights_mib, chosen.size(),
                 dm->plan_.host_bytes / 1073741824.0);
      else
        RUE_WARN("weights do not fit the card (%.2f GiB + %.2f GiB of state and workspaces%s, %.2f GiB available): the routed experts of %zu layers (%.2f GiB) stay in system memory "
                 "and are read over PCIe, so decoding is slower (--offload off refuses instead)",
                 (dm->plan_.total_bytes + dm->plan_.host_bytes) / 1073741824.0, opts.rest_bytes / 1073741824.0,
                 opts.optional_bytes ? strf(" + %.2f GiB for the drafters asked for", opts.optional_bytes / 1073741824.0).c_str() : "", avail / 1073741824.0, chosen.size(),
                 dm->plan_.host_bytes / 1073741824.0);
    }
  }
  rep.plan_s = now_s() - t0;
  const ModelPlan& plan = dm->plan_;
  rep.arenas = plan.arenas.size();
  rep.arena_bytes = plan.total_bytes;
  rep.host_weight_bytes = plan.host_bytes;
  {
    if (plan.host_bytes) {   // the system-memory arenas must fit the host heap the card can map
      uint64_t host_free = 0;
      for (const vk::HeapInfo& h : ctx.heap_budgets())
        if (!h.device_local) host_free = std::max<uint64_t>(host_free, h.budget > h.usage ? h.budget - h.usage : 0);
      if (plan.host_bytes + (1ull << 30) > host_free)
        throw Error(strf("system memory is short for the weights that do not fit the card: %.2f GiB needed, %.2f GiB available to the card (plus 1 GiB kept free)",
                         plan.host_bytes / 1073741824.0, host_free / 1073741824.0));
    }
    // The card gives the memory of a process that has just ended back about 0.1 s after its exit: an engine that is restarted at once would find it short. Wait up to 3 s for it.
    for (int i = 0; i < 60 && plan.total_bytes > avail; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      avail = ctx.device_memory_available(opts.reserve);
    }
    if (plan.total_bytes > avail) {
      std::string heaps;
      for (const vk::HeapInfo& h : ctx.heap_budgets())
        if (h.device_local) heaps += strf(" [heap %u: size %.2f GiB, budget %.2f GiB, in use %.2f GiB]", h.index, h.size / 1073741824.0, h.budget / 1073741824.0, h.usage / 1073741824.0);
      throw Error(strf("device memory is short: the model needs %.2f GiB in %zu arenas, the card has %.2f GiB available after a %.0f MiB reserve (short by %.2f GiB);%s "
                       "close other GPU programs or lower RUE_VRAM_RESERVE_MIB%s",
                       plan.total_bytes / 1073741824.0, plan.arenas.size(), avail / 1073741824.0, opts.reserve / 1048576.0,
                       (plan.total_bytes - avail) / 1073741824.0, heaps.c_str(), opts.host_weights_mib == 0 ? " (--offload off: no expert weights in system memory)" : ""));
    }
  }

  // ---- page cache state of the file ------------------------------------------------------------------------------------
  const gguf::File& f = model;
  if (opts.drop_cache) drop_file_cache(f.path());
  rep.cache_before = measure_residency(f.map().data(), f.map().size()).fraction();
  if (opts.will_need) f.map().will_need(0, f.map().size());

  // ---- arenas ------------------------------------------------------------------------------------------------------------
  t0 = now_s();
  for (size_t a = 0; a < plan.arenas.size(); ++a) {
    vk::Arena::Options ao;
    ao.bytes = static_cast<size_t>(plan.arenas[a].used);
    ao.kind = plan.arenas[a].host ? vk::Arena::Kind::DeviceToHost : vk::Arena::Kind::Device;   // host: cached system memory the card reads over PCIe
    ao.prefer_mapped = true;
    ao.name = plan.arenas[a].resident ? std::string("resident-hc") : plan.arenas[a].host ? strf("weights%zu-host", a) : strf("weights%zu", a);
    ao.stream = !plan.arenas[a].resident && !plan.arenas[a].host;   // every weight is read once per token: it need not push other data out of the Infinity Cache
    dm->arenas_.push_back(std::make_unique<vk::Arena>(ctx, ao));
  }
  rep.direct_mapped = !dm->arenas_.empty() && dm->arenas_[0]->direct_mapped_vram();
  rep.alloc_s = now_s() - t0;

  // ---- tensor table ---------------------------------------------------------------------------------------------------
  std::vector<Chunk> chunks;
  for (size_t a = 0; a < plan.arenas.size(); ++a) {
    for (const PlacedTensor& pt : plan.arenas[a].tensors) {
      const ManifestEntry& e = plan.manifest.entries[pt.entry];
      DevTensor dt;
      dt.alloc.arena = dm->arenas_[a].get();
      dt.alloc.offset = static_cast<size_t>(pt.offset);
      dt.alloc.size = static_cast<size_t>(pt.bytes);
      dt.alloc.address = dm->arenas_[a]->address(static_cast<size_t>(pt.offset));
      dt.src = e.tensor;
      dt.layer = e.layer;
      dt.role = e.role;
      dt.arena = static_cast<uint32_t>(a);
      dt.ltl = pt.codec != nullptr;
      const uint32_t ti = static_cast<uint32_t>(dm->tensors_.size());
      dm->index_[e.tensor->name] = dm->tensors_.size();
      dm->tensors_.push_back(dt);
      uint64_t unit = opts.chunk_bytes;
      if (pt.codec) {
        const uint64_t g = codec_chunk_tiles(*pt.codec);
        unit = g ? std::max<uint64_t>(g * pt.codec->tile_bytes, unit / (g * pt.codec->tile_bytes) * g * pt.codec->tile_bytes) : pt.bytes;
      }
      for (uint64_t off = 0; off < pt.bytes; off += unit) chunks.push_back(Chunk{ti, off, std::min(unit, pt.bytes - off), e.tensor->offset + off});
    }
  }
  rep.tensors = dm->tensors_.size();
  std::sort(chunks.begin(), chunks.end(), [](const Chunk& x, const Chunk& y) { return x.src_key < y.src_key; });

  // ---- upload ----------------------------------------------------------------------------------------------------------
  t0 = now_s();
  const unsigned nthreads = std::max(1u, opts.threads);
  rep.threads = nthreads;
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> conv_ns{0}, conv_bytes{0}, up_bytes{0};
  std::mutex staged_mu, err_mu;
  std::string first_error;
  auto worker = [&] {
    std::vector<uint8_t> bounce;
    try {
      for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= chunks.size()) break;
        const Chunk& c = chunks[i];
        DevTensor& dt = dm->tensors_[c.tensor];
        if (opts.populate_source) f.map().populate(static_cast<size_t>(dt.src->offset + c.off), static_cast<size_t>(c.len));
        const uint8_t* src = dt.src->data + c.off;
        const uint8_t* payload = src;
        if (dt.ltl) {
          const quant::LtlCodec* codec = quant::ltl_codec(dt.src->type);
          bounce.resize(static_cast<size_t>(c.len));
          auto a = std::chrono::steady_clock::now();
          codec->repack(src, bounce.data(), c.len / codec->tile_bytes);
          conv_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count());
          conv_bytes += c.len;
          payload = bounce.data();
        }
        vk::Arena& ar = *dm->arenas_[dt.arena];
        if (ar.host_visible()) {
          std::memcpy(ar.host(dt.alloc.offset + static_cast<size_t>(c.off)), payload, static_cast<size_t>(c.len));
        } else {
          std::lock_guard<std::mutex> lk(staged_mu);   // the staged path shares one staging buffer
          ar.upload(dt.alloc.offset + static_cast<size_t>(c.off), payload, static_cast<size_t>(c.len));
        }
        up_bytes += c.len;
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(err_mu);
      if (first_error.empty()) first_error = e.what();
      next = chunks.size();
    }
  };
  {
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nthreads; ++t) th.emplace_back(worker);
    for (auto& t : th) t.join();
  }
  if (!first_error.empty()) throw Error("upload failed: " + first_error);
  rep.upload_s = now_s() - t0;
  rep.uploaded_bytes = up_bytes;
  rep.converted_bytes = conv_bytes;
  rep.convert_cpu_s = static_cast<double>(conv_ns) * 1e-9;
  rep.upload_gbps = rep.upload_s > 0 ? static_cast<double>(up_bytes) / rep.upload_s / 1e9 : 0;
  rep.cache_after = measure_residency(f.map().data(), f.map().size()).fraction();


  // ---- verification: read back through a staging copy and compare checksums -------------------------------------------------
  if (opts.verify != Verify::None) {
    t0 = now_s();
    std::vector<size_t> pick;
    if (opts.verify == Verify::All) {
      for (size_t i = 0; i < dm->tensors_.size(); ++i) pick.push_back(i);
    } else {
      // first and last tensor of every type, the largest of every type, plus every 11th tensor
      std::unordered_map<int, std::vector<size_t>> by_type;
      for (size_t i = 0; i < dm->tensors_.size(); ++i) by_type[static_cast<int>(dm->tensors_[i].src->type)].push_back(i);
      for (auto& kv : by_type) {
        auto& v = kv.second;
        pick.push_back(v.front());
        pick.push_back(v.back());
        pick.push_back(*std::max_element(v.begin(), v.end(), [&](size_t a, size_t b) { return dm->tensors_[a].alloc.size < dm->tensors_[b].alloc.size; }));
      }
      for (size_t i = 0; i < dm->tensors_.size(); i += 11) pick.push_back(i);
      std::sort(pick.begin(), pick.end());
      pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
    }
    for (size_t i : pick) {
      const DevTensor& dt = dm->tensors_[i];
      std::vector<uint8_t> back = dm->read_back(dt);   // codec undone: compare with the GGUF bytes
      uint64_t want = checksum64(dt.src->data, static_cast<size_t>(dt.src->nbytes));
      uint64_t got = checksum64(back.data(), back.size());
      ++rep.verify.tensors;
      rep.verify.bytes += back.size();
      if (want != got) {
        ++rep.verify.mismatches;
        rep.verify.failed.push_back(dt.src->name);
      }
    }
    rep.verify.seconds = now_s() - t0;
    rep.verify_s = rep.verify.seconds;
  }

  if (opts.release_host_mappings) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    for (const DevTensor& dt : dm->tensors_) {
      uintptr_t a = reinterpret_cast<uintptr_t>(dt.src->data), b = a + dt.src->nbytes;
      a = (a + page - 1) / page * page;   // only whole pages inside the tensor (neighbours may share a boundary page)
      b = b / page * page;
      if (b > a) madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
    }
  }
  rep.rss_after_release_kb = read_mem_status().rss_kb;
  rep.total_s = now_s() - t_start;
  rep.peak = sampler.stop();
  for (const vk::HeapInfo& h : ctx.heap_budgets())
    if (h.device_local && h.size >= rep.device_budget) {
      rep.device_driver_usage = h.usage;
      rep.device_budget = h.budget;
      rep.device_allocated = ctx.allocated_bytes(h.index);
    }
  return dm;
}

}  // namespace rue::engine
