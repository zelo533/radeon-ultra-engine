#include "engine/plan.hpp"

#include "engine/poison_env.hpp"
#include "common/common.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace rue::engine {

namespace {
struct PoisonState {
  std::atomic<bool> on{false};
  std::atomic<uint32_t> pattern{0};
  PoisonState() {
    if (const auto p = env_pattern32("RUE_PLAN_POISON")) { pattern = *p; on = true; }
  }
};
PoisonState& poison_state() { static PoisonState s; return s; }
}  // namespace

void check_poison_environment() {
  poison_state();   // parses RUE_PLAN_POISON (the other three are parsed where they are used; checked here)
  for (const char* name : {"RUE_STEP_POISON", "RUE_CELL_POISON", "RUE_PREFILL_POISON"}) env_pattern32(name);
}

bool plan_poison_state(uint32_t* pattern) {
  if (pattern) *pattern = poison_state().pattern.load();
  return poison_state().on.load();
}

void set_plan_poison(bool on, uint32_t pattern) {
  poison_state().pattern = pattern;
  poison_state().on = on;
}

PlanDispatch& PlanDispatch::u32(uint32_t o, uint32_t v) {
  size(o + 4);
  std::memcpy(push.data() + o, &v, 4);
  return *this;
}
PlanDispatch& PlanDispatch::f32(uint32_t o, float v) {
  size(o + 4);
  std::memcpy(push.data() + o, &v, 4);
  return *this;
}
std::string PlanDispatch::variant() const { return pipe.spec.str() + (pipe.subgroup ? strf(" w%u", pipe.subgroup) : std::string()); }

void StepPlan::declare(const std::string& name, uint64_t bytes) {
  auto it = buffers_.find(name);
  if (it != buffers_.end()) {
    if (it->second.bytes != bytes || it->second.external) fail("plan: buffer '%s' declared twice with different properties", name.c_str());
    return;
  }
  BufferDecl d;
  d.name = name;
  d.bytes = bytes;
  buffers_[name] = d;
}

void StepPlan::declare_external(const std::string& name, uint64_t address, uint64_t bytes) {
  BufferDecl d;
  d.name = name;
  d.bytes = bytes;
  d.external = true;
  d.address = address;
  buffers_[name] = d;
}

PlanStage& StepPlan::add_stage(const std::string& name, const std::string& group, const std::string& unit) {
  stages_.push_back(PlanStage{name, group, unit, {}});
  return stages_.back();
}

PlanDispatch& StepPlan::add(PlanStage& s, const std::string& kernel, const vk::PipelineDesc& pipe, uint32_t gx, uint32_t gy, uint32_t gz) {
  s.dispatches.emplace_back();
  PlanDispatch& d = s.dispatches.back();
  d.kernel = kernel;
  d.pipe = pipe;
  d.gx = gx;
  d.gy = gy;
  d.gz = gz;
  return d;
}

size_t StepPlan::dispatch_count() const {
  size_t n = 0;
  for (const PlanStage& s : stages_) n += s.dispatches.size();
  return n;
}

std::vector<std::string> StepPlan::validate() const {
  std::vector<std::string> bad;
  std::set<std::string> produced, names;
  for (auto& kv : buffers_)
    if (kv.second.external) produced.insert(kv.first);
  for (size_t si = 0; si < stages_.size(); ++si) {
    const PlanStage& st = stages_[si];
    if (!names.insert(st.name).second) bad.push_back(strf("stage '%s': name used twice", st.name.c_str()));
    std::map<std::string, size_t> writer;   // buffer -> dispatch index that writes it in this stage
    for (size_t di = 0; di < st.dispatches.size(); ++di) {
      const PlanDispatch& d = st.dispatches[di];
      auto check_decl = [&](const std::string& n, const char* what) {
        if (!buffers_.count(n)) bad.push_back(strf("stage '%s' dispatch %zu (%s): %s buffer '%s' is not declared", st.name.c_str(), di, d.kernel.c_str(), what, n.c_str()));
      };
      for (const auto& r : d.reads) check_decl(r, "read");
      for (const auto& w : d.writes) check_decl(w, "written");
      for (const PushPatch& p : d.patches) {
        if (p.offset % 4 || p.offset + 8 > d.push.size()) bad.push_back(strf("stage '%s' dispatch %zu (%s): patch at byte %u does not fit the %zu-byte payload", st.name.c_str(), di, d.kernel.c_str(), p.offset, d.push.size()));
        check_decl(p.buffer, "addressed");
      }
      for (const auto& w : d.writes) {
        auto it = writer.find(w);
        if (it != writer.end() && it->second != di)
          bad.push_back(strf("stage '%s': buffer '%s' is written by dispatches %zu and %zu of the same stage", st.name.c_str(), w.c_str(), it->second, di));
        else
          writer[w] = di;
      }
    }
    for (size_t di = 0; di < st.dispatches.size(); ++di) {
      const PlanDispatch& d = st.dispatches[di];
      for (const auto& r : d.reads) {
        auto it = writer.find(r);
        if (it != writer.end() && it->second != di)
          bad.push_back(strf("stage '%s': dispatch %zu reads '%s' which dispatch %zu writes in the same stage (no barrier between them)", st.name.c_str(), di, r.c_str(), it->second));
        else if (!produced.count(r) && buffers_.count(r))
          bad.push_back(strf("stage '%s' dispatch %zu (%s): reads '%s' which no earlier stage produces", st.name.c_str(), di, d.kernel.c_str(), r.c_str()));
      }
    }
    for (auto& kv : writer) produced.insert(kv.first);
  }
  return bad;
}

std::map<std::string, StepPlan::Life> StepPlan::lifetimes() const {
  std::map<std::string, Life> out;
  for (size_t si = 0; si < stages_.size(); ++si)
    for (const PlanDispatch& d : stages_[si].dispatches) {
      auto touch = [&](const std::string& n) {
        auto b = buffers_.find(n);
        if (b == buffers_.end() || b->second.external) return;
        Life& l = out[n];
        l.first = std::min<uint32_t>(l.first, static_cast<uint32_t>(si));
        l.last = std::max<uint32_t>(l.last, static_cast<uint32_t>(si));
      };
      for (const auto& r : d.reads) touch(r);
      for (const auto& w : d.writes) touch(w);
      for (const PushPatch& p : d.patches) touch(p.buffer);
    }
  return out;
}

// ---- workspace ---------------------------------------------------------------------------------------------------------------

WorkspaceLayout layout_workspace(const StepPlan& plan, bool parity) {
  struct Item {
    std::string name;
    uint64_t bytes;
    StepPlan::Life life;
  };
  WorkspaceLayout out;
  std::vector<Item> items;
  auto lives = plan.lifetimes();
  for (auto& kv : plan.buffers()) {
    if (kv.second.external) continue;
    auto lf = lives.find(kv.first);
    if (lf == lives.end() && !parity) continue;   // never used: no memory in production
    items.push_back({kv.first, vk::align_up(static_cast<size_t>(kv.second.bytes), vk::kAllocAlign), lf == lives.end() ? StepPlan::Life{0, 0} : lf->second});
    out.sum += items.back().bytes;
  }
  uint64_t end = 0;
  if (parity) {
    for (Item& it : items) {
      out.where[it.name] = {end, it.bytes};
      end += it.bytes;
    }
  } else {
    // first fit of the buffers in an order; the order of v1.2.0 is by size, largest first. RUE_WS_PACK=1: the best of four orders (never larger than the first); the layout does not change a result
    struct Placed { uint64_t off, bytes; StepPlan::Life life; };
    auto place = [&](std::vector<Item> order, std::map<std::string, std::pair<uint64_t, uint64_t>>& where) {
      std::vector<Placed> placed;
      uint64_t top = 0;
      for (Item& it : order) {
        std::vector<std::pair<uint64_t, uint64_t>> busy;   // [begin, end) of buffers alive at the same time
        for (const Placed& p : placed)
          if (!(p.life.last < it.life.first || it.life.last < p.life.first)) busy.push_back({p.off, p.off + p.bytes});
        std::sort(busy.begin(), busy.end());
        uint64_t off = 0;
        for (auto& b : busy) {
          if (off + it.bytes <= b.first) break;
          off = std::max(off, b.second);
        }
        placed.push_back({off, it.bytes, it.life});
        where[it.name] = {off, it.bytes};
        top = std::max(top, off + it.bytes);
      }
      return top;
    };
    std::vector<Item> o0 = items;
    std::stable_sort(o0.begin(), o0.end(), [](const Item& a, const Item& b) { return a.bytes > b.bytes; });
    end = place(o0, out.where);
    if (env_str("RUE_WS_PACK") == "1") {
      auto len = [](const Item& a) { return uint64_t(a.life.last) - a.life.first + 1; };
      std::vector<std::vector<Item>> orders(3, items);
      std::stable_sort(orders[0].begin(), orders[0].end(), [](const Item& a, const Item& b) { return a.life.first != b.life.first ? a.life.first < b.life.first : a.bytes > b.bytes; });
      std::stable_sort(orders[1].begin(), orders[1].end(), [&](const Item& a, const Item& b) { return len(a) != len(b) ? len(a) > len(b) : a.bytes > b.bytes; });
      std::stable_sort(orders[2].begin(), orders[2].end(), [&](const Item& a, const Item& b) { return a.bytes * len(a) > b.bytes * len(b); });
      for (auto& o : orders) {
        std::map<std::string, std::pair<uint64_t, uint64_t>> w;
        const uint64_t t = place(o, w);
        if (t < end) { end = t; out.where = std::move(w); }
      }
    }
  }
  out.total = end;
  {   // the lower bound: the most bytes alive at one stage
    std::vector<std::pair<uint32_t, int64_t>> ev;
    for (const Item& it : items) { ev.push_back({it.life.first, int64_t(it.bytes)}); ev.push_back({it.life.last + 1, -int64_t(it.bytes)}); }
    std::sort(ev.begin(), ev.end());
    int64_t cur = 0, best = 0;
    for (const auto& e : ev) { cur += e.second; best = std::max(best, cur); }
    out.peak = static_cast<uint64_t>(best);
  }
  return out;
}

// RUE_WS_DUMP=1: the layout of every workspace that is built (name, bytes, offset), largest first, on stderr (measuring)
static void dump_workspace(const char* what, const WorkspaceLayout& l) {
  if (env_str("RUE_WS_DUMP").empty()) return;
  std::vector<std::pair<uint64_t, std::string>> v;
  for (const auto& kv : l.where) v.push_back({kv.second.second, kv.first});
  std::sort(v.rbegin(), v.rend());
  std::fprintf(stderr, "ws-dump %s: total %.1f MiB, sum of buffers %.1f MiB, peak live %.1f MiB, %zu buffers\n", what, l.total / 1048576.0, l.sum / 1048576.0, l.peak / 1048576.0, v.size());
  for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, "ws-dump   %8.2f MiB  off %10.2f MiB  %s\n", v[i].first / 1048576.0, l.where.at(v[i].second).first / 1048576.0, v[i].second.c_str());
}

Workspace::Workspace(vk::Context& ctx, const StepPlan& plan, bool parity) : parity_(parity) {
  WorkspaceLayout l = layout_workspace(plan, parity);
  dump_workspace(parity ? "parity" : "ws", l);
  where_ = l.where;
  sum_ = l.sum;
  vk::Arena::Options ao;
  ao.bytes = static_cast<size_t>(std::max<uint64_t>(l.total, 256));
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = true;
  ao.name = parity ? "workspace-parity" : "workspace";
  arena_ = std::make_shared<vk::Arena>(ctx, ao);
}

Workspace::Workspace(vk::Context&, const StepPlan& plan, bool parity, std::shared_ptr<vk::Arena> shared) : parity_(parity) {
  WorkspaceLayout l = layout_workspace(plan, parity);
  if (!shared || shared->capacity() < l.total)
    fail("workspace: the shared arena holds %llu bytes, the plan needs %llu", (unsigned long long)(shared ? shared->capacity() : 0), (unsigned long long)l.total);
  where_ = l.where;
  sum_ = l.sum;
  arena_ = std::move(shared);
}

uint64_t Workspace::offset(const std::string& name) const {
  auto it = where_.find(name);
  if (it == where_.end()) fail("workspace: no buffer '%s' (never used by a stage, or external)", name.c_str());
  return it->second.first;
}
uint64_t Workspace::reserved(const std::string& name) const {
  auto it = where_.find(name);
  if (it == where_.end()) fail("workspace: no buffer '%s' (never used by a stage, or external)", name.c_str());
  return it->second.second;
}
uint64_t Workspace::address(const std::string& name) const { return arena_->address(static_cast<size_t>(offset(name))); }

std::vector<uint8_t> Workspace::read(const std::string& name) const {
  auto it = where_.find(name);
  if (it == where_.end()) fail("workspace: no buffer '%s'", name.c_str());
  std::vector<uint8_t> v(static_cast<size_t>(it->second.second));
  arena_->download(static_cast<size_t>(it->second.first), v.data(), v.size());
  return v;
}

void Workspace::write(const std::string& name, const void* data, size_t bytes) const {
  auto it = where_.find(name);
  if (it == where_.end()) fail("workspace: no buffer '%s'", name.c_str());
  if (bytes > it->second.second) fail("workspace: writing %zu bytes into '%s' (%llu bytes)", bytes, name.c_str(), (unsigned long long)it->second.second);
  arena_->upload(static_cast<size_t>(it->second.first), data, bytes);
}

// ---- executor ----------------------------------------------------------------------------------------------------------------

PlanExecutor::PlanExecutor(vk::Context& ctx, vk::PipelineCache& pipes, const StepPlan& plan, Workspace& ws, const ExecOptions& opts,
                           const std::map<std::string, uint64_t>& externals)
    : plan_(plan), ws_(ws), opts_(opts) {
  auto bad = plan.validate();
  if (!bad.empty()) {
    std::string msg = strf("StepPlan is invalid (%zu problem(s)):", bad.size());
    for (size_t i = 0; i < bad.size() && i < 6; ++i) msg += "\n  " + bad[i];
    throw Error(msg);
  }
  auto resolve = [&](const std::string& n) -> uint64_t {
    auto b = plan.buffers().find(n);
    if (b == plan.buffers().end()) fail("plan: unknown buffer '%s'", n.c_str());
    if (b->second.external) {
      auto o = externals.find(n);
      return o != externals.end() ? o->second : b->second.address;
    }
    return ws.address(n);
  };
  const auto& stages = plan.stages();
  size_t max_unit_stages = 1;
  for (size_t i = 0, run = 0; i < stages.size(); ++i) {
    run = (i && (opts.single_cb || stages[i].unit == stages[i - 1].unit)) ? run + 1 : 1;
    max_unit_stages = std::max(max_unit_stages, run);
  }
  // resolve every dispatch once: pipeline, payload with the buffer addresses patched in, group counts
  disp_.resize(stages.size());
  for (size_t si = 0; si < stages.size(); ++si) {
    disp_[si].reserve(stages[si].dispatches.size());
    for (const PlanDispatch& d : stages[si].dispatches) {
      Disp x;
      x.push = d.push;
      for (const PushPatch& p : d.patches) {
        uint64_t a = resolve(p.buffer) + p.byte_offset;
        std::memcpy(x.push.data() + p.offset, &a, 8);
      }
      x.pipe = &pipes.get(d.pipe);
      x.gx = d.gx; x.gy = d.gy; x.gz = d.gz;
      x.label = d.kernel.c_str();
      disp_[si].push_back(std::move(x));
    }
  }
  // command buffers: one per unit (parity: one per stage)
  size_t rec_first = 0, in_rec = 0;
  std::string cur_unit;
  bool open = false;
  auto close = [&](size_t last) {
    if (open) rec_stages_.push_back({rec_first, last});
    open = false;
  };
  for (size_t si = 0; si < stages.size(); ++si) {
    const PlanStage& st = stages[si];
    const bool new_cb = !open || opts.parity || (!opts.single_cb && st.unit != cur_unit) || (opts.max_stages_per_cb && in_rec >= opts.max_stages_per_cb);
    if (new_cb) {
      if (open) close(si - 1);
      vk::Recorder::Options ro;
      ro.profile = opts.profile;
      ro.max_timestamps = 8 + 2 * static_cast<uint32_t>(opts.parity ? 1 : (opts.max_stages_per_cb ? opts.max_stages_per_cb : max_unit_stages));
      ro.name = opts.parity ? st.name : st.unit;
      recs_.push_back(std::make_unique<vk::Recorder>(ctx, ro));
      open = true;
      rec_first = si;
      in_rec = 0;
      cur_unit = st.unit;
    }
    ++in_rec;
  }
  close(stages.size() - 1);
  for (size_t c = 0; c < recs_.size(); ++c) record_one(c);
}

void PlanExecutor::record_one(size_t cb) {
  vk::Recorder& rec = *recs_[cb];
  const auto& stages = plan_.stages();
  rec.begin();
  // Poison test mode (set_plan_poison): the workspace holds the pattern when the plan starts. Executors that profile are left alone: the fill would sit inside their timed window
  // (the first command buffer would look longer than it is) and the chained-submit grouping they derive would differ from production; they time a pass whose results nobody uses.
  if (opts_.profile == vk::ProfileMode::Off && poison_state().on.load() && rec_stages_[cb].first == 0) {
    rec.barrier_transfer();
    rec.fill_u32(ws_.arena(), 0, ws_.arena().capacity() & ~size_t(3), poison_state().pattern.load());
    rec.barrier_transfer();
  }
  for (size_t si = rec_stages_[cb].first; si <= rec_stages_[cb].second; ++si) {
    if (opts_.profile == vk::ProfileMode::Stages) rec.stage(stages[si].name.c_str());
    for (const Disp& d : disp_[si]) rec.dispatch(*d.pipe, d.push.data(), static_cast<uint32_t>(d.push.size()), d.gx, d.gy, d.gz, d.label);
    if (si + 1 < stages.size()) rec.barrier();
  }
  rec.end();
}

void PlanExecutor::rerecord() { for (size_t c = 0; c < recs_.size(); ++c) record_one(c); }
void PlanExecutor::rerecord_range(size_t first_cb, size_t last_cb) { for (size_t c = first_cb; c < last_cb && c < recs_.size(); ++c) record_one(c); }

void PlanExecutor::set_u32(size_t stage, size_t dispatch, uint32_t off, uint32_t v) {
  Disp& d = disp_.at(stage).at(dispatch);
  if (off + 4 > d.push.size()) fail("PlanExecutor::set_u32: offset %u beyond the %zu-byte payload", off, d.push.size());
  std::memcpy(d.push.data() + off, &v, 4);
}
void PlanExecutor::set_u64(size_t stage, size_t dispatch, uint32_t off, uint64_t v) {
  Disp& d = disp_.at(stage).at(dispatch);
  if (off + 8 > d.push.size()) fail("PlanExecutor::set_u64: offset %u beyond the %zu-byte payload", off, d.push.size());
  std::memcpy(d.push.data() + off, &v, 8);
}
void PlanExecutor::set_grid(size_t stage, size_t dispatch, uint32_t gx, uint32_t gy, uint32_t gz) {
  Disp& d = disp_.at(stage).at(dispatch);
  d.gx = gx; d.gy = gy; d.gz = gz;
}

std::vector<const vk::Recorder*> PlanExecutor::recorders(size_t first, size_t last) const {
  std::vector<const vk::Recorder*> v;
  for (size_t i = 0; i < recs_.size(); ++i)
    if (rec_stages_[i].second >= first && rec_stages_[i].first <= last) v.push_back(recs_[i].get());
  return v;
}

uint32_t PlanExecutor::barrier_count() const {
  uint32_t n = 0;
  for (auto& r : recs_) n += r->stats().barriers;
  return n;
}

double PlanExecutor::gpu_us() const {
  double t = 0;
  for (auto& r : recs_) t += r->frame_us();
  return t;
}

std::vector<double> PlanExecutor::recorder_us() const {
  std::vector<double> v;
  for (auto& r : recs_) v.push_back(r->frame_us());
  return v;
}

std::vector<PlanExecutor::GroupRow> PlanExecutor::profile_groups(std::map<std::string, double>* per_stage) const {
  std::map<std::string, std::string> group_of;
  for (const PlanStage& s : plan_.stages()) group_of[s.name] = s.group;
  std::map<std::string, GroupRow> rows;
  for (auto& r : recs_) {
    for (const vk::ProfileEntry& e : r->profile()) {
      if (per_stage) (*per_stage)[e.name] += e.total_us;
      auto g = group_of.find(e.name);
      GroupRow& row = rows[g == group_of.end() ? e.name : g->second];
      row.group = g == group_of.end() ? e.name : g->second;
      row.count += e.calls;
      row.total_us += e.total_us;
    }
  }
  std::vector<GroupRow> v;
  for (auto& kv : rows) v.push_back(kv.second);
  std::sort(v.begin(), v.end(), [](const GroupRow& a, const GroupRow& b) { return a.total_us > b.total_us; });
  return v;
}

std::string PlanExecutor::profile_table() const {
  auto rows = profile_groups();
  double total = 0;
  for (auto& r : rows) total += r.total_us;
  std::string s = strf("%-28s %7s %12s %10s %7s\n", "stage group", "count", "total us", "mean us", "share");
  for (auto& r : rows) s += strf("%-28s %7u %12.1f %10.3f %6.1f%%\n", r.group.c_str(), r.count, r.total_us, r.count ? r.total_us / r.count : 0.0, total > 0 ? 100.0 * r.total_us / total : 0.0);
  s += strf("%-28s %7zu %12.1f   (stages incl. the barrier after each; timestamps drain the pipeline)\n", "TOTAL", plan_.stages().size(), total);
  return s;
}

// ---- submission --------------------------------------------------------------------------------------------------------------

StepSubmitter::StepSubmitter(vk::Context& ctx, unsigned ring) : ctx_(ctx) {
  for (unsigned i = 0; i < std::max(1u, ring); ++i) {
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f;
    RUE_VK(vkCreateFence(ctx.device(), &fi, nullptr, &f));
    fences_.push_back(f);
    pending_.push_back(false);
  }
}

void StepSubmitter::enable_marks(unsigned per_slot, bool full_barrier, MarkKind kind) {
  const unsigned n = per_slot * static_cast<unsigned>(fences_.size());   // a command buffer cannot be pending twice: every step slot has its own marks
  marks_per_slot_ = per_slot;
  mark_reset_ = kind == MarkKind::Timestamp;
  mark_kind_ = kind;
  if (kind != MarkKind::Event) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = n;
    RUE_VK(vkCreateQueryPool(ctx_.device(), &qi, nullptr, &mark_queries_));
  } else {
    mark_ev_.resize(n);
    for (unsigned i = 0; i < n; ++i) {
      VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
      RUE_VK(vkCreateEvent(ctx_.device(), &ei, nullptr, &mark_ev_[i]));
    }
  }
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.queueFamilyIndex = ctx_.queue_family();
  RUE_VK(vkCreateCommandPool(ctx_.device(), &pi, nullptr, &mark_pool_));
  mark_cbs_.resize(n);
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = mark_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = n;
  RUE_VK(vkAllocateCommandBuffers(ctx_.device(), &ai, mark_cbs_.data()));
  for (uint32_t i = 0; i < n; ++i) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    RUE_VK(vkBeginCommandBuffer(mark_cbs_[i], &bi));
    if (full_barrier) {   // every write of the part before is available and visible to every access after (what a submit boundary gives)
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(mark_cbs_[i], &di);
    }
    if (kind == MarkKind::Event) {   // an end-of-pipe event that nobody waits for: set after every earlier command of the submit has finished
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdSetEvent2(mark_cbs_[i], mark_ev_[i], &di);
    } else {
      if (mark_reset_) vkCmdResetQueryPool(mark_cbs_[i], mark_queries_, i, 1);   // the spec wants every query reset before every use
      vkCmdWriteTimestamp2(mark_cbs_[i], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, mark_queries_, i);
    }
    RUE_VK(vkEndCommandBuffer(mark_cbs_[i]));
  }
}

void StepSubmitter::enable_stamps(unsigned sets, unsigned max_groups) {
  if (stamp_pool_) fail("StepSubmitter::enable_stamps: already enabled");
  stamp_sets_ = sets;
  stamp_groups_ = max_groups;
  const uint32_t n = sets * max_groups * 2;
  VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qi.queryCount = n;
  RUE_VK(vkCreateQueryPool(ctx_.device(), &qi, nullptr, &stamp_pool_));
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.queueFamilyIndex = ctx_.queue_family();
  RUE_VK(vkCreateCommandPool(ctx_.device(), &pi, nullptr, &stamp_cmd_pool_));
  stamp_cbs_.resize(n);
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = stamp_cmd_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = n;
  RUE_VK(vkAllocateCommandBuffers(ctx_.device(), &ai, stamp_cbs_.data()));
  for (uint32_t i = 0; i < n; ++i) {
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    RUE_VK(vkBeginCommandBuffer(stamp_cbs_[i], &bi));
    vkCmdResetQueryPool(stamp_cbs_[i], stamp_pool_, i, 1);
    vkCmdWriteTimestamp2(stamp_cbs_[i], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, stamp_pool_, i);
    RUE_VK(vkEndCommandBuffer(stamp_cbs_[i]));
  }
}

std::vector<double> StepSubmitter::stamp_us(unsigned set, unsigned groups) const {
  std::vector<uint64_t> t(groups * 2);
  RUE_VK(vkGetQueryPoolResults(ctx_.device(), stamp_pool_, set * stamp_groups_ * 2, groups * 2, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  const uint32_t bits = ctx_.info().timestamp_valid_bits;
  std::vector<double> us(t.size());
  for (size_t i = 0; i < t.size(); ++i) {
    uint64_t x = bits < 64 ? (t[i] & ((1ull << bits) - 1)) : t[i];
    us[i] = static_cast<double>(x) * ctx_.info().timestamp_period_ns / 1000.0;
  }
  return us;
}

namespace {
std::mutex g_gate_mu;
std::vector<StepSubmitter*> g_gate_owners;   // submitters with gates, for the crash handler
bool g_handlers_installed = false;
void crash_open_gates(int sig) {
  // async-signal context: no locks, no allocation: open every gate of every submitter (a store each), then die the way we were going to
  for (StepSubmitter* s : g_gate_owners) s->open_all_gates();
  std::signal(sig, SIG_DFL);
  std::raise(sig);
}
}  // namespace

void StepSubmitter::enable_gates(unsigned n, GateKind kind) {
  if (gate_pool_) fail("StepSubmitter::enable_gates: already enabled");
  gate_kind_ = kind;
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.queueFamilyIndex = ctx_.queue_family();
  RUE_VK(vkCreateCommandPool(ctx_.device(), &pi, nullptr, &gate_pool_));
  gate_ev_.resize(n);
  gate_cb_.resize(n);
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = gate_pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = n;
  RUE_VK(vkAllocateCommandBuffers(ctx_.device(), &ai, gate_cb_.data()));
  for (unsigned i = 0; i < n; ++i) {
    if (kind == GateKind::Event) {
      VkEventCreateInfo ei{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
      RUE_VK(vkCreateEvent(ctx_.device(), &ei, nullptr, &gate_ev_[i]));
    } else {
      VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
      ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
      VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      sci.pNext = &ti;
      gate_sem_.resize(n);
      gate_next_.assign(n, 0);
      gate_signaled_.assign(n, 0);
      RUE_VK(vkCreateSemaphore(ctx_.device(), &sci, nullptr, &gate_sem_[i]));
    }
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    RUE_VK(vkBeginCommandBuffer(gate_cb_[i], &bi));
    {   // everything the previous step wrote is complete before the next one starts (the last command buffer of a step ends without a barrier)
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdPipelineBarrier2(gate_cb_[i], &di);
    }
    if (kind == GateKind::Event) {   // the host-set event: host writes (the step row in BAR memory) -> shader reads
      VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
      mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      vkCmdWaitEvents2(gate_cb_[i], 1, &gate_ev_[i], &di);
    }
    RUE_VK(vkEndCommandBuffer(gate_cb_[i]));
  }
  std::lock_guard<std::mutex> lock(g_gate_mu);
  g_gate_owners.push_back(this);
  if (!g_handlers_installed) {
    g_handlers_installed = true;
    // only where nobody else has a handler (rue generate and rue serve handle SIGINT themselves and leave through the destructors)
    for (int sig : {SIGSEGV, SIGABRT, SIGBUS, SIGFPE, SIGILL, SIGINT, SIGTERM, SIGHUP}) {
      struct sigaction old {};
      if (sigaction(sig, nullptr, &old) == 0 && old.sa_handler == SIG_DFL && !(old.sa_flags & SA_SIGINFO)) std::signal(sig, crash_open_gates);
    }
  }
}

void StepSubmitter::open_gate(unsigned gate) {
  if (gate >= gate_cb_.size()) fail("StepSubmitter: gate %u of %zu", gate, gate_cb_.size());
#if defined(__x86_64__)
  _mm_sfence();   // drain the write-combining buffers (the step row lives in BAR memory)
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
  if (flush_probe_) (void)*flush_probe_;   // a read from the device: the posted writes before it have arrived
  if (gate_kind_ == GateKind::Event) {
    RUE_VK(vkSetEvent(ctx_.device(), gate_ev_[gate]));
  } else {
    if (gate_next_[gate] <= gate_signaled_[gate]) fail("StepSubmitter::open_gate: gate %u has no queued step", gate);
    VkSemaphoreSignalInfo sg{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    sg.semaphore = gate_sem_[gate];
    sg.value = gate_next_[gate];
    RUE_VK(vkSignalSemaphore(ctx_.device(), &sg));
    gate_signaled_[gate] = sg.value;
  }
}

void StepSubmitter::reset_gate(unsigned gate) {
  if (gate >= gate_cb_.size()) fail("StepSubmitter: gate %u of %zu", gate, gate_cb_.size());
  if (gate_kind_ == GateKind::Event) RUE_VK(vkResetEvent(ctx_.device(), gate_ev_[gate]));
}

void StepSubmitter::open_all_gates() {
  if (gate_kind_ == GateKind::Event) {
    for (VkEvent e : gate_ev_) vkSetEvent(ctx_.device(), e);
    return;
  }
  for (size_t g = 0; g < gate_sem_.size(); ++g)
    if (gate_next_[g] > gate_signaled_[g]) {
      VkSemaphoreSignalInfo sg{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
      sg.semaphore = gate_sem_[g];
      sg.value = gate_next_[g];
      if (vkSignalSemaphore(ctx_.device(), &sg) == VK_SUCCESS) gate_signaled_[g] = sg.value;
    }
}

StepSubmitter::~StepSubmitter() {
  if (gate_pool_) {
    open_all_gates();
    std::lock_guard<std::mutex> lock(g_gate_mu);
    g_gate_owners.erase(std::remove(g_gate_owners.begin(), g_gate_owners.end(), this), g_gate_owners.end());
  }
  if (gate_pool_) {
    vkDeviceWaitIdle(ctx_.device());
    for (VkEvent e : gate_ev_) if (e) vkDestroyEvent(ctx_.device(), e, nullptr);
    for (VkSemaphore m : gate_sem_) vkDestroySemaphore(ctx_.device(), m, nullptr);
    vkDestroyCommandPool(ctx_.device(), gate_pool_, nullptr);
  }
  if (mark_pool_) {
    vkDeviceWaitIdle(ctx_.device());
    vkDestroyCommandPool(ctx_.device(), mark_pool_, nullptr);
    if (mark_queries_) vkDestroyQueryPool(ctx_.device(), mark_queries_, nullptr);
    for (VkEvent e : mark_ev_) vkDestroyEvent(ctx_.device(), e, nullptr);
  }
  if (stamp_pool_) {
    vkDeviceWaitIdle(ctx_.device());
    vkDestroyCommandPool(ctx_.device(), stamp_cmd_pool_, nullptr);
    vkDestroyQueryPool(ctx_.device(), stamp_pool_, nullptr);
  }
  for (size_t i = 0; i < fences_.size(); ++i) {
    if (pending_[i]) vkWaitForFences(ctx_.device(), 1, &fences_[i], VK_TRUE, 10ull * 1000000000ull);
    vkDestroyFence(ctx_.device(), fences_[i], nullptr);
  }
}

void StepSubmitter::submit(const std::vector<const vk::Recorder*>& recs, unsigned slot) {
  if (slot >= fences_.size()) fail("StepSubmitter: ring slot %u of %zu", slot, fences_.size());
  if (pending_[slot]) fail("StepSubmitter: slot %u is still pending (wait for it before reusing it)", slot);
  infos_.resize(recs.size());
  for (size_t i = 0; i < recs.size(); ++i) {
    infos_[i] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    infos_[i].commandBuffer = recs[i]->handle();
  }
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = static_cast<uint32_t>(infos_.size());
  si.pCommandBufferInfos = infos_.data();
  RUE_VK(vkResetFences(ctx_.device(), 1, &fences_[slot]));
  RUE_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, fences_[slot]));
  pending_[slot] = true;
}

std::vector<uint32_t> StepSubmitter::split_groups(const std::vector<double>& cb_us, double target_us) {
  // greedy partition into consecutive groups of at most `limit` microseconds (the greedy count is the minimum possible for that limit)
  auto greedy = [&](double limit) {
    std::vector<uint32_t> g;
    double acc = 0;
    uint32_t n = 0;
    for (double t : cb_us) {
      if (n && acc + t > limit) {
        g.push_back(n);
        n = 0;
        acc = 0;
      }
      acc += t;
      ++n;
    }
    if (n) g.push_back(n);
    return g;
  };
  std::vector<uint32_t> g = greedy(target_us);
  // the same number of submits, as even as possible (a smaller largest group keeps every submit further from the long-submit step, and the count
  // does not flip between 5 and 6 with the noise of the calibration run: the limit only decides the count)
  double lo = 0, hi = target_us;
  for (double t : cb_us) lo = std::max(lo, t);
  if (lo < hi)
    for (int it = 0; it < 30; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (greedy(mid).size() <= g.size()) hi = mid;
      else lo = mid;
    }
  return greedy(hi);
}

void StepSubmitter::submit_chained(const std::vector<const vk::Recorder*>& recs, const std::vector<uint32_t>& groups, unsigned slot, int gate) {
  if (slot >= fences_.size()) fail("StepSubmitter: ring slot %u of %zu", slot, fences_.size());
  if (pending_[slot]) fail("StepSubmitter: slot %u is still pending (wait for it before reusing it)", slot);
  size_t total = 0;
  for (uint32_t n : groups) total += n;
  if (total != recs.size()) fail("StepSubmitter::submit_chained: groups cover %zu command buffers, there are %zu", total, recs.size());
  if (marks_on_ && groups.size() > 1) {   // ONE submit, a timestamp command buffer between the groups (see enable_marks)
    if (groups.size() - 1 > marks_per_slot_) fail("StepSubmitter: %zu groups, %u marks per slot", groups.size(), marks_per_slot_);
    const bool stamped = stamp_pool_ != VK_NULL_HANDLE;
    infos_.resize(recs.size() + groups.size() + 4);
    size_t k = 0, r = 0;
    auto add = [&](VkCommandBuffer cb) {
      infos_[k] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      infos_[k++].commandBuffer = cb;
    };
    if (gate >= 0) add(gate_cb_[static_cast<size_t>(gate)]);
    if (stamped) {   // anatomy: one stamp pair around the whole token (group 0's pair of the set)
      stamp_last_ = stamp_next_;
      stamp_next_ = (stamp_next_ + 1) % stamp_sets_;
      add(stamp_cbs_[stamp_last_ * stamp_groups_ * 2]);
    }
    for (size_t g = 0; g < groups.size(); ++g) {
      for (uint32_t i = 0; i < groups[g]; ++i, ++r) add(recs[r]->handle());
      if (g + 1 < groups.size()) add(mark_cbs_[slot * marks_per_slot_ + g]);
    }
    if (stamped) add(stamp_cbs_[stamp_last_ * stamp_groups_ * 2 + 1]);
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = static_cast<uint32_t>(k);
    si.pCommandBufferInfos = infos_.data();
    VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (gate >= 0 && gate_kind_ == GateKind::Semaphore) {   // the submit waits for the host's signal
      wi.semaphore = gate_sem_[static_cast<size_t>(gate)];
      wi.value = ++gate_next_[static_cast<size_t>(gate)];
      wi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      si.waitSemaphoreInfoCount = 1;
      si.pWaitSemaphoreInfos = &wi;
    }
    RUE_VK(vkResetFences(ctx_.device(), 1, &fences_[slot]));
    call_us_.clear();
    const double t0 = now_s();
    RUE_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, fences_[slot]));
    call_us_.push_back((now_s() - t0) * 1e6);
    pending_[slot] = true;
    return;
  }
  const bool stamped = stamp_pool_ != VK_NULL_HANDLE;
  if (stamped && groups.size() > stamp_groups_) fail("StepSubmitter: %zu submits, stamps were enabled for %u", groups.size(), stamp_groups_);
  if (gate >= 0 && static_cast<size_t>(gate) >= gate_cb_.size()) fail("StepSubmitter: gate %d of %zu", gate, gate_cb_.size());
  infos_.resize(recs.size() + (stamped ? 2 * groups.size() : 0) + (gate >= 0 ? 1 : 0));
  size_t k = 0, r = 0;
  if (stamped) {
    stamp_last_ = stamp_next_;
    stamp_next_ = (stamp_next_ + 1) % stamp_sets_;
  }
  if (groups.size() > 32) fail("StepSubmitter: %zu submits in one step (at most 32)", groups.size());
  std::pair<size_t, size_t> span[32];   // [first, count) in infos_ per submit
  for (size_t g = 0; g < groups.size(); ++g) {
    span[g].first = k;
    if (g == 0 && gate >= 0) {
      infos_[k] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      infos_[k++].commandBuffer = gate_cb_[static_cast<size_t>(gate)];
    }
    if (stamped) {
      infos_[k] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      infos_[k++].commandBuffer = stamp_cbs_[(stamp_last_ * stamp_groups_ + g) * 2];
    }
    for (uint32_t i = 0; i < groups[g]; ++i, ++r, ++k) {
      infos_[k] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      infos_[k].commandBuffer = recs[r]->handle();
    }
    if (stamped) {
      infos_[k] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
      infos_[k++].commandBuffer = stamp_cbs_[(stamp_last_ * stamp_groups_ + g) * 2 + 1];
    }
    span[g].second = k - span[g].first;
  }
  RUE_VK(vkResetFences(ctx_.device(), 1, &fences_[slot]));
  call_us_.clear();
  for (size_t g = 0; g < groups.size(); ++g) {
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = static_cast<uint32_t>(span[g].second);
    si.pCommandBufferInfos = infos_.data() + span[g].first;
    VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    if (g == 0 && gate >= 0 && gate_kind_ == GateKind::Semaphore) {
      wi.semaphore = gate_sem_[static_cast<size_t>(gate)];
      wi.value = ++gate_next_[static_cast<size_t>(gate)];
      wi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      si.waitSemaphoreInfoCount = 1;
      si.pWaitSemaphoreInfos = &wi;
    }
    const double t0 = now_s();
    RUE_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, g + 1 == groups.size() ? fences_[slot] : VK_NULL_HANDLE));
    call_us_.push_back((now_s() - t0) * 1e6);
  }
  pending_[slot] = true;
}

bool StepSubmitter::done(unsigned slot) const {
  if (!pending_[slot]) return true;
  VkResult r = vkGetFenceStatus(ctx_.device(), fences_[slot]);
  if (r == VK_SUCCESS) return true;
  if (r == VK_NOT_READY) return false;
  vk::vk_fail(r, "vkGetFenceStatus", __FILE__, __LINE__);
}

void StepSubmitter::wait_poll(unsigned slot, double timeout_s) {
  if (!pending_[slot]) return;
  const double t0 = now_s();
  unsigned spins = 0;
  for (;;) {
    VkResult r = vkGetFenceStatus(ctx_.device(), fences_[slot]);
    if (r == VK_SUCCESS) break;
    if (r != VK_NOT_READY) vk::vk_fail(r, "vkGetFenceStatus", __FILE__, __LINE__);
    if ((++spins & 1023u) == 0 && now_s() - t0 > timeout_s) fail("GPU did not finish the step within %.1f s", timeout_s);
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  }
  pending_[slot] = false;
}

void StepSubmitter::wait_block(unsigned slot, double timeout_s) {
  if (!pending_[slot]) return;
  VkResult r = vkWaitForFences(ctx_.device(), 1, &fences_[slot], VK_TRUE, static_cast<uint64_t>(timeout_s * 1e9));
  if (r == VK_TIMEOUT) fail("GPU did not finish the step within %.1f s", timeout_s);
  if (r != VK_SUCCESS) vk::vk_fail(r, "vkWaitForFences", __FILE__, __LINE__);
  pending_[slot] = false;
}

}  // namespace rue::engine
