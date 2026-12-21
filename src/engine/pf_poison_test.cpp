// rue-pfpoison: the poison test of the batched prompt read (label gpu + model).
//
// A read of a prompt chunk must leave the same sequence state whatever the chunk workspace, the staging rows behind the chunk, and the sequence's own not-yet-written cells held
// before. GpuPrefill::set_poison fills the whole workspace and the staging rows behind the chunk's T rows with a pattern before EVERY chunk; this tool also fills the K / V
// cells, the pooled keys and the raw index-key ring of the sequence with the pattern after the reset (cells the read has not written must never be read). Every case (a list of
// feeds of one text) is read once per pattern and the states compared bit for bit: recurrent states, conv ring (last 3 rows), n-gram conv ring (last 9), raw index-key ring (last 37),
// K and V cells and pooled keys of every attention layer; with --resid also the residual streams after every block of every chunk (per row). Default patterns: zero (what a
// freshly loaded engine holds), f32 1.0 and -5.0 (finite as f32, f16 and bf16 pairs; far out of range as indices), a quiet NaN (also an f16 / bf16 NaN), random finite f16 in the
// unwritten K / V cells and pooled keys (what real stale data looks like), and "stale" (no poison: whatever the previous read left behind, as a later request sees it).
//
//   rue-pfpoison --text FILE[,FILE...] [--suite tails|mod16|mod16lo|mod16hi|cross|repro|big|multi|ngram|grid|decode|all] [--n N] [--kv CELLS] [--chunk C] [--resid] [--only SUBSTR]
//                [--pats 0xP1,0xP2,...] [--cases a,b;c,d,e | --cut a,b,...] [--starts a,b --lens x,y] [--parity] [--lifetime] [--digest]
//       poison mode (the default): every case is read once per pattern and the captures compared. Exit 1 when any case gives different states for different patterns; the classes of
//       equal states are printed. A run that compares nothing is an error (an unknown suite, a case longer than --n, an --only without a match, fewer than two different patterns).
//       --suite grid builds the cases "two feeds [0, S) and [S, S + L)" for every --starts S and --lens L; --cases / --cut give the feed lists directly (";" separates several).
//       --lifetime reads on the production (aliased) workspace, one command buffer per stage, and after every stage overwrites the workspace bytes that no buffer of the running chunk plan
//       still needs (see lifetime_poison); --lifetime-hit BUFFER@STAGE overwrites one buffer right after one stage (a control: a later stage reads it, the test must report a difference),
//       --lifetime-shrink K / --lifetime-only A,B shorten the lifetimes (controls too). --parity uses the layout without aliasing. --digest prints a digest of every capture.
//       --cap-from POS captures the K / V cells and pooled keys from that position on; --rand-scale / --rand-const / --rand-range shape the random cells.
//   rue-pfpoison --mode right --cut a,b,... --n N         what a wrong read costs: the state and the first-token logits of a feed list, fresh and on leftovers, against ONE feed and
//                                                         against decode steps (RUE_PREFILL=off path)
//   rue-pfpoison --mode snap --cases q,m[,nA][;...] --n N --pats ...
//                                                         prefix reuse through the device snapshot, on top of another request's cells (see the mode)
//   rue-pfpoison --mode draft --cases ... --pats ...      the layout of `--draft auto`: the draft block's stages in the chunk plan and the DFlash2 batched inject (see the mode)
//   rue-pfpoison --mode stage --parity --chunk 256 --cut a,b,... --n N --from POS --pats A,B
//                                                         bisect: after every stage of the chunks from POS on, the rows [0, T) of every buffer the stage writes (the indexer and expert
//                                                         bookkeeping buffers: their valid parts), pattern A against pattern B; prints the first word that differs
//   --alt NAME=VALUE[,NAME=VALUE...]   poison mode: the run of the LAST pattern has these environment switches set (the plan builder reads its RUE_PF_* knobs per chunk). With --resid this
//                                                         compares two sets of kernels bit for bit: every residual of every block and the sequence state must be equal
//   special pattern values: 0x57a1e000 stale, 0x57a1e001 stale workspace + zero cells, 0x57a1e002 zero workspace + stale cells, 0x57a1e0f1 random words in the workspace and the cells,
//   0x57a1e0f2 random words in the workspace, random finite cells, 0x52414e0M random finite cells (M: 1 K, 2 V, 4 pooled);
//   --rand-range LO,HI / --rand-scale X restrict / scale the random cells
//   The text files are test input (any natural text does; the registered tests read three documents of this tree, which must ship with it).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/api.hpp"
#include "engine/dflash2_drafter.hpp"
#include "engine/gpu_prefill.hpp"
#include "engine/mtp_drafter.hpp"
#include "engine/prefill_taps.hpp"
#include "kernels/kernel.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

// The default patterns (main): zero (what a freshly loaded engine holds), f32 1.0 and -5.0 (finite as f32, f16 and bf16 pairs; far out of range as indices), a quiet NaN (as f32, f16 and
// bf16: it also shows reads of unwritten cells that are harmless for finite stale data, since 0 x finite = 0 in the P V product of the attention), random finite cells, and kStale = no poison
// at all: the state the previous run left behind (what a later request sees). Further patterns (negative zero, infinities, denormals, random words) are chosen with --pats.
constexpr uint32_t kPatA = 0x3f803f80u, kPatB = 0xc0a0c0a0u, kPatZ = 0u, kPatNan = 0x7fc07fc0u, kStale = 0x57a1e000u, kStaleWs = 0x57a1e001u /* stale workspace, zeroed cells */, kStaleCells = 0x57a1e002u /* stale cells, zeroed workspace */,
                     kRandWs = 0x57a1e0f1u /* workspace and cells: every 16 KiB / 1 KiB slice another random 32-bit word (all bit patterns) */, kRandWs2 = 0x57a1e0f2u /* random-word workspace, random finite f16 cells */;
uint32_t g_cur_pat = 0;   // the pattern of the run in progress (--lifetime hook)
uint32_t g_life_shrink = 0;   // --lifetime-shrink K: positive control, every buffer's memory is poisoned K stages BEFORE its last stage (a kernel reads it: the test must see a difference)
std::string g_hit_buf, g_hit_stage;   // --lifetime-hit BUFFER@STAGE: positive control, the memory of one buffer is overwritten right after one stage (a later stage reads it: the test must see a difference)
std::set<std::string> g_life_only;   // --lifetime-only A,B: the shrink applies to these buffers only (without it: every buffer; index buffers then crash the card: a device loss, not a difference)
uint64_t g_life_bytes = 0, g_life_stages = 0;   // what the lifetime hook overwrote
std::vector<uint32_t> g_starts, g_lens;   // suite grid
uint32_t g_cap_from = 0;   // --cap-from: K / V cells and pooled keys are captured from this position on (the recurrent state of the first rows carries any earlier difference)

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("cannot read %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<uint32_t> parse_list(const std::string& s) {
  std::vector<uint32_t> v;
  size_t a = 0;
  while (a < s.size()) {
    size_t b = s.find(',', a);
    if (b == std::string::npos) b = s.size();
    if (b > a) v.push_back(static_cast<uint32_t>(std::stoul(s.substr(a, b - a))));
    a = b + 1;
  }
  return v;
}

std::vector<uint32_t> parse_hex_list(const std::string& s) {
  std::vector<uint32_t> v;
  size_t a = 0;
  while (a < s.size()) {
    size_t b = s.find(',', a);
    if (b == std::string::npos) b = s.size();
    if (b > a) v.push_back(static_cast<uint32_t>(std::stoul(s.substr(a, b - a), nullptr, 0)));
    a = b + 1;
  }
  return v;
}

struct Case {
  std::string name;
  std::vector<uint32_t> cuts;   // feed boundaries: [0, c0), [c0, c1), ... (the last one is n)
  bool decode = false;          // read the tokens with plain decode steps instead (the unwritten cells must not matter there either)
  uint32_t gen = 0;             // decode only: after the read, `gen` greedy steps with the head (token ids and logit bits join the compared state)
};

// ---- capture ------------------------------------------------------------------------------------------------------------------------
enum class Ty { F32, F16, Raw };
struct Buf {
  std::string name;
  Ty ty = Ty::Raw;
  size_t row_bytes = 0;
  std::vector<uint8_t> data;
  std::vector<uint32_t> row_pos;   // the sequence position of each row (for messages)
};
struct Resid {
  uint32_t pos0 = 0;
  int block = 0;
  std::vector<uint64_t> row_hash;
};
struct Capture {
  std::vector<Buf> bufs;
  std::vector<Resid> resid;
  uint32_t n = 0;
};

float h2f(uint16_t h) { return kernels::f16_to_f32(h); }

void download(const vk::Allocation& a, void* dst, size_t bytes, size_t at = 0) { a.download(dst, bytes, at); }

// fill the sequence cells the read has not written yet with the pattern (K / V cells, pooled keys, raw index-key ring)
void poison_state(GpuCore& core, uint32_t pat) {
  SeqState& s = core.seq();
  auto fill = [&](const vk::Allocation& a) { a.arena->fill_u32(a.offset, a.size & ~size_t(3), pat); };
  for (auto& a : s.kv_k) fill(a);
  for (auto& a : s.kv_v) fill(a);
  fill(s.pooled_keys);
  fill(s.idx_raw);
}

// every cell / block / ring entry of the sequence's K / V cells, pooled keys and raw index-key ring gets another pseudo-random 32-bit word
void poison_state_hash(GpuCore& core, uint32_t seed) {
  SeqState& s = core.seq();
  auto fill = [&](const vk::Allocation& a, size_t slice) { a.arena->fill_hash(a.offset, a.size & ~size_t(3), seed++, slice); };
  for (auto& a : s.kv_k) fill(a, 1024);
  for (auto& a : s.kv_v) fill(a, 1024);
  fill(s.pooled_keys, 256);
  fill(s.idx_raw, 256);
}

// random finite f16 (what real cache data looks like: not a constant) into the K cells (mask 1), V cells (2) and pooled keys (4) of the sequence; pattern 0x52414e00 | mask
constexpr uint32_t kRandBase = 0x52414e00u;
float g_rand_scale = 1.0f;
bool g_rand_const = false;   // --rand-const X: the cells get the constant X instead of random values
uint32_t g_rand_lo = 0, g_rand_hi = UINT32_MAX;   // --rand-range: only the cells [lo, hi) get random data (pooled keys: the blocks [lo / 4, hi / 4))
void random_cells(GpuCore& core, uint32_t mask) {
  SeqState& s = core.seq();
  uint64_t x = 0x9e3779b97f4a7c15ull;
  // `unit` = bytes per cell (K, V: 1,024) or per block (pooled: 256 per layer, laid out [layer][block])
  auto fill = [&](const vk::Allocation& a, size_t unit, size_t div, size_t layer_units) {
    std::vector<uint16_t> v(a.size / 2, 0);
    for (size_t i = 0; i < v.size(); ++i) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      const float f = (float((x >> 40) & 0xffff) / 65536.0f - 0.5f) * 8.0f * g_rand_scale;
      (void)0;
      const size_t u = (i * 2 / unit) % layer_units;   // cell (or block) index inside its array
      if (u * div >= g_rand_lo && u * div < g_rand_hi) v[i] = kernels::f32_to_f16(g_rand_const ? g_rand_scale : f);
    }
    a.upload(v.data(), a.size);
  };
  // the 8-bit cache: random words are random int8 values and random finite f16 scales (a block of 4 cells = 2,176 bytes)
  auto kv_unit = [](Fmt f) -> size_t { return f == kernels::kvf::F16 ? 1024 : kernels::kvf::block_bytes(f); };
  auto kv_div = [](Fmt f) -> size_t { return f == kernels::kvf::F16 ? 1 : 4; };
  for (size_t l = 0; l < s.kv_k.size(); ++l) {
    if (mask & 1u) fill(s.kv_k[l], kv_unit(s.config().kv.k), kv_div(s.config().kv.k), SIZE_MAX);
    if (mask & 2u) fill(s.kv_v[l], kv_unit(s.config().kv.v), kv_div(s.config().kv.v), SIZE_MAX);
  }
  if (mask & 4u) fill(s.pooled_keys, 256, 4, core.capacity() / 4);
}

// prepare one run: state cells and workspace poisoning by pattern (kStale* = leave what the previous run left)
void prepare_run(GpuCore& core, GpuPrefill& pf, uint32_t pat, bool poison_cells) {
  core.reset_state();
  if ((pat & 0xffffff00u) == kRandBase) { poison_state(core, 0u); random_cells(core, pat & 0xffu); pf.set_poison(true, 0u); return; }
  if (pat == kRandWs) { poison_state_hash(core, 77u); pf.set_poison(true, kPoisonRandom); return; }
  if (pat == kRandWs2) { poison_state(core, 0u); random_cells(core, 7u); pf.set_poison(true, kPoisonRandom); return; }
  if (pat == kStale) { pf.set_poison(false); return; }
  if (pat == kStaleWs) { poison_state(core, 0u); pf.set_poison(false); return; }
  if (pat == kStaleCells) { pf.set_poison(true, 0u); return; }
  if (poison_cells) poison_state(core, pat);
  pf.set_poison(true, pat);
}

Capture capture(GpuCore& core, uint32_t n) {
  SeqState& s = core.seq();
  Capture c;
  c.n = n;
  auto add = [&](const std::string& name, Ty ty, size_t row_bytes, size_t rows, const vk::Allocation& a, size_t at) {
    Buf b;
    b.name = name;
    b.ty = ty;
    b.row_bytes = row_bytes;
    b.data.resize(rows * row_bytes);
    if (rows) download(a, b.data.data(), b.data.size(), at);
    for (size_t r = 0; r < rows; ++r) b.row_pos.push_back(static_cast<uint32_t>(r));
    c.bufs.push_back(std::move(b));
  };
  add("gdn_state", Ty::F32, 32 * 128 * 128 * 4, 30, s.gdn_state, 0);
  // rings: rows of the live positions only (slot = pos mod len)
  auto ring = [&](const std::string& name, Ty ty, const vk::Allocation& a, size_t layers, size_t len, size_t row_bytes, uint32_t keep) {
    Buf b;
    b.name = name;
    b.ty = ty;
    b.row_bytes = row_bytes;
    for (size_t l = 0; l < layers; ++l)
      for (uint32_t p = n > keep ? n - keep : 0; p < n; ++p) {
        std::vector<uint8_t> row(row_bytes);
        download(a, row.data(), row_bytes, (l * len + p % len) * row_bytes);
        b.data.insert(b.data.end(), row.begin(), row.end());
        b.row_pos.push_back(p);
      }
    c.bufs.push_back(std::move(b));
  };
  ring("gdn_conv", Ty::F32, s.gdn_conv, 30, dims::gdn_conv_ring, 8192 * 4, 3);
  ring("ple_conv", Ty::F32, s.ple_conv, 1, dims::ple_conv_ring, 8192 * 4, 9);
  ring("idx_ring", Ty::F16, s.idx_raw, 10, dims::idx_ring, 128 * 2, 37);
  const size_t nblocks = core.capacity() / 4;
  const uint32_t f0 = std::min(g_cap_from, n), f4 = f0 / 4;
  for (size_t l = 0; l < s.kv_k.size(); ++l) {
    if (s.config().kv.compressed()) {   // the stored words of the cells (values and scales), see kv_read_raw
      for (int kv = 0; kv < 2; ++kv) {
        const Fmt f = kv ? s.config().kv.v : s.config().kv.k;
        Buf b;
        b.name = strf("%c.%zu", kv ? 'V' : 'K', l);
        b.ty = Ty::Raw;
        b.row_bytes = kv_record_bytes(f);
        b.data = kv_read_raw(kv ? s.kv_v[l] : s.kv_k[l], f, f0, n - f0);
        c.bufs.push_back(std::move(b));
      }
    } else {
      add(strf("K.%zu", l), Ty::F16, 1024, n - f0, s.kv_k[l], size_t(f0) * 1024);
      add(strf("V.%zu", l), Ty::F16, 1024, n - f0, s.kv_v[l], size_t(f0) * 1024);
    }
    c.bufs[c.bufs.size() - 2].row_pos.clear();
    c.bufs.back().row_pos.clear();
    for (uint32_t r = f0; r < n; ++r) { c.bufs[c.bufs.size() - 2].row_pos.push_back(r); c.bufs.back().row_pos.push_back(r); }
    add(strf("pooled.%zu", l), Ty::F16, 256, n / 4 - f4, s.pooled_keys, (l * nblocks + f4) * 256);
    c.bufs.back().row_pos.clear();
    for (uint32_t b = f4; b < n / 4; ++b) c.bufs.back().row_pos.push_back(b);   // block index
  }
  return c;
}

uint64_t fnv(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  const uint64_t* w = reinterpret_cast<const uint64_t*>(p);
  for (size_t i = 0; i < n / 8; ++i) { h ^= w[i]; h *= 1099511628211ull; }
  return h;
}

uint64_t digest_of(const Capture& c) {
  uint64_t h = 1469598103934665603ull;
  for (const Buf& b : c.bufs) {
    h ^= fnv(b.data.data(), b.data.size() / 8 * 8);
    h *= 1099511628211ull;
  }
  for (const Resid& r : c.resid)
    for (uint64_t x : r.row_hash) { h ^= x; h *= 1099511628211ull; }
  return h;
}

struct CaseRun {
  Capture cap;
  double read_s = 0;
};

// --lifetime: after every stage of a chunk, every byte of the workspace arena that no buffer still needs is overwritten with the pattern. A buffer is "needed" from its first to its last stage
// as declared in the RUNNING chunk plan (pf.running_plan(): StepPlan::lifetimes() of the plan built for this chunk's length and position), laid over the offsets of the workspace, which the
// allocator laid out from the SUPERSET plan that the GpuPrefill constructor builds (every stage kind, a full chunk; it is not kept). Both tables come from StepPlan::lifetimes(), but of two plan
// instances: this is the lifetime table of the chunk that is running, not the allocator's. The check below only makes sure that every buffer of the running plan fits the range the layout
// reserved for it, inside the arena. A kernel that reads a buffer it did not declare (whose aliased memory another stage has taken over), or reads past a
// buffer's end, then shows up as a difference.
void lifetime_poison(GpuPrefill& pf, uint32_t pat, const std::string& stage, Workspace& ws) {
  if (pat == kStale || pat == kStaleWs) return;
  const PrefillPlan* pl = pf.running_plan();
  static const PrefillPlan* cached = nullptr;
  static std::map<std::string, size_t> idx;
  static std::map<std::string, StepPlan::Life> life;
  if (cached != pl || stage == pl->plan.stages().front().name) {   // a new chunk may get a plan at the address of the freed one: refresh at its first stage
    cached = pl;
    idx.clear();
    for (size_t i = 0; i < pl->plan.stages().size(); ++i) idx[pl->plan.stages()[i].name] = i;
    life = pl->plan.lifetimes();
    for (const auto& kv : life) {   // consistency with the allocator's layout: the buffer exists there, fits its reserved range, and the range lies inside the arena
      const auto b = pl->plan.buffers().find(kv.first);
      if (b == pl->plan.buffers().end() || b->second.external) continue;
      const uint64_t off = ws.offset(kv.first), res = ws.reserved(kv.first);
      if (b->second.bytes > res || off + res > ws.arena().capacity())
        fail("lifetime: buffer '%s' of the running plan (%llu bytes) does not fit the layout (offset %llu, reserved %llu, arena %llu)", kv.first.c_str(), (unsigned long long)b->second.bytes,
             (unsigned long long)off, (unsigned long long)res, (unsigned long long)ws.arena().capacity());
    }
    static bool shown = false;
    if (!g_life_only.empty() && !shown) {
      shown = true;
      std::string m;
      for (const auto& kv : life) if (g_life_only.count(kv.first)) m += strf(" %s[%u..%u: '%s' .. '%s']", kv.first.c_str(), kv.second.first, kv.second.last, pl->plan.stages()[kv.second.first].name.c_str(), pl->plan.stages()[kv.second.last].name.c_str());
      std::printf("    lifetime-only matches:%s\n", m.empty() ? " NONE" : m.c_str());
    }
  }
  const size_t s = idx.at(stage);
  if (!g_hit_buf.empty() && stage == g_hit_stage) {
    const auto it = pl->plan.buffers().find(g_hit_buf);
    if (it != pl->plan.buffers().end()) {
      ws.arena().fill_u32(ws.offset(g_hit_buf) & ~uint64_t(3), it->second.bytes & ~uint64_t(3), pat == kStaleCells ? 0u : pat);
      g_life_bytes += it->second.bytes;
    }
  }
  std::vector<std::pair<uint64_t, uint64_t>> need;
  for (const auto& kv : life) {
    const auto it = pl->plan.buffers().find(kv.first);
    if (it == pl->plan.buffers().end() || it->second.external) continue;
    if (kv.second.first <= s && kv.second.last > s + ((g_life_only.empty() || g_life_only.count(kv.first)) ? g_life_shrink : 0u)) need.push_back({ws.offset(kv.first), ws.offset(kv.first) + it->second.bytes});
  }
  std::sort(need.begin(), need.end());
  const bool rnd = pat == kRandWs || pat == kRandWs2;
  uint32_t w = pat;
  if ((pat & 0xffffff00u) == kRandBase) w = 0xc0a0c0a0u;
  else if (pat == kStaleCells) w = 0;
  static uint32_t seq = 0;
  ++g_life_stages;
  uint64_t at = 0;
  const uint64_t cap = ws.arena().capacity() & ~uint64_t(3);
  auto gap = [&](uint64_t a, uint64_t b) {
    a = (a + 3) & ~uint64_t(3);
    b &= ~uint64_t(3);
    if (b <= a) return;
    g_life_bytes += b - a;
    if (rnd) ws.arena().fill_hash(a, b - a, ++seq, 4096);
    else ws.arena().fill_u32(a, b - a, w);
  };
  for (const auto& r : need) {
    if (r.first > at) gap(at, r.first);
    at = std::max(at, r.second);
  }
  if (cap > at) gap(at, cap);
}

// decode cases: the pattern also goes into the workspace of the decode plans (in the command buffers, re-recorded every step); RUE_PLAN_POISON in the environment takes precedence
void plan_poison_for(uint32_t pat) {
  if (std::getenv("RUE_PLAN_POISON")) return;
  bool on = true;
  uint32_t w = pat;
  if (pat == kStale || pat == kStaleWs) on = false;
  else if (pat == kStaleCells) w = 0;
  else if ((pat & 0xffffff00u) == kRandBase || pat == kRandWs || pat == kRandWs2) w = 0xc0a0c0a0u;
  set_plan_poison(on, w);
}
void plan_poison_off() { if (!std::getenv("RUE_PLAN_POISON")) set_plan_poison(false); }
// the plan poison for the plans that are recorded while the object lives (draft mode: the drafters' plans); off again afterwards
struct PlanPoisonScope {
  explicit PlanPoisonScope(uint32_t pat) { plan_poison_for(pat); }
  ~PlanPoisonScope() { plan_poison_off(); }
  PlanPoisonScope(const PlanPoisonScope&) = delete;
  PlanPoisonScope& operator=(const PlanPoisonScope&) = delete;
};

CaseRun run_case(GpuCore& core, GpuPrefill& pf, const std::vector<int32_t>& ids, const Case& cs, uint32_t pat, bool resid, bool poison_cells = true) {
  CaseRun r;
  g_cur_pat = pat;
  prepare_run(core, pf, pat, poison_cells);
  std::vector<Resid>* sink = &r.cap.resid;
  if (resid) {
    pf.block_hook = [sink, &core](uint32_t pos0, uint32_t T, int block, Workspace& ws) {
      if (block < 0) return;
      const uint64_t off = ws.offset(block == 0 ? "R" : "R2");
      std::vector<uint8_t> buf(size_t(T) * 32768);
      ws.arena().download(off, buf.data(), buf.size());
      Resid x;
      x.pos0 = pos0;
      x.block = block;
      for (uint32_t t = 0; t < T; ++t) x.row_hash.push_back(fnv(buf.data() + size_t(t) * 32768, 32768));
      sink->push_back(std::move(x));
    };
  } else {
    pf.block_hook = nullptr;
  }
  const double t0 = now_s();
  uint32_t from = 0;
  Buf genbuf;
  genbuf.name = "gen";
  genbuf.ty = Ty::Raw;
  genbuf.row_bytes = 8;
  if (cs.decode) {
    plan_poison_for(pat);
    from = cs.cuts.back();
    const uint32_t plain = cs.gen ? from - 1 : from;
    for (uint32_t i = 0; i < plain; ++i) core.step(static_cast<uint32_t>(ids[i]), HeadMode::None);
    uint32_t cur = static_cast<uint32_t>(ids[from - 1]);
    for (uint32_t g = 0; g < cs.gen; ++g) {   // the greedy head (the fused two-stage form) over the sparse or dense plan
      const StepResult sr = core.step(cur, HeadMode::Greedy);
      uint32_t w[2] = {sr.token, 0};
      std::memcpy(&w[1], &sr.logit, 4);
      const uint8_t* b = reinterpret_cast<const uint8_t*>(w);
      genbuf.data.insert(genbuf.data.end(), b, b + 8);
      genbuf.row_pos.push_back(g);
      cur = sr.token;
    }
    if (cs.gen) {
      from = core.seq().pos;
      uint32_t wp = 0;
      if (plan_poison_state(&wp)) {   // positive control: after the last step the dead space of the workspace (never written by the plan) must still hold the pattern the switch is on with
        Workspace& w = *core.exec(from - 1 >= 2051, HeadMode::Greedy).ws;
        std::vector<uint32_t> buf(w.arena().capacity() / 4);
        w.arena().download(0, buf.data(), buf.size() * 4);
        size_t k = 0;
        for (uint32_t x : buf) k += x == wp;
        std::printf("    [control] decode workspace after the last step: %zu of %zu words still hold the pattern %08x\n", k, buf.size(), wp);
        if (k == 0) fail("decode control: no word of the decode workspace holds the pattern %08x after the last step (the plan poison did not reach it)", wp);
      }
    }
    plan_poison_off();
  } else {
    for (uint32_t to : cs.cuts) {
      if (pf.feed(ids, from, to) != to) fail("feed stopped");
      from = to;
    }
  }
  r.read_s = now_s() - t0;
  pf.block_hook = nullptr;
  r.cap = [&] { Capture c = capture(core, from); c.resid = std::move(*sink); if (cs.gen) c.bufs.push_back(std::move(genbuf)); return c; }();
  return r;
}

// bitwise comparison of two captures; prints the differences; returns the number of differing buffers
struct Diff {
  int nbuf = 0;
  int nresid = 0;
  int nnan = 0;
};
Diff compare(const Capture& a, const Capture& b, const char* tag, bool verbose = true) {
  Diff d;
  for (size_t i = 0; i < a.bufs.size(); ++i) {
    const Buf& x = a.bufs[i];
    const Buf& y = b.bufs[i];
    size_t nrows = x.data.size() / std::max<size_t>(x.row_bytes, 1), bad = 0, first = SIZE_MAX, last = 0, nan = 0;
    double max_rel = 0;
    for (size_t r = 0; r < nrows; ++r) {
      const uint8_t* p = x.data.data() + r * x.row_bytes;
      const uint8_t* q = y.data.data() + r * x.row_bytes;
      // NaN scan (either side)
      auto isnan_at = [&](const uint8_t* u) {
        bool any = false;
        if (x.ty == Ty::Raw) return false;   // token ids and logit bits of the greedy steps: not floats
        if (x.ty == Ty::F32) { for (size_t k = 0; k < x.row_bytes / 4; ++k) { float f; std::memcpy(&f, u + 4 * k, 4); any |= !std::isfinite(f); } }
        else { for (size_t k = 0; k < x.row_bytes / 2; ++k) { uint16_t h; std::memcpy(&h, u + 2 * k, 2); any |= ((h >> 10) & 31u) == 31u; } }
        return any;
      };
      if (isnan_at(p) || isnan_at(q)) ++nan;
      if (std::memcmp(p, q, x.row_bytes) != 0) {
        ++bad;
        if (first == SIZE_MAX) first = r;
        last = r;
        double num = 0, den = 0;
        if (x.ty == Ty::F32) {
          for (size_t k = 0; k < x.row_bytes / 4; ++k) { float u, v; std::memcpy(&u, p + 4 * k, 4); std::memcpy(&v, q + 4 * k, 4); num += (double(u) - v) * (double(u) - v); den += double(v) * v; }
        } else {
          for (size_t k = 0; k < x.row_bytes / 2; ++k) { uint16_t u, v; std::memcpy(&u, p + 2 * k, 2); std::memcpy(&v, q + 2 * k, 2); const double fu = h2f(u), fv = h2f(v); num += (fu - fv) * (fu - fv); den += fv * fv; }
        }
        const double e = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
        max_rel = std::max(max_rel, e);
      }
    }
    if (bad || nan) {
      ++d.nbuf;
      if (nan) ++d.nnan;
      if (verbose)
        std::printf("    %-10s %s: %zu of %zu rows differ (first row/pos %u, last %u), max rel %.3e%s\n", x.name.c_str(), tag, bad, nrows, first == SIZE_MAX ? 0 : x.row_pos[first],
                    bad ? x.row_pos[last] : 0, max_rel, nan ? strf(", %zu rows with NaN/Inf", nan).c_str() : "");
    }
  }
  if (a.resid.size() == b.resid.size()) {
    for (size_t i = 0; i < a.resid.size(); ++i) {
      const Resid& x = a.resid[i];
      const Resid& y = b.resid[i];
      for (size_t t = 0; t < x.row_hash.size(); ++t)
        if (x.row_hash[t] != y.row_hash[t]) {
          ++d.nresid;
          if (verbose && d.nresid <= 3) std::printf("    residual %s: chunk at %u, after block %d, row %zu (position %zu) is the first row that differs\n", tag, x.pos0, x.block, t, size_t(x.pos0) + t);
          break;
        }
    }
    if (verbose && d.nresid > 3) std::printf("    residual %s: %d (chunk, block) pairs differ in total\n", tag, d.nresid);
  } else if (a.resid.size() != b.resid.size()) {
    std::printf("    residual: different number of block captures\n");
    ++d.nresid;
  }
  return d;
}

void check_suite(const std::string& suite) {
  static const char* const known[] = {"tails", "mod16", "mod16lo", "mod16hi", "cross", "repro", "big", "multi", "ngram", "grid", "decode", "all"};
  if (std::find(std::begin(known), std::end(known), suite) == std::end(known)) fail("unknown suite '%s' (tails, mod16, mod16lo, mod16hi, cross, repro, big, multi, ngram, grid, decode, all)", suite.c_str());
}

// The cases of a suite. A suite that names a case longer than --n is an error (a dropped case would be a test that silently covers less), and so is an unknown suite.
std::vector<Case> make_cases(const std::string& suite, uint32_t n_max) {
  check_suite(suite);
  std::vector<Case> v;
  auto add = [&](std::string name, std::vector<uint32_t> cuts, bool decode = false) {
    if (cuts.empty()) fail("suite %s: case '%s' has no feed", suite.c_str(), name.c_str());
    if (cuts.back() > n_max) fail("suite %s: case '%s' reads %u tokens, more than --n %u", suite.c_str(), name.c_str(), cuts.back(), n_max);
    v.push_back({std::move(name), std::move(cuts), decode});
  };
  if (suite == "decode") {   // plain decode steps over 2,051 (the indexer plan): the decode attention is not a matrix-core kernel, a different mechanism, tested for the record
    add("decode steps, 2,100 tokens", {2100}, true);
    add("decode steps, 2,103 tokens", {2103}, true);
    if (n_max < 2100) fail("suite decode: the cases read 2,100 tokens, more than --n %u", n_max);
    v.push_back({"decode steps 2,040 + 40 greedy head steps (dense -> indexer plan)", {2040}, true, 40});
    v.push_back({"decode steps 2,100 + 40 greedy head steps (indexer plan)", {2100}, true, 40});
  }
  const uint32_t tails[] = {1, 3, 15, 17, 37, 73, 74};
  if (suite == "tails" || suite == "all") {
    for (uint32_t L : tails) add(strf("single chunk of %u", L), {L});
    for (uint32_t L : {16u, 4u, 130u}) add(strf("single chunk of %u", L), {L});
    for (uint32_t L : tails) add(strf("1 chunk of 4096 + tail %u (one feed)", L), {4096 + L});
    for (uint32_t L : tails) add(strf("feeds 4096 | tail %u", L), {4096, 4096 + L});
  }
  if (suite == "mod16" || suite == "mod16lo" || suite == "mod16hi" || suite == "all") {
    for (uint32_t base : {300u, 2300u})
      if ((base == 300u && suite != "mod16hi") || (base == 2300u && suite != "mod16lo"))
      for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t len2 : {150u, 3u, 17u, 74u}) add(strf("start %u (%u mod 16, %u mod 4), second feed %u", base + r, (base + r) % 16, (base + r) % 4, len2), {base + r, base + r + len2});
  }
  if (suite == "cross" || suite == "all") {
    add("single chunk crossing 2,051 [0,2100)", {2100});
    add("feeds 2000 | 2100", {2000, 2100});
    add("feeds 2040 | 2060 | 2200", {2040, 2060, 2200});
    add("feeds 2051 | 2100", {2051, 2100});
    add("feeds 2050 | 2052 | 2300", {2050, 2052, 2300});
    add("feeds 1000 | 2051 | 2400", {1000, 2051, 2400});
    add("feeds 2049 | 2053 | 2062", {2049, 2053, 2062});
    add("feeds 2047 | 2100", {2047, 2100});
    add("feeds 2048 | 2051 | 2100", {2048, 2051, 2100});
    add("feeds 17 | 2060", {17, 2060});
    add("feeds 3 | 2060", {3, 2060});
    add("feeds 2000 | 2003 | 2100", {2000, 2003, 2100});
  }
  if (suite == "repro" || suite == "all" || suite == "big") {
    add("reproducer: feeds 4099 | 5300", {4099, 5300});
    add("feeds 4098 | 5300", {4098, 5300});
    add("feeds 4100 | 5300", {4100, 5300});
    add("feeds 4097 | 5300", {4097, 5300});
    add("feeds 4096 | 4099 | 5300", {4096, 4099, 5300});
    add("one feed 5300", {5300});
    add("feeds 3 | 4099 | 5300", {3, 4099, 5300});
    add("feeds 4103 | 5300", {4103, 5300});
  }
  if (suite == "multi") {   // feeds that continue more than once (three to six feeds), cuts at odd and even positions, chunk ends at every parity
    add("feeds 1000 | 2049 | 2051 | 3000", {1000, 2049, 2051, 3000});
    add("feeds 4093 | 4097 | 4099 | 4103 | 5000", {4093, 4097, 4099, 4103, 5000});
    add("feeds 17 | 4099 | 4101 | 4105 | 5300", {17, 4099, 4101, 4105, 5300});
    add("feeds 4096 | 4097 | 4098 | 4099 | 4100 | 4101", {4096, 4097, 4098, 4099, 4100, 4101});
    add("feeds 2047 .. 2053 one row each", {2047, 2048, 2049, 2050, 2051, 2052, 2053});
    add("feeds 4095 | 4096 | 4097 | 5300", {4095, 4096, 4097, 5300});
    add("feeds 4098 | 4101 | 4104 | 4107 | 5300", {4098, 4101, 4104, 4107, 5300});
    add("feeds 3 | 2051 | 2052 | 2053 | 4099 | 5300", {3, 2051, 2052, 2053, 4099, 5300});
  }
  if (suite == "ngram") {   // the n-gram rows of block 1 (conv ring of 9 rows, hash of the last two tokens) across a boundary: feeds cut at every position below 14
    for (uint32_t c = 1; c <= 13; ++c) add(strf("feeds %u | %u", c, c + 40), {c, c + 40});
    add("feeds 1 .. 12 one row each, then 100", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 112});
    add("feeds 9 | 10 | 11 | 12 | 100", {9, 10, 11, 12, 100});
    add("feeds 8 | 9 | 300", {8, 9, 300});
  }
  if (suite == "grid") {   // --starts a,b,c --lens x,y,z: two feeds [0, S) and [S, S + L) for every pair
    for (uint32_t S : g_starts)
      for (uint32_t L : g_lens) add(strf("feeds %u | +%u (= %u)", S, L, S + L), {S, S + L});
  }
  return v;
}

// ---- logits -------------------------------------------------------------------------------------------------------------------------
struct LogitCmp { double kl = 0, max_diff = 0, margin = 0; long top_a = 0, top_b = 0; bool top1 = false; };
LogitCmp compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
  auto lse = [](const std::vector<float>& g, size_t& arg, double& second) {
    double m = -1e300;
    arg = 0;
    for (size_t i = 0; i < g.size(); ++i) if (g[i] > m) m = g[i], arg = i;
    second = -1e300;
    double z = 0;
    for (size_t i = 0; i < g.size(); ++i) { z += std::exp(double(g[i]) - m); if (i != arg && g[i] > second) second = g[i]; }
    return m + std::log(z);
  };
  size_t aa, ab;
  double sa, sb;
  const double la = lse(a, aa, sa), lb = lse(b, ab, sb);
  LogitCmp c;
  for (size_t i = 0; i < a.size(); ++i) {
    const double p = std::exp(double(a[i]) - la);
    if (p > 1e-12) c.kl += p * ((double(a[i]) - la) - (double(b[i]) - lb));
    c.max_diff = std::max(c.max_diff, std::fabs(double(a[i]) - double(b[i])));
  }
  c.top_a = static_cast<long>(aa);
  c.top_b = static_cast<long>(ab);
  c.top1 = aa == ab;
  c.margin = double(a[aa]) - sa;
  return c;
}

// relative error of f16 rows, a against the reference b: per row rms(diff) / rms(b)
std::vector<double> row_err(const Buf& a, const Buf& b) {
  std::vector<double> e;
  const size_t nrows = a.data.size() / a.row_bytes;
  for (size_t r = 0; r < nrows; ++r) {
    double num = 0, den = 0;
    for (size_t k = 0; k < a.row_bytes / 2; ++k) {
      uint16_t u, v;
      std::memcpy(&u, a.data.data() + r * a.row_bytes + 2 * k, 2);
      std::memcpy(&v, b.data.data() + r * a.row_bytes + 2 * k, 2);
      const double fu = h2f(u), fv = h2f(v);
      num += (fu - fv) * (fu - fv);
      den += fv * fv;
    }
    e.push_back(!std::isfinite(num) ? 1e30 : (den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0)));
  }
  return e;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = "poison", text, suite = "tails", only;
    uint32_t kv = 0, nmax = 0, n = 0;
    std::vector<uint32_t> cut;
    std::vector<uint32_t> pats = {kPatZ, kPatA, kPatB, kPatNan, kRandBase | 7u, kStale};   // zero (a fresh engine), two finite patterns, a quiet NaN, random finite cells, the leftovers of the previous run
    bool resid = false, zero = false, parity = false, nocells = false, digest = false, lifetime = false;
    std::vector<std::vector<uint32_t>> cutlists;
    uint32_t chunk = 0, rec_from = 0;
    std::vector<std::pair<std::string, std::string>> alt;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string { if (i + 1 >= argc) fail("missing value after %s", a.c_str()); return argv[++i]; };
      if (a == "--text") text = next();
      else if (a == "--mode") mode = next();
      else if (a == "--suite") suite = next();
      else if (a == "--kv") kv = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--n") n = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--cut" || a == "--cases") {   // one list "a,b,c" (feeds [0, a), [a, b), ...) or several separated by ';'
        const std::string v = next();
        size_t x = 0;
        while (x <= v.size()) {
          size_t y = v.find(';', x);
          if (y == std::string::npos) y = v.size();
          if (y > x) cutlists.push_back(parse_list(v.substr(x, y - x)));
          x = y + 1;
        }
        if (!cutlists.empty()) cut = cutlists[0];
      }
      else if (a == "--starts") g_starts = parse_list(next());
      else if (a == "--lens") g_lens = parse_list(next());
      else if (a == "--cap-from") g_cap_from = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--digest") digest = true;
      else if (a == "--alt") {
        const std::string v = next();
        for (size_t x = 0; x <= v.size();) {
          size_t y = v.find(',', x);
          if (y == std::string::npos) y = v.size();
          const std::string one = v.substr(x, y - x);
          const size_t eq = one.find('=');
          if (eq == std::string::npos || eq == 0) fail("--alt NAME=VALUE[,NAME=VALUE...]");
          alt.push_back({one.substr(0, eq), one.substr(eq + 1)});
          x = y + 1;
        }
      }
      else if (a == "--lifetime") lifetime = true;
      else if (a == "--lifetime-hit") { const std::string v = next(); const size_t at = v.find('@'); if (at == std::string::npos) fail("--lifetime-hit BUFFER@STAGE"); g_hit_buf = v.substr(0, at); g_hit_stage = v.substr(at + 1); }
      else if (a == "--lifetime-shrink") g_life_shrink = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--lifetime-only") { const std::string v = next(); size_t x = 0; while (x <= v.size()) { size_t y = v.find(',', x); if (y == std::string::npos) y = v.size(); if (y > x) g_life_only.insert(v.substr(x, y - x)); x = y + 1; } }
      else if (a == "--only") only = next();
      else if (a == "--rand-scale") g_rand_scale = std::stof(next());
      else if (a == "--rand-const") { g_rand_scale = std::stof(next()); g_rand_const = true; }
      else if (a == "--rand-range") { const auto r = parse_list(next()); g_rand_lo = r.at(0); g_rand_hi = r.at(1); }
      else if (a == "--from") rec_from = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--chunk") chunk = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--resid") resid = true;
      else if (a == "--zero") zero = true;
      else if (a == "--pats") { pats.clear(); for (uint32_t v : parse_hex_list(next())) pats.push_back(v); }
      else if (a == "--parity") parity = true;
      else if (a == "--no-cell-poison") nocells = true;
      else fail("unknown option %s\nusage: rue-pfpoison --text FILE[,FILE] [--mode poison|right|stage|snap|draft] [--suite tails|mod16|mod16lo|mod16hi|cross|repro|big|multi|ngram|grid|decode|all] [--n N] [--kv CELLS] [--chunk C]\n"
                "       [--cases a,b;c,d,e | --cut a,b,...] [--starts a,b --lens x,y] [--pats 0xP,...] [--only SUBSTR] [--resid] [--zero] [--parity] [--lifetime] [--lifetime-hit BUF@STAGE] [--lifetime-shrink K]\n"
                "       [--lifetime-only A,B] [--digest] [--alt NAME=VALUE,...] [--no-cell-poison] [--cap-from POS] [--from POS] [--rand-scale X] [--rand-const X] [--rand-range LO,HI]", a.c_str());
    }
    if (zero) pats.push_back(0u);
    // a comparison needs two different patterns (one pattern is one class: trivially "ok")
    auto need_patterns = [&] { if (std::set<uint32_t>(pats.begin(), pats.end()).size() < 2) fail("--pats needs at least two different patterns (a single pattern compares nothing)"); };
    // arguments that cannot give a comparison are errors before anything is loaded
    if (mode == "poison" || mode == "snap" || mode == "draft") need_patterns();
    if ((mode == "poison" || mode == "draft") && cutlists.empty()) check_suite(suite);
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    if (text.empty()) fail("--text FILE[,FILE...] is required");
    nmax = n ? n : 5300;
    GpuCoreOptions go;
    go.kv_cells = kv ? kv : (nmax + 64 + 3) / 4 * 4;
    go.calibrate = false;
    go.verbose = false;
    if (mode == "draft") { go.features = true; go.prefill_mtp = true; go.prefill_taps = true; }   // the layout of `--draft auto`: the draft block's stages in the chunk plan, the DFlash2 tap arrays
    if (chunk) setenv("RUE_PREFILL_CHUNK", std::to_string(chunk).c_str(), 1);
    GpuCore core(go);
    GpuPrefill* pfp = &core.prefill();
    std::unique_ptr<GpuPrefill> own;
    if (parity) {
      PrefillOptions po;
      po.chunk = chunk ? chunk : 4096;
      po.parity = true;
      po.verbose = false;
      own = std::make_unique<GpuPrefill>(core, po);
      pfp = own.get();
    }
    if (lifetime) {   // the production workspace (aliased), one command buffer per stage, dead memory poisoned after every stage
      PrefillOptions po;
      po.chunk = chunk ? chunk : 4096;
      po.stage_cbs = true;
      po.verbose = false;
      own = std::make_unique<GpuPrefill>(core, po);
      pfp = own.get();
      pfp->stage_hook = [pfp](uint32_t, uint32_t, const std::string& st, Workspace& ws) { lifetime_poison(*pfp, g_cur_pat, st, ws); };
    }
    GpuPrefill& pf = *pfp;
    std::vector<int32_t> ids;
    {
      tok::Tokenizer tk = tok::Tokenizer::load(core.weights_file());
      std::string all;
      size_t a = 0;
      while (a <= text.size()) {
        size_t b = text.find(',', a);
        if (b == std::string::npos) b = text.size();
        all += slurp(text.substr(a, b - a)) + "\n";
        a = b + 1;
      }
      ids = tk.encode(all, false);
    }
    const size_t text_tokens = ids.size();   // before the text is repeated up to --n
    if (ids.size() < nmax) { const size_t m = ids.size(); while (ids.size() < nmax) ids.push_back(ids[ids.size() % m]); }
    // another text, the same text shifted by up to 50,000 tokens (right and snap modes: what an earlier, different request left behind). It is another text only when the text is
    // longer than --n plus the shift; snap mode checks that for its cases.
    std::vector<int32_t> other_ids(ids.begin() + std::min<size_t>(ids.size() - nmax, 50000), ids.end());
    other_ids.resize(nmax, 0);
    ids.resize(nmax);
    std::printf("text: %zu tokens, kv %u cells, chunk %u, workspace %.0f MiB%s\n", ids.size(), go.kv_cells, pf.capacity(), pf.workspace_bytes() / 1048576.0, parity ? " (parity layout)" : "");
    std::printf("patterns:");
    for (uint32_t p : pats) std::printf(" %08x", p);
    std::printf("\n");

    if (!alt.empty() && (mode != "poison" || pats.size() < 2)) fail("--alt needs --mode poison and at least two patterns");
    if (mode == "poison") {
      std::vector<Case> cases;
      if (cutlists.empty()) cases = make_cases(suite, nmax);
      else
        for (const auto& cl : cutlists) {
          if (cl.empty() || cl.back() > nmax) fail("a cut list reads %u tokens, more than --n %u", cl.empty() ? 0u : cl.back(), nmax);
          std::string nm = "cut list";
          for (uint32_t c : cl) nm += strf(" %u", c);
          cases.push_back({nm, cl});
        }
      int bad = 0, run = 0;
      for (const Case& cs : cases) {
        if (!only.empty() && cs.name.find(only) == std::string::npos) continue;
        ++run;
        std::vector<CaseRun> runs;
        for (size_t k = 0; k < pats.size(); ++k) {
          std::vector<std::pair<std::string, std::string>> keep;      // the values the switches had ("\x01": not set)
          if (k + 1 == pats.size())
            for (const auto& e : alt) {
              const char* old = std::getenv(e.first.c_str());
              keep.push_back({e.first, old ? old : "\x01"});
              setenv(e.first.c_str(), e.second.c_str(), 1);
            }
          runs.push_back(run_case(core, pf, ids, cs, pats[k], resid, !nocells));
          for (const auto& e : keep) { if (e.second == "\x01") unsetenv(e.first.c_str()); else setenv(e.first.c_str(), e.second.c_str(), 1); }
        }
        // classes of identical captures
        std::vector<std::vector<size_t>> classes;
        for (size_t k = 0; k < runs.size(); ++k) {
          bool placed = false;
          for (auto& c : classes) {
            Diff d = compare(runs[c[0]].cap, runs[k].cap, "", false);
            if (!d.nbuf && !d.nresid) { c.push_back(k); placed = true; break; }
          }
          if (!placed) classes.push_back({k});
        }
        const bool ok = classes.size() == 1;
        if (digest) for (size_t k = 0; k < runs.size(); ++k) std::printf("DIGEST %s | %08x | %016llx\n", cs.name.c_str(), pats[k], (unsigned long long)digest_of(runs[k].cap));
        std::string cl;
        for (auto& c : classes) { cl += " {"; for (size_t k : c) cl += strf(" %08x", pats[k]); cl += " }"; }
        std::printf("%-5s %s  (read %.2f s)%s\n", ok ? "ok" : "DIFF", cs.name.c_str(), runs[0].read_s, ok ? "" : strf("  classes:%s", cl.c_str()).c_str());
        if (!ok) {
          ++bad;
          for (size_t c = 1; c < classes.size(); ++c) compare(runs[classes[0][0]].cap, runs[classes[c][0]].cap, strf("%08x vs %08x", pats[classes[0][0]], pats[classes[c][0]]).c_str());
        }
      }
      if (run == 0) fail("no case ran (%zu cases, --only '%s')", cases.size(), only.c_str());
      if (lifetime) std::printf("lifetime poison: %llu stage hooks overwrote %.1f GiB of dead workspace (%.0f MiB per stage of a %.0f MiB arena)%s\n", (unsigned long long)g_life_stages, g_life_bytes / 1073741824.0,
                                g_life_stages ? g_life_bytes / 1048576.0 / g_life_stages : 0.0, pf.workspace_bytes() / 1048576.0, g_life_shrink ? "  [positive control: lifetimes shortened]" : "");
      std::printf("\n%d of %d cases differ between the poison patterns\nRESULT: %s\n", bad, run, bad ? "FAIL" : "ok");
      return bad ? 1 : 0;
    }

    if (mode == "right") {   // the state and the logits of the feed list against ONE feed and against decode steps
      if (cut.empty()) fail("--cut a,b,... required (the last cut is the length)");
      const uint32_t N = cut.back();
      Case cs{"cut list", cut}, one{"one feed", {N}};
      // reference 1: decode steps
      core.reset_state();
      poison_state(core, kPatA);
      pf.set_poison(false);
      for (uint32_t i = 0; i + 1 < N; ++i) core.step(static_cast<uint32_t>(ids[i]), HeadMode::None);
      Capture D = capture(core, N - 1);
      core.step(static_cast<uint32_t>(ids[N - 1]), HeadMode::Logits);
      const std::vector<float> Ld = core.read_logits();
      std::printf("decode steps: %u tokens\n", N - 1);
      auto logits_of = [&](const Case& c, uint32_t pat) {
        Case c2 = c;
        c2.cuts.back() = N - 1;   // the last prompt token is read by a decode step (it has the head), as Session::set_prompt does
        CaseRun r = run_case(core, pf, ids, c2, pat, true);   // kPatZ: the cells and the workspace are zeroed first; kStale: left as the previous read left them
        core.step(static_cast<uint32_t>(ids[N - 1]), HeadMode::Logits);
        return std::make_pair(std::move(r.cap), core.read_logits());
      };
      auto [S1, L1] = logits_of(one, kPatZ);       // ONE feed, fresh memory
      auto [SA, LA] = logits_of(cs, kPatZ);        // the feed list, fresh memory (cells and workspace zero)
      auto [SB, LB] = logits_of(cs, kStale);       // the feed list again, on what the previous read left behind (a later request)
      auto [S2, L2] = logits_of(one, kStale);      // ONE feed on the leftovers
      // the leftovers of ANOTHER prompt (an earlier request of a different text of the same length): read it, then the feed list on top of it
      core.reset_state();
      pf.set_poison(false);
      pf.feed(other_ids, 0, N);
      auto [S3, L3] = logits_of(cs, kStale);
      const uint32_t boundary = cut.size() > 1 ? cut[cut.size() - 2] : 0;
      auto rep = [&](const char* name, const Capture& X, const std::vector<float>& LX, const Capture& R, const std::vector<float>& LR, uint32_t bnd) {
        LogitCmp lc = compare_logits(LR, LX);
        std::printf("%s: first-token logits KL %.3e, max |dlogit| %.3e, top-1 %s (ref token %ld, margin %.3f)\n", name, lc.kl, lc.max_diff, lc.top1 ? "same" : "DIFFERENT", lc.top_a, lc.margin);
        double km = 0, kx = 0, vm = 0, vx = 0, pm = 0, px = 0, knm = 0, knx = 0;
        size_t kn = 0, vn = 0, pn = 0, knn = 0;
        for (size_t i = 0; i < X.bufs.size(); ++i) {
          const Buf& x = X.bufs[i];
          const Buf& r = R.bufs[i];
          const bool isk = x.name.rfind("K.", 0) == 0, isv = x.name.rfind("V.", 0) == 0, isp = x.name.rfind("pooled.", 0) == 0;
          if (!isk && !isv && !isp) continue;
          std::vector<double> e = row_err(x, r);
          for (size_t row = 0; row < e.size(); ++row) {
            const uint32_t pos = isp ? static_cast<uint32_t>(row) * 4 : static_cast<uint32_t>(row);
            const bool near = bnd > 0 && pos + 8 >= bnd && pos < bnd + 48;
            if (isk) { km += e[row]; ++kn; kx = std::max(kx, e[row]); if (near) { knm += e[row]; ++knn; knx = std::max(knx, e[row]); } }
            else if (isv) { vm += e[row]; ++vn; vx = std::max(vx, e[row]); }
            else { pm += e[row]; ++pn; px = std::max(px, e[row]); }
          }
        }
        std::printf("    K cells: mean %.2e max %.2e | V cells: mean %.2e max %.2e | pooled keys: mean %.2e max %.2e | K rows near the boundary %u (-8..+48): mean %.2e max %.2e\n", kn ? km / kn : 0.0, kx, vn ? vm / vn : 0.0, vx,
                    pn ? pm / pn : 0.0, px, bnd, knn ? knm / knn : 0.0, knx);
        if (bnd > 0 && bnd % 4 != 0) {   // the pooled key of the block the boundary splits, against the 32 blocks after it (errors grow with the distance from a cut: chaos): per block the worst and the mean over the 10 layers
          const size_t sb = bnd / 4;
          std::vector<double> emax, emean;
          size_t nl = 0;
          for (size_t i = 0; i < X.bufs.size(); ++i) {
            if (X.bufs[i].name.rfind("pooled.", 0) != 0) continue;
            std::vector<double> e = row_err(X.bufs[i], R.bufs[i]);
            if (emax.empty()) { emax.assign(e.size(), 0.0); emean.assign(e.size(), 0.0); }
            for (size_t r = 0; r < e.size(); ++r) { emax[r] = std::max(emax[r], e[r]); emean[r] += e[r]; }
            ++nl;
          }
          double nmax = 0, nmean = 0;
          size_t nn = 0;
          for (size_t b = sb + 1; b < std::min(emax.size(), sb + 33); ++b)
            if (b != sb) { nmax += emax[b]; nmean += emean[b] / std::max<size_t>(nl, 1); ++nn; }
          if (sb < emax.size() && nn)
            std::printf("    pooled key of the split block %zu: over the layers worst %.2e / mean %.2e; the next 32 blocks: worst-of-layers averaged %.2e / mean averaged %.2e\n", sb, emax[sb],
                        emean[sb] / std::max<size_t>(nl, 1), nmax / nn, nmean / nn);
        }
      };
      std::printf("reference = decode steps (RUE_PREFILL=off path), n = %u (the last token by a decode step)\n", N);
      rep("ONE feed, fresh memory", S1, L1, D, Ld, boundary);
      rep("feed list, fresh memory", SA, LA, D, Ld, boundary);
      rep("feed list, on leftovers", SB, LB, D, Ld, boundary);
      rep("ONE feed, on leftovers", S2, L2, D, Ld, boundary);
      rep("feed list, on another prompt's leftovers", S3, L3, D, Ld, boundary);
      std::printf("reference = ONE feed, fresh memory\n");
      rep("feed list, fresh memory", SA, LA, S1, L1, boundary);
      rep("feed list, on leftovers", SB, LB, S1, L1, boundary);
      rep("ONE feed, on leftovers", S2, L2, S1, L1, boundary);
      std::printf("reference = feed list, fresh memory\n");
      rep("feed list, on leftovers", SB, LB, SA, LA, boundary);
      rep("feed list, on another prompt's leftovers", S3, L3, SA, LA, boundary);
      // verdict: (1) the read does not depend on the memory it starts from: the feed list on leftovers = fresh, bit for bit (state and logits); the same for ONE feed;
      //          (2) its first-token logits are within KL 0.05 of decode steps (the criterion of rue-prefillparity; the model is chaotic: the KL of ONE feed against a
      //              feed list, two valid evaluations, is printed, not judged: 5.5e-2 on a text whose two best tokens are 0.47 apart)
      const Diff d1 = compare(SA, SB, "fresh vs leftovers"), d2 = compare(S1, S2, "one feed fresh vs leftovers");
      const bool same1 = LA == LB, same2 = L1 == L2;
      const LogitCmp kd = compare_logits(Ld, LA), ko = compare_logits(L1, LA);
      const Diff d3 = compare(SA, S3, "fresh vs another prompt's leftovers");
      const bool same3 = LA == L3;
      std::printf("feed list on another prompt's leftovers = fresh: %s\n", d3.nbuf == 0 && same3 ? "yes" : "NO");
      const bool ok = d1.nbuf == 0 && d2.nbuf == 0 && d3.nbuf == 0 && same1 && same2 && same3 && kd.kl < 0.05;
      std::printf("verdict: leftovers independent: feed list %s, one feed %s; KL(decode || feed list) %.3e (limit 0.05), KL(one feed || feed list) %.3e (not judged) -> %s\n", d1.nbuf == 0 && same1 ? "yes" : "NO", d2.nbuf == 0 && same2 ? "yes" : "NO", kd.kl,
                  ko.kl, ok ? "ok" : "FAIL");
      return ok ? 0 : 1;
    }

    if (mode == "stage") {   // bisect: after every stage the buffers it writes (rows [0, T) and the padding rows up to the next multiple of 16), pattern A against pattern B
      if (cut.empty()) fail("--cut a,b,... required");
      std::map<std::string, std::vector<uint64_t>> hA;   // key "chunkpos/stage/buffer/part" -> hashes
      std::map<std::string, std::vector<uint8_t>> rawA, rawB, *raw_cur = &rawA;   // the bytes of the small entries (to print the first differing word)
      std::vector<std::string> order;
      auto run = [&](uint32_t pat, std::map<std::string, std::vector<uint64_t>>& h, bool record_order) {
        prepare_run(core, pf, pat, true);
        pf.block_hook = nullptr;
        pf.stage_hook = [&](uint32_t pos0, uint32_t T, const std::string& st, Workspace& ws) {
          if (pos0 < rec_from) return;
          const PrefillPlan* pl = pf.running_plan();
          const PlanStage* ps = nullptr;
          for (const PlanStage& s : pl->plan.stages()) if (s.name == st) { ps = &s; break; }
          std::set<std::string> wr;
          for (const PlanDispatch& d : ps->dispatches) for (const std::string& w : d.writes) wr.insert(w);
          const uint32_t cap = pf.capacity(), Tp = (T + 15) / 16 * 16;
          auto dl = [&](const std::string& w, uint64_t at, uint64_t bytes) {
            std::vector<uint8_t> buf(bytes);
            if (bytes) ws.arena().download(ws.offset(w) + at, buf.data(), bytes);
            return buf;
          };
          auto put = [&](const std::string& w, const char* tag, const std::vector<uint8_t>& buf) {
            const std::string key = strf("%u|%s|%s|%s", pos0, st.c_str(), w.c_str(), tag);
            h[key] = {fnv(buf.data(), buf.size() / 8 * 8)};
            if (buf.size() <= (4u << 20)) (*raw_cur)[key] = buf;
            if (record_order) order.push_back(key);
          };
          // group of the indexer stages: "...idx_score<gi>", "...idx_select<gi>", "...idx_union<gi>"
          int gi = 0;
          for (const char* k : {"idx_score", "idx_select", "idx_union"}) { const size_t q = st.find(k); if (q != std::string::npos) gi = std::atoi(st.c_str() + q + std::strlen(k)); }
          const uint32_t G = pl->cfg.idx_group, first_row = pos0 >= 2051 ? 0 : 2051 - pos0, g0 = first_row / 16 * 16 + uint32_t(gi) * G;
          const uint32_t grows = g0 < T ? std::min(G, T - g0) : 0, nvmax = (pos0 + T) / 4, stride = (std::max(nvmax, 1u) + 15) / 16 * 16, ucap = 8320;
          for (const std::string& w : wr) {
            auto it = pl->plan.buffers().find(w);
            if (it == pl->plan.buffers().end() || it->second.external) continue;
            const uint64_t bytes = it->second.bytes;
            if (w == "idx.score") {   // rows of the group, valid blocks only (b < nv(row)): the tile's other entries are meaningless by contract
              std::vector<uint8_t> all;
              for (uint32_t r = 0; r < grows; ++r) {
                const uint32_t p = pos0 + g0 + r;
                if (p <= 2050) continue;
                std::vector<uint8_t> row = dl(w, uint64_t(r) * stride * 4, uint64_t((p + 1) >> 2) * 4);
                all.insert(all.end(), row.begin(), row.end());
              }
              put(w, "valid", all);
            } else if (w == "idx.sel") {
              uint32_t nrows = 0;
              for (uint32_t r = 0; r < grows; ++r) if (pos0 + g0 + r > 2050) nrows = r + 1;
              put(w, "rows", dl(w, 0, uint64_t(nrows) * 2048));
            } else if (w == "idx.ublk" || w == "idx.umask" || w == "idx.ucount") {
              std::vector<uint8_t> all;
              for (uint32_t tile = g0 / 16; tile * 16 < g0 + grows; ++tile) {
                std::vector<uint8_t> uc = dl("idx.ucount", uint64_t(tile) * 4, 4);
                uint32_t c;
                std::memcpy(&c, uc.data(), 4);
                if (w == "idx.ucount") { all.insert(all.end(), uc.begin(), uc.end()); continue; }
                c = std::min(c, ucap);
                std::vector<uint8_t> e = dl(w, uint64_t(tile) * ucap * 4, uint64_t(c) * 4);
                all.insert(all.end(), e.begin(), e.end());
              }
              put(w, "valid", all);
            } else if (w == "moe.cnt") {
              put(w, "valid", dl(w, 0, uint64_t((T + 31) / 32) * 1024));
            } else if (w == "moe.estart") {
              put(w, "valid", dl(w, 0, 257 * 4));
            } else if (w == "moe.ctrl") {
              put(w, "valid", dl(w, 0, 8));
            } else if (w == "moe.items") {
              std::vector<uint8_t> c = dl("moe.ctrl", 0, 8);
              uint32_t ni;
              std::memcpy(&ni, c.data(), 4);
              put(w, "valid", dl(w, 0, uint64_t(std::min<uint32_t>(ni, 100000)) * 16));
            } else if (bytes % cap == 0) {
              const uint64_t bpt = bytes / cap;
              put(w, "rows", dl(w, 0, uint64_t(T) * bpt));
              put(w, "pad", dl(w, uint64_t(T) * bpt, uint64_t(Tp - T) * bpt));
            } else {
              put(w, "whole", dl(w, 0, bytes));
            }
          }
        };
        uint32_t from = 0;
        for (uint32_t to : cut) { pf.feed(ids, from, to); from = to; }
        pf.stage_hook = nullptr;
      };
      run(pats[0], hA, true);
      std::map<std::string, std::vector<uint64_t>> hB;
      raw_cur = &rawB;
      run(pats.size() > 1 ? pats[1] : kPatB, hB, false);
      int shown = 0;
      int pad_only = 0;
      for (const std::string& k : order)
        if (hA[k] != hB[k]) {
          if (k.size() >= 4 && k.compare(k.size() - 4, 4, "|pad") == 0) { ++pad_only; continue; }   // the rows behind the chunk's T rows: poisoned, never read as results
          if (shown < 60) {
            std::printf("differs: %s", k.c_str());
            auto ia = rawA.find(k), ib = rawB.find(k);
            if (ia != rawA.end() && ib != rawB.end() && ia->second.size() == ib->second.size()) {
              size_t nd = 0, first = SIZE_MAX;
              for (size_t i = 0; i + 4 <= ia->second.size(); i += 4)
                if (std::memcmp(&ia->second[i], &ib->second[i], 4)) { ++nd; if (first == SIZE_MAX) first = i; }
              uint32_t x, y;
              std::memcpy(&x, &ia->second[first], 4);
              std::memcpy(&y, &ib->second[first], 4);
              float fx, fy;
              std::memcpy(&fx, &x, 4);
              std::memcpy(&fy, &y, 4);
              std::printf("   [%zu of %zu words differ; first at byte %zu: %08x (%.9g) vs %08x (%.9g)]", nd, ia->second.size() / 4, first, x, fx, y, fy);
              if (nd <= 24) { std::printf(" words:"); for (size_t i = 0; i + 4 <= ia->second.size(); i += 4) if (std::memcmp(&ia->second[i], &ib->second[i], 4)) std::printf(" %zu", i / 4); }
            }
            std::printf("\n");
          }
          ++shown;
        }
      std::printf("%d (chunk, stage, buffer, part) entries differ in rows [0, T) (and %d in the padding rows) of %zu\n", shown, pad_only, order.size());
      return shown ? 1 : 0;
    }
    if (mode == "snap") {   // prefix reuse through the device snapshot (the engine's use_ckpt path): the read continues at q on top of ANOTHER request's cells
      // --cases q,m[,nA][;...]: the old request reads A[0, nA) (nA defaults to m + 200) and a snapshot is taken at q; the new request restores it and reads B = A[0, q) + other text [q, m).
      // Reference: B read without any snapshot, on cells and workspace that are zeroed first (kPatZ fills the K / V cells, pooled keys and index-key ring with zero; SeqState::reset() zeroes only the
      // small recurrent states). Patterns: the workspace poison of the new read (zero, finite, NaN, random words, none = whatever the old request left).
      // The cells of "another request" are only different when the text has more tokens than --n plus the shift of other_ids: a case on a text that is too short is an error.
      if (cutlists.empty()) fail("--cases q,m[,nA][;q,m...] required");
      int bad = 0, nrun = 0;
      for (const auto& cl : cutlists) {
        if (cl.size() < 2) fail("snap case needs q,m[,nA]");
        const uint32_t q = cl.at(0), m = cl.at(1), nA = std::min<uint32_t>(nmax, cl.size() > 2 ? cl[2] : m + 200);
        if (q >= m || m > nmax) fail("snap case %u,%u is invalid for --n %u (needs q < m <= --n)", q, m, nmax);
        size_t same = 0;
        for (uint32_t i = q; i < m; ++i) same += other_ids[i] == ids[i];
        if (same * 2 > size_t(m - q)) fail("snap case %u,%u: the text has %zu tokens, too few for --n %u: another request's text equals this one on %zu of %u tokens", q, m, text_tokens, nmax, same, m - q);
        std::vector<int32_t> idsB(ids.begin(), ids.begin() + q);
        idsB.insert(idsB.end(), other_ids.begin() + q, other_ids.begin() + m);
        Case base{"fresh", {q, m}};
        CaseRun ref = run_case(core, pf, idsB, base, kPatZ, true);
        for (uint32_t pat : pats) {
          ++nrun;
          core.reset_state();
          pf.set_poison(false);
          pf.block_hook = nullptr;
          Snapshot snap;
          if (pf.feed(ids, 0, q) != q) fail("feed stopped");
          core.seq().snapshot(snap);
          if (pf.feed(ids, q, std::max(nA, q)) != std::max(nA, q)) fail("feed stopped");
          core.seq().restore(snap);
          if (pat == kStale) pf.set_poison(false);
          else if (pat == kRandWs || pat == kRandWs2) pf.set_poison(true, kPoisonRandom);
          else pf.set_poison(true, pat);
          if (pf.feed(idsB, q, m) != m) fail("feed stopped");
          pf.set_poison(false);
          Capture c = capture(core, m);
          const Diff d = compare(ref.cap, c, strf("%08x", pat).c_str(), false);
          std::printf("%-5s snapshot at %u, old request read to %u, new prompt %u, workspace pattern %08x%s\n", d.nbuf ? "DIFF" : "ok", q, nA, m, pat, d.nbuf ? strf("  (%d buffers differ)", d.nbuf).c_str() : "");
          if (d.nbuf) { ++bad; compare(ref.cap, c, strf("%08x", pat).c_str(), true); }
          if (digest) std::printf("DIGEST snap %u %u | %08x | %016llx\n", q, m, pat, (unsigned long long)digest_of(c));
        }
      }
      if (nrun == 0) fail("no case ran");
      std::printf("\n%d of %d runs differ from the fresh read\nRESULT: %s\n", bad, nrun, bad ? "FAIL" : "ok");
      return bad ? 1 : 0;
    }

    if (mode == "draft") {   // the layout of `--draft auto`: the draft block's stages inside the chunk plan, the DFlash2 batched inject; their caches and proposals under poison
      if (dflash2_default_file().empty()) {
        std::printf("SKIP: no DFlash2 drafter file (RUE_DRAFTER / RUE_DRAFTER_DIR)\n");
        return 77;
      }
      MtpDrafterOptions mo;
      mo.verbose = false;
      MtpDrafter mtp(core, mo);
      mtp.warm();
      Dflash2DrafterOptions d2o;
      d2o.verbose = false;
      Dflash2Drafter d2(core, d2o);
      d2.warm();
      TapGather tg(core, pf);
      pf.attach_mtp(&mtp.model_ref(), &mtp.state_ref(), mtp.h_keep_address());
      std::printf("draft layout: batched inject %s (%u rows per plan), mtp attached %s\n", d2.has_batched_inject() ? "yes" : "NO", d2.batch_rows(), pf.mtp_attached() ? "yes" : "NO");
      // the drafters' own caches get the pattern too
      auto fill_alloc = [&](const vk::Allocation& a, uint32_t pat, size_t slice) {
        if (pat == kRandWs) a.arena->fill_hash(a.offset, a.size & ~size_t(3), 99u, slice);
        else if (pat == kStale || pat == kStaleWs) return;
        else if ((pat & 0xffffff00u) == kRandBase || pat == kRandWs2) {
          std::vector<uint16_t> v(a.size / 2);
          uint64_t x = 0x9e3779b97f4a7c15ull;
          for (auto& h : v) { x = x * 6364136223846793005ull + 1442695040888963407ull; h = kernels::f32_to_f16((float((x >> 40) & 0xffff) / 65536.0f - 0.5f) * 8.0f); }
          a.upload(v.data(), a.size);
        } else a.arena->fill_u32(a.offset, a.size & ~size_t(3), pat);
      };
      auto poison_drafters = [&](uint32_t pat) {
        const MtpState& st = mtp.state_ref();
        fill_alloc(st.kv_k, pat, 1024);
        fill_alloc(st.kv_v, pat, 1024);
        fill_alloc(st.pooled, pat, 256);
        fill_alloc(st.idx_raw, pat, 256);
        vk::Arena& ring = d2.drafter().ring_arena();
        vk::Allocation ra;
        ra.arena = &ring; ra.offset = 0; ra.size = ring.capacity();
        if (pat == kRandWs) ring.fill_hash(0, ring.capacity() & ~size_t(3), 5u, 1024);
        else if (pat != kStale && pat != kStaleWs && (pat & 0xffffff00u) != kRandBase && pat != kRandWs2) ring.fill_u32(0, ring.capacity() & ~size_t(3), pat);
      };
      struct DraftCap { Capture trunk; std::vector<uint16_t> k, v, pooled, ring, d2k, d2v; std::vector<float> h; std::vector<uint32_t> prop; uint32_t n = 0; };
      // What each pattern does in this mode:
      //  - the chunk plans' workspace (it holds the draft block's catch-up stages) and the staging rows behind each chunk get the pattern from the host before every chunk (prepare_run:
      //    GpuPrefill::set_poison); a random-word pattern (0x57a1e0f1, 0x57a1e0f2) gives every slice of the workspace another random word, and nothing else touches the chunk workspace
      //    (the in-queue plan fill is off while a chunk is read, because it would overwrite the random words with a constant before the first kernel runs);
      //  - the drafters' own plans, which are recorded per call (the batched inject of the DFlash2 drafter, the draft chains, the catch-up passes of the draft block), start with the in-queue
      //    plan fill of the pattern in their workspaces (PlanPoisonScope around each of those calls); the random-word patterns use the constant 0xc0a0c0a0 there;
      //  - the drafters' caches (the draft block's K / V cells, pooled keys, index-key ring, the DFlash2 ring) are filled by poison_drafters; the trunk's cells by prepare_run;
      //  - 0x57a1e000 and 0x57a1e001 poison no workspace at all (the stale state the previous read left); 0x57a1e002 zeroes the workspaces and leaves the cells stale.
      // With RUE_PLAN_POISON in the environment the in-queue fill is on for every plan of the run, the chunk plans included, whatever the pattern.
      auto run_draft = [&](const Case& cs, uint32_t pat) {
        prepare_run(core, pf, pat, true);   // reset_state + cells + the chunk workspace pattern (host side)
        plan_poison_off();                  // in-queue fill off for the chunk plans (see above)
        {
          PlanPoisonScope drafter_plans(pat);
          mtp.truncate(0);
          d2.truncate(0);
          poison_drafters(pat);
        }
        const uint32_t batch_rows = d2.has_batched_inject() ? d2.batch_rows() : 0;
        uint32_t from = 0;
        for (uint32_t to : cs.cuts) {
          {
            PlanPoisonScope drafter_plans(pat);
            pf.mtp_next_h(mtp.prefill_begin(from));
          }
          const uint32_t tap_from = to > 2048 ? to - 2048 : 0;
          pf.chunk_hook = [&, tap_from, batch_rows](uint32_t pos0, uint32_t n) {
            PlanPoisonScope drafter_plans(pat);   // the commits below record the drafters' plans; the next chunk's plan was recorded before this hook runs
            RowFeatures f;
            f.mtp_done = true;
            f.r_final = pf.final_residual_address();
            f.r_final_stride = GpuPrefill::kFinalResidualRowBytes;
            auto ids_of = [&](uint32_t a, uint32_t b) { return std::vector<uint32_t>(ids.begin() + pos0 + a, ids.begin() + pos0 + b); };
            auto commit = [&](uint32_t p0, const std::vector<uint32_t>& t, const RowFeatures& rf) { mtp.commit(p0, t, rf); d2.commit(p0, t, rf); };
            const uint32_t b0 = pos0 >= tap_from ? 0 : std::min(n, tap_from - pos0);
            if (b0 > 0) { RowFeatures fs = f; fs.taps_skipped = true; commit(pos0, ids_of(0, b0), fs); }
            if (b0 >= n) return;
            if (batch_rows && n - b0 >= batch_rows) {
              RowFeatures fb = f;
              fb.r_final = f.r_final + uint64_t(b0) * f.r_final_stride;
              fb.taps_prefill = true;
              fb.taps_row0 = b0;
              commit(pos0 + b0, ids_of(b0, n), fb);
              return;
            }
            for (uint32_t b = b0; b < n; b += TapGather::kMaxRows) {
              const uint32_t mm = std::min<uint32_t>(TapGather::kMaxRows, n - b);
              RowFeatures fb = f;
              fb.r_final = f.r_final + uint64_t(b) * f.r_final_stride;
              tg.copy(b, mm);
              fb.taps = core.tap_address(0);
              fb.taps_stride = GpuCore::kTapSlotBytes;
              commit(pos0 + b, ids_of(b, b + mm), fb);
            }
          };
          if (pf.feed(ids, from, to) != to) fail("feed stopped");
          pf.chunk_hook = nullptr;
          pf.mtp_next_h(0);
          from = to;
        }
        pf.set_poison(false);
        DraftCap c;
        c.n = from;
        c.trunk = capture(core, from);
        const MtpState& st = mtp.state_ref();
        {   // the draft block's cells as the stored words (f16: 512 words per cell; 8-bit: the 272 words of a cell's values and scales)
          const std::vector<uint8_t> kr = kv_read_raw(st.kv_k, st.kv_format().k, 0, from), vr = kv_read_raw(st.kv_v, st.kv_format().v, 0, from);
          c.k.resize(kr.size() / 2);
          c.v.resize(vr.size() / 2);
          if (!kr.empty()) std::memcpy(c.k.data(), kr.data(), kr.size());
          if (!vr.empty()) std::memcpy(c.v.data(), vr.data(), vr.size());
        }
        c.pooled.resize(size_t(from / 4) * 128);
        c.ring.resize(37 * 128);
        st.pooled.download(c.pooled.data(), c.pooled.size() * 2);
        st.idx_raw.download(c.ring.data(), c.ring.size() * 2);
        c.h.resize(8192);
        mtp.download_h_keep(c.h.data());
        std::vector<uint16_t> ring(5u << 20);
        d2.drafter().ring_arena().download(0, ring.data(), ring.size() * 2);
        const uint32_t first = from > 2048 ? from - 2048 : 0;
        for (int kv = 0; kv < 2; ++kv)
          for (uint32_t l = 0; l < 5; ++l)
            for (uint32_t pos = first; pos < from; ++pos) {
              const size_t off = size_t(kv) * 5 * (1u << 19) + size_t(l) * (1u << 19) + size_t(pos & 2047u) * 256;
              (kv ? c.d2v : c.d2k).insert((kv ? c.d2v : c.d2k).end(), ring.begin() + off, ring.begin() + off + 256);
            }
        // proposals of both drafters from the state the read left (the anchor is the next prompt token)
        SamplingParams sp;
        const uint32_t anchor = static_cast<uint32_t>(ids[std::min<size_t>(from, ids.size() - 1)]);
        auto put = [&](const Proposal& pr) {
          c.prop.push_back(static_cast<uint32_t>(pr.tokens.size()));
          for (uint32_t t : pr.tokens) c.prop.push_back(t);
          for (float x : pr.confidence) { uint32_t u; std::memcpy(&u, &x, 4); c.prop.push_back(u); }
          for (float x : pr.margin) { uint32_t u; std::memcpy(&u, &x, 4); c.prop.push_back(u); }
        };
        {
          PlanPoisonScope drafter_plans(pat);
          put(d2.propose(anchor, from, 7, sp));
          put(mtp.propose(anchor, from, 4, sp));
        }
        return c;
      };
      auto same = [&](const DraftCap& a, const DraftCap& b) {
        const Diff d = compare(a.trunk, b.trunk, "", false);
        return d.nbuf == 0 && a.k == b.k && a.v == b.v && a.pooled == b.pooled && a.ring == b.ring && a.h == b.h && a.d2k == b.d2k && a.d2v == b.d2v && a.prop == b.prop;
      };
      std::vector<Case> cases;
      if (cutlists.empty()) cases = make_cases(suite, nmax);
      else
        for (const auto& cl : cutlists) {
          if (cl.empty() || cl.back() > nmax) fail("a cut list reads %u tokens, more than --n %u", cl.empty() ? 0u : cl.back(), nmax);
          std::string nm = "cut list";
          for (uint32_t c : cl) nm += strf(" %u", c);
          cases.push_back({nm, cl});
        }
      int bad = 0, nrun = 0;
      for (const Case& cs : cases) {
        if (!only.empty() && cs.name.find(only) == std::string::npos) continue;
        ++nrun;
        std::vector<DraftCap> caps;
        for (uint32_t pt : pats) caps.push_back(run_draft(cs, pt));
        std::string cl;
        bool ok = true;
        std::vector<std::vector<size_t>> classes;
        for (size_t k = 0; k < caps.size(); ++k) {
          bool placed = false;
          for (auto& c : classes) if (same(caps[c[0]], caps[k])) { c.push_back(k); placed = true; break; }
          if (!placed) classes.push_back({k});
        }
        ok = classes.size() == 1;
        for (auto& c : classes) { cl += " {"; for (size_t k : c) cl += strf(" %08x", pats[k]); cl += " }"; }
        std::printf("%-5s %s%s\n", ok ? "ok" : "DIFF", cs.name.c_str(), ok ? "" : strf("  classes:%s", cl.c_str()).c_str());
        if (!ok) {
          ++bad;
          const DraftCap& a = caps[classes[0][0]];
          for (size_t c = 1; c < classes.size(); ++c) {
            const DraftCap& b = caps[classes[c][0]];
            compare(a.trunk, b.trunk, "trunk", true);
            auto cmpv = [&](const char* nm, const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, size_t row) {
              size_t nd = 0, first = SIZE_MAX;
              for (size_t i = 0; i < x.size(); ++i) if (x[i] != y[i]) { ++nd; if (first == SIZE_MAX) first = i / row; }
              if (nd) std::printf("    %s: %zu of %zu words differ, first row %zu\n", nm, nd, x.size(), first);
            };
            cmpv("mtp K", a.k, b.k, kv_record_bytes(mtp.state_ref().kv_format().k) / 2); cmpv("mtp V", a.v, b.v, kv_record_bytes(mtp.state_ref().kv_format().v) / 2); cmpv("mtp pooled", a.pooled, b.pooled, 128); cmpv("mtp ring", a.ring, b.ring, 128);
            cmpv("dflash2 K ring", a.d2k, b.d2k, 256); cmpv("dflash2 V ring", a.d2v, b.d2v, 256);
            if (a.h != b.h) std::printf("    mtp h_keep differs\n");
            if (a.prop != b.prop) std::printf("    proposals differ\n");
          }
        }
        if (digest) for (size_t k = 0; k < caps.size(); ++k) {
          uint64_t h = digest_of(caps[k].trunk);
          auto mix = [&](const void* p, size_t nbytes) { h ^= fnv(static_cast<const uint8_t*>(p), nbytes / 8 * 8); h *= 1099511628211ull; };
          mix(caps[k].k.data(), caps[k].k.size() * 2); mix(caps[k].v.data(), caps[k].v.size() * 2); mix(caps[k].pooled.data(), caps[k].pooled.size() * 2); mix(caps[k].ring.data(), caps[k].ring.size() * 2);
          mix(caps[k].h.data(), caps[k].h.size() * 4); mix(caps[k].d2k.data(), caps[k].d2k.size() * 2); mix(caps[k].d2v.data(), caps[k].d2v.size() * 2); mix(caps[k].prop.data(), caps[k].prop.size() * 4);
          std::printf("DIGEST %s | %08x | %016llx\n", cs.name.c_str(), pats[k], (unsigned long long)h);
        }
      }
      if (nrun == 0) fail("no case ran (%zu cases, --only '%s')", cases.size(), only.c_str());
      std::printf("\n%d of %d cases differ between the poison patterns\nRESULT: %s\n", bad, nrun, bad ? "FAIL" : "ok");
      return bad ? 1 : 0;
    }

    fail("unknown mode %s", mode.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-pfpoison: %s\n", e.what());
    return 2;
  }
}
