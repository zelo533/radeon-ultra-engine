// CPU-only tests of the engine: stage validator, workspace aliasing, n-gram hash rule, state layout, step layout, checksum.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "engine/head_fingerprint.hpp"
#include "engine/head_kappa.hpp"
#include "engine/host_step.hpp"
#include "engine/kv_cache.hpp"
#include "engine/loader.hpp"
#include "engine/manifest.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"
#include "engine/verify_seq.hpp"
#include "engine/window_verify.hpp"
#include "kernels/kernel.hpp"   // Rng

using namespace rue;
using namespace rue::engine;

static int g_fail = 0, g_checks = 0;
#define CHECK(cond)                                                              \
  do {                                                                           \
    ++g_checks;                                                                  \
    if (!(cond)) {                                                               \
      ++g_fail;                                                                  \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
    }                                                                            \
  } while (0)

namespace {

vk::PipelineDesc pd() {
  vk::PipelineDesc d;
  d.shader = "x";
  return d;
}

PlanDispatch& disp(StepPlan& p, PlanStage& s, std::vector<std::string> rd, std::vector<std::string> wr) {
  PlanDispatch& d = p.add(s, "k", pd(), 1);
  d.reads = std::move(rd);
  d.writes = std::move(wr);
  return d;
}

bool has(const std::vector<std::string>& v, const char* needle) {
  for (auto& s : v)
    if (s.find(needle) != std::string::npos) return true;
  return false;
}

void test_validator() {
  {   // a valid chain, with two independent dispatches in one stage
    StepPlan p;
    p.declare_external("w", 0x1000, 4096);
    p.declare_external("step", 0x2000, 4096);
    for (const char* n : {"a", "b", "c", "d"}) p.declare(n, 1024);
    PlanStage& s0 = p.add_stage("s0", "g", "u");
    disp(p, s0, {"w", "step"}, {"a"});
    disp(p, s0, {"w"}, {"b"});
    PlanStage& s1 = p.add_stage("s1", "g", "u");
    disp(p, s1, {"a", "b"}, {"c"});
    PlanStage& s2 = p.add_stage("s2", "g", "u2");
    disp(p, s2, {"c"}, {"c"});   // in place: legal (c has a producer)
    disp(p, s2, {"c"}, {"d"});   // reads c while another dispatch writes c in the same stage: illegal
    auto bad = p.validate();
    CHECK(bad.size() == 1);
    CHECK(has(bad, "reads 'c' which dispatch 0 writes in the same stage"));
  }
  {   // two writers of one buffer in a stage
    StepPlan p;
    p.declare("a", 16);
    PlanStage& s0 = p.add_stage("s0", "g", "u");
    disp(p, s0, {}, {"a"});
    disp(p, s0, {}, {"a"});
    CHECK(has(p.validate(), "written by dispatches 0 and 1"));
  }
  {   // read without producer, undeclared buffer, duplicate stage name, bad patch
    StepPlan p;
    p.declare("a", 16);
    p.declare("b", 16);
    PlanStage& s0 = p.add_stage("s0", "g", "u");
    disp(p, s0, {"a"}, {"b"});
    PlanStage& s1 = p.add_stage("s0", "g", "u");
    disp(p, s1, {"nope"}, {"b"});
    PlanDispatch& d = disp(p, s1, {}, {"b"});
    d.size(8);
    d.addr(4, "a");
    auto bad = p.validate();
    CHECK(has(bad, "reads 'a' which no earlier stage produces"));
    CHECK(has(bad, "'nope' is not declared"));
    CHECK(has(bad, "name used twice"));
    CHECK(has(bad, "does not fit the 8-byte payload"));
  }
  {   // in-place read of a buffer nobody produced
    StepPlan p;
    p.declare("a", 16);
    PlanStage& s0 = p.add_stage("s0", "g", "u");
    disp(p, s0, {"a"}, {"a"});
    CHECK(has(p.validate(), "no earlier stage produces"));
  }
}

void test_workspace() {
  const uint64_t MiB = 1 << 20;
  {   // a chain: each buffer lives two stages -> two buffers alive at once
    StepPlan p;
    const int n = 12;
    for (int i = 0; i < n; ++i) p.declare("t" + std::to_string(i), MiB);
    p.declare_external("w", 0x1000, 16);
    for (int i = 0; i < n; ++i) {
      PlanStage& s = p.add_stage("s" + std::to_string(i), "g", "u");
      disp(p, s, i ? std::vector<std::string>{"t" + std::to_string(i - 1)} : std::vector<std::string>{"w"}, {"t" + std::to_string(i)});
    }
    CHECK(p.validate().empty());
    WorkspaceLayout prod = layout_workspace(p, false), par = layout_workspace(p, true);
    CHECK(prod.total == 2 * MiB);
    CHECK(par.total == uint64_t(n) * MiB);
    CHECK(prod.sum == par.sum && prod.sum == uint64_t(n) * MiB);
  }
  // random plans: no two buffers with intersecting lifetimes may intersect in memory; parity never aliases
  kernels::Rng rng(7);
  for (int trial = 0; trial < 200; ++trial) {
    StepPlan p;
    const int nb = 5 + static_cast<int>(rng.below(40)), ns = 4 + static_cast<int>(rng.below(30));
    for (int i = 0; i < nb; ++i) p.declare("b" + std::to_string(i), 256 * (1 + rng.below(40)));
    std::vector<int> made;
    for (int s = 0; s < ns; ++s) {
      PlanStage& st = p.add_stage("s" + std::to_string(s), "g", "u");
      PlanDispatch& d = p.add(st, "k", pd(), 1);
      int w = static_cast<int>(rng.below(nb));
      d.writes.push_back("b" + std::to_string(w));
      if (!made.empty()) d.reads.push_back("b" + std::to_string(made[rng.below(static_cast<uint32_t>(made.size()))]));
      made.push_back(w);
    }
    auto lives = p.lifetimes();
    for (bool parity : {false, true}) {
      WorkspaceLayout l = layout_workspace(p, parity);
      std::vector<std::string> names;
      for (auto& kv : l.where) names.push_back(kv.first);
      for (size_t i = 0; i < names.size(); ++i)
        for (size_t j = i + 1; j < names.size(); ++j) {
          auto a = l.where[names[i]], b = l.where[names[j]];
          bool mem = a.first < b.first + b.second && b.first < a.first + a.second;
          auto la = lives[names[i]], lb = lives[names[j]];
          bool live = !(la.last < lb.first || lb.last < la.first);
          if (parity) CHECK(!mem);
          else CHECK(!(mem && live));
        }
      if (!parity) CHECK(l.total <= l.sum);
    }
  }
}

// An independent transcription of MODEL.md 4.5 for the hash (written from the document, not from hasher code).
void ref_rows(const std::array<uint64_t, 3>& m, const std::array<uint64_t, 16>& vocab, const std::array<uint64_t, 16>& off, uint32_t eos, const std::vector<uint32_t>& t,
              size_t i, int32_t out[16]) {
  uint32_t ctx[3];
  ctx[0] = t[i];
  bool cut = false;
  for (int s = 1; s <= 2; ++s) {
    bool none = i < static_cast<size_t>(s);
    uint32_t p = none ? 0 : t[i - static_cast<size_t>(s)];
    cut = cut || none || p == eos;
    ctx[s] = cut ? eos : p;
  }
  for (int n = 2; n <= 3; ++n) {
    unsigned __int128 dummy = 0;
    (void)dummy;
    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * m[0];
    for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * m[static_cast<size_t>(j)];
    for (int g = 0; g < 8; ++g) {
      size_t h = static_cast<size_t>((n - 2) * 8 + g);
      out[h] = static_cast<int32_t>(mixed % vocab[h] + off[h]);
    }
  }
}

void test_hash() {
  std::array<uint64_t, 3> m = {23703573157769ull, 20109073645365ull, 8052911324071ull};
  std::array<uint64_t, 16> vocab = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
  std::array<uint64_t, 16> off{};
  for (size_t i = 1; i < 16; ++i) off[i] = off[i - 1] + vocab[i - 1];
  CHECK(off[2] == 20000098 && off[15] == 150002747);   // the table in MODEL.md section 1
  const uint32_t eos = 248044;
  NgramHasher h(m, vocab, off, eos);
  kernels::Rng rng(11);
  for (int trial = 0; trial < 2000; ++trial) {
    std::vector<uint32_t> t(6);
    for (auto& x : t) x = rng.below(4) == 0 ? eos : rng.below(248320);
    for (size_t i = 0; i < t.size(); ++i) {
      int32_t a[16], b[16];
      h.rows_at(t.data(), i, a);
      ref_rows(m, vocab, off, eos, t, i, b);
      CHECK(std::memcmp(a, b, sizeof a) == 0);
      for (int k = 0; k < 16; ++k) CHECK(a[k] >= static_cast<int64_t>(off[static_cast<size_t>(k)]) && a[k] < static_cast<int64_t>(off[static_cast<size_t>(k)] + vocab[static_cast<size_t>(k)]));
    }
  }
  // EOS semantics: older tokens are replaced by EOS from the first EOS (or the start) on; the EOS token itself stays ctx[0].
  int32_t a[16], b[16];
  std::vector<uint32_t> s1 = {5, eos, 7, 8};
  std::vector<uint32_t> s2 = {99, eos, 7, 8};
  h.rows_at(s1.data(), 3, a);
  h.rows_at(s2.data(), 3, b);
  CHECK(std::memcmp(a, b, sizeof a) == 0);   // t[1] = EOS hides t[0]: position 3 sees (8, 7, EOS-instead-of-EOS)
  std::vector<uint32_t> s3 = {5, 6, 7, 8};
  h.rows_at(s3.data(), 3, b);
  CHECK(std::memcmp(a, b, sizeof a) != 0);
  // the token itself: EOS as t0 keeps its own id
  std::vector<uint32_t> s4 = {5, eos};
  h.rows_at(s4.data(), 1, a);
  int32_t c[16];
  h.rows(eos, 5, NgramHasher::kNone, c);
  CHECK(std::memcmp(a, c, sizeof a) == 0);
  // start of sequence: position 0 behaves like (t0, EOS, EOS)
  h.rows(100, NgramHasher::kNone, NgramHasher::kNone, a);
  h.rows(100, eos, eos, b);
  CHECK(std::memcmp(a, b, sizeof a) == 0);
}

void test_layouts() {
  SmallLayout l = small_layout();
  CHECK(l.gdn_state_bytes == 62914560);                 // 30 x 32 x 128 x 128 f32 (MODEL.md 3)
  CHECK(l.gdn_conv_bytes == 30ull * 36 * 8192 * 4);     // ring length = 3 history + 33
  CHECK(l.ple_conv_bytes == 42ull * 8192 * 4);          // 9 + 33
  CHECK(l.idx_raw_bytes == 10ull * 37 * 128 * 2);       // 4 + 33, f16
  CHECK(l.penalty_bytes == 248320ull * 2);
  CHECK(l.gdn_state % 256 == 0 && l.gdn_conv % 256 == 0 && l.ple_conv % 256 == 0 && l.idx_raw % 256 == 0 && l.penalty % 256 == 0);
  CHECK(l.total > l.penalty + l.penalty_bytes - 256);
  CHECK(dims::gdn_conv_ring == 36 && dims::ple_conv_ring == 42 && dims::idx_ring == 37);
  CHECK(step::kEmb + step::kEmbBytes == step::kPleRows);
  CHECK(step::kPleRows + step::kPleRowCount * step::kPleRowBytes == 0x1900);   // end of DESIGN 8.2 input
  CHECK(step::kRowStride >= 0x1900 && step::kRowStride % 256 == 0);
  StepLayout sl;
  CHECK(size_t(sl.max_rows) * step::kRowStride + step::kHeaderBytes <= sl.slot_bytes);   // 32 rows fit a slot
  CHECK(sizeof(ResultRow) == 288);
}

void test_split_groups() {
  auto g = StepSubmitter::split_groups({300, 300, 300, 300, 300, 300, 300}, 900);
  CHECK((g == std::vector<uint32_t>{3, 3, 1}));
  g = StepSubmitter::split_groups({2000, 100, 100}, 900);   // a single oversized command buffer stays alone
  CHECK((g == std::vector<uint32_t>{1, 2}));
  CHECK(StepSubmitter::split_groups({}, 900).empty());
  g = StepSubmitter::split_groups({100, 100, 100}, 1e9);
  CHECK((g == std::vector<uint32_t>{3}));
  // the count is the greedy minimum for the limit, the groups are evened out (largest group never above the limit, never above the greedy one)
  uint64_t x = 12345;
  for (int rep = 0; rep < 300; ++rep) {
    std::vector<double> v(1 + (rep % 60));
    for (double& t : v) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      t = 20.0 + static_cast<double>((x >> 33) % 250);
    }
    const double limit = 400.0 + 10.0 * (rep % 50);
    auto even = StepSubmitter::split_groups(v, limit);
    std::vector<uint32_t> greedy;
    double acc = 0;
    uint32_t n = 0;
    double gmax = 0;
    for (double t : v) {
      if (n && acc + t > limit) {
        greedy.push_back(n);
        gmax = std::max(gmax, acc);
        n = 0;
        acc = 0;
      }
      acc += t;
      ++n;
    }
    greedy.push_back(n);
    gmax = std::max(gmax, acc);
    CHECK(even.size() == greedy.size());
    size_t at = 0;
    double emax = 0;
    for (uint32_t c : even) {
      double sum = 0;
      for (uint32_t i = 0; i < c; ++i) sum += v[at++];
      emax = std::max(emax, sum);
    }
    CHECK(at == v.size());
    CHECK(emax <= gmax + 1e-6);
  }
}

void test_names() {
  int l;
  std::string r;
  split_tensor_name("blk.12.ffn_gate_exps.weight", &l, &r);
  CHECK(l == 12 && r == "ffn_gate_exps.weight");
  split_tensor_name("blk.0.indexer.q_proj.weight", &l, &r);
  CHECK(l == 0 && r == "indexer.q_proj.weight");
  split_tensor_name("output.weight", &l, &r);
  CHECK(l == -1 && r == "output.weight");
  split_tensor_name("blk.3.ssm_a", &l, &r);
  CHECK(l == 3 && r == "ssm_a");
}

void test_checksum() {
  std::vector<uint8_t> v(1000);
  kernels::Rng rng(3);
  rng.fill(v.data(), v.size());
  uint64_t base = checksum64(v.data(), v.size());
  CHECK(base == checksum64(v.data(), v.size()));
  for (size_t i : {0ul, 31ul, 32ul, 500ul, 999ul}) {
    v[i] ^= 1;
    CHECK(checksum64(v.data(), v.size()) != base);
    v[i] ^= 1;
  }
  CHECK(checksum64(v.data(), 999) != base);
}

// The fingerprint of the output matrix and the decision of the two-stage head's bound table (head_fingerprint.hpp): the table is used only for
// the file it was made for; any other matrix (or another size) gets the exact full head.
void test_head_table() {
  const uint32_t rows = 5000, rb = 1680;   // 3 blocks of kHeadFpChunkRows rows, the last one partial
  std::vector<uint8_t> m(size_t(rows) * rb);
  kernels::Rng rng(11);
  rng.fill(m.data(), m.size());
  const uint64_t fp = head_fingerprint(m.data(), rows, rb);
  CHECK(fp == head_fingerprint(m.data(), rows, rb));
  // the multi-threaded loop of build_head_store fills the block hashes in any order: the combination must only depend on the block index
  std::vector<uint64_t> chunk(3);
  for (int i : {2, 0, 1}) {
    const uint32_t r0 = uint32_t(i) * kHeadFpChunkRows, n = std::min(kHeadFpChunkRows, rows - r0);
    chunk[size_t(i)] = checksum64(m.data() + size_t(r0) * rb, size_t(n) * rb);
  }
  CHECK(head_fingerprint_combine(chunk, rows, rb) == fp);
  std::swap(chunk[0], chunk[1]);
  CHECK(head_fingerprint_combine(chunk, rows, rb) != fp);
  for (size_t at : {size_t(0), size_t(rows) * rb / 2, size_t(rows) * rb - 1}) {   // one flipped bit anywhere changes it
    m[at] ^= 0x10;
    CHECK(head_fingerprint(m.data(), rows, rb) != fp);
    m[at] ^= 0x10;
  }
  CHECK(head_fingerprint(m.data(), rows, rb) == fp);
  CHECK(head_fingerprint(m.data(), rows - 1, rb) != fp);   // another number of rows
  // the decision
  HeadTableDecision same = decide_head_table(kHeadKappaFingerprint, kHeadKappaFingerprint, 243, kHeadKappaCount);
  CHECK(same.two_stage && same.message.empty());
  HeadTableDecision other = decide_head_table(kHeadKappaFingerprint ^ 1, kHeadKappaFingerprint, 243, kHeadKappaCount);
  CHECK(!other.two_stage && other.message.find("tools/headstudy") != std::string::npos && other.message.find("full head") != std::string::npos);
  HeadTableDecision size = decide_head_table(kHeadKappaFingerprint, kHeadKappaFingerprint, 250, kHeadKappaCount);
  CHECK(!size.two_stage && size.message.find("250") != std::string::npos);
  CHECK(kHeadKappaFingerprint != 0 && kHeadKappaCount == 243);   // the table shipped in the tree belongs to a real file
}

// which sampling forms the window serves: the decision must be the one the plain loop makes (verify_seq.cpp choose_head): temperature <= 0 is greedy whatever else is set
void test_window_sampling() {
  SamplingParams g;   // greedy
  CHECK(window_supports(g));
  SamplingParams gp = g;   // greedy with the server's non-thinking defaults: penalties are ignored by the plain loop, so the window serves it
  gp.presence_penalty = 1.5f; gp.top_k = 20; gp.top_p = 0.8f;
  CHECK(window_supports(gp));
  SamplingParams t;   // keyed sampling over the whole vocabulary
  t.temperature = 1.0f; t.top_k = 0; t.top_p = 1.0f; t.seed = 7;
  CHECK(window_supports(t));
  SamplingParams t1 = t; t1.top_k = 1; t1.presence_penalty = 0.0f;
  CHECK(window_supports(t1));
  SamplingParams k20 = t; k20.top_k = 20;   // the K-list head: top-k <= 32, top-p of the kept entries, penalties (<= 25 entries with penalties)
  CHECK(window_supports(k20));
  SamplingParams k32 = t; k32.top_k = 32; k32.top_p = 0.95f;
  CHECK(window_supports(k32));
  SamplingParams k33 = t; k33.top_k = 33;
  CHECK(!window_supports(k33));
  SamplingParams tp = t; tp.top_p = 0.9f;   // top-p without top-k: not served (plain loop)
  CHECK(!window_supports(tp));
  SamplingParams pen = t; pen.presence_penalty = 1.5f;   // penalties without top-k: not served
  CHECK(!window_supports(pen));
  SamplingParams def = t; def.top_k = 20; def.top_p = 0.8f; def.temperature = 0.7f; def.presence_penalty = 1.5f;   // the server's non-thinking defaults
  CHECK(window_supports(def));
  SamplingParams def26 = def; def26.top_k = 26;
  CHECK(!window_supports(def26));
  SamplingParams rep = t; rep.top_k = 20; rep.repetition_penalty = 1.1f;
  CHECK(window_supports(rep));
  SamplingParams rep0 = rep; rep0.repetition_penalty = 0.0f;
  CHECK(!window_supports(rep0));
  CHECK(window_sampling(k20).klist && window_sampling(k20).top_k == 20 && !window_sampling(k20).noise);
  CHECK(window_sampling(def).klist && window_sampling(def).pres == 1.5f && window_sampling(def).temperature == 0.7f);
  // the sequential verifier's choice agrees where both serve
  for (const SamplingParams* s : {&g, &gp, &t, &t1, &k20, &k32, &def, &rep}) CHECK(SequentialVerifier::supports(*s) == window_supports(*s));
  for (const SamplingParams* s : {&k33, &tp, &pen, &def26, &rep0}) CHECK(SequentialVerifier::supports(*s) == window_supports(*s));
  CHECK(window_sampling(t).noise && window_sampling(t).temperature == 1.0f && !window_sampling(g).noise && !window_sampling(t1).noise);
}

void test_widths_by_use() {
  std::array<double, kMaxCols + 1> use{};
  std::array<uint32_t, kMaxCols> out{};
  CHECK(widths_by_use(use, 8, out) == 8 && out[0] == 1 && out[7] == 8);
  use[16] = 3.0; use[8] = 2.0; use[11] = 2.0;
  CHECK(widths_by_use(use, kMaxCols, out) == kMaxCols && out[0] == 16 && out[1] == 8 && out[2] == 11 && out[3] == 1 && out[15] == 15);
  CHECK(widths_by_use(use, 8, out) == 8 && out[0] == 8 && out[1] == 1 && out[7] == 7);   // a cap below the widest used width
  CHECK(widths_by_use(use, 99, out) == kMaxCols);
}

}  // namespace

// the 8-bit attention cache: format choice and limits, layout invariants, the CPU twin of the quantiser (kernels/support/kv_q8.hpp)
static void test_kv8() {
  namespace kv8 = kernels::kv8;
  // choice of the format and the limits of the contexts
  CHECK(parse_kv_format("f16") == KvFmt{} && parse_kv_format("q8") == (KvFmt{kernels::kvf::Q8, kernels::kvf::Q8, true}) && parse_kv_format("q8-norot") == (KvFmt{kernels::kvf::Q8, kernels::kvf::Q8, false}));
  CHECK(parse_kv_format("q8q4") == (KvFmt{kernels::kvf::Q8, kernels::kvf::Q4, true}) && parse_kv_format("nvfp4") == (KvFmt{kernels::kvf::NVFP4, kernels::kvf::NVFP4, true}));
  CHECK(parse_kv_format("f16-rot") == (KvFmt{kernels::kvf::F16, kernels::kvf::F16, true}) && kv_format_name(parse_kv_format("nvfp4-norot")) == "nvfp4-norot" && kv_format_name(parse_kv_format("q8q4")) == "q8q4");
  bool threw = false;
  try { parse_kv_format("f32"); } catch (const std::exception&) { threw = true; }
  CHECK(threw);
  if (std::getenv("RUE_KV") == nullptr || std::string(std::getenv("RUE_KV")).empty()) CHECK(parse_kv_format("auto") == KvFmt{} && parse_kv_format("") == KvFmt{});
  auto refused = [](uint32_t cells) { try { kv_check_cells(cells); } catch (const std::exception&) { return true; } return false; };
  CHECK(!refused(65536) && !refused(131072) && refused(131076) && !refused(4));
  CHECK(idx_select_ept(16384) == 16 && idx_select_ept(16385) == 32 && idx_select_ept(32768) == 32);
  // sizes: a block of 4 cells is 2,176 bytes (53.1 % of the f16 block of 4,096); 131,072 cells = 1,360 MiB for K and V of 10 layers
  CHECK(kv_layer_bytes(kernels::kvf::F16, 65536) == 65536ull * 1024 && kv_layer_bytes(kernels::kvf::Q8, 131072) == 32768ull * 2176 && kv_layer_bytes(kernels::kvf::Q8, 4) == 2176);
  CHECK(2 * 10 * kv_layer_bytes(kernels::kvf::Q8, 131072) == 1360ull << 20);
  CHECK(kv_layer_bytes(kernels::kvf::Q4, 131072) == 32768ull * 1152 && kv_layer_bytes(kernels::kvf::NVFP4, 4) == 1152 && kv_layer_bytes(kernels::kvf::F16, 131072) == 128ull << 20);
  // layout: every (cell, head) has 256 value bytes and 16 scale bytes inside its block, no two overlap, together they fill the block
  std::vector<int> owner(kv8::kBlockBytes, 0);
  bool inside = true;
  for (uint32_t c = 0; c < 4; ++c)
    for (uint32_t h = 0; h < 2; ++h) {
      const uint64_t v = kv8::value_offset(c, h), s = kv8::scale_offset(c, h);
      inside = inside && v + 256 <= kv8::kScaleOff && s >= kv8::kScaleOff && s + 16 <= kv8::kBlockBytes;
      for (uint32_t i = 0; i < 256; ++i) owner[v + i]++;
      for (uint32_t i = 0; i < 16; ++i) owner[s + i]++;
    }
  CHECK(inside && std::all_of(owner.begin(), owner.end(), [](int o) { return o == 1; }));
  CHECK(kv8::value_offset(4, 0) == kv8::kBlockBytes && kv8::scale_offset(7, 1) == 1 * kv8::kBlockBytes + kv8::kScaleOff + 7 * 16);
  // quantiser: the scale is f16(amax / 127) (one multiply by f32(1/127)), q within half a step of x, |q| <= 127, a zero group stays zero, equal inputs give equal words
  kernels::Rng rng(7);
  int bad_err = 0, bad_range = 0, bad_scale = 0;
  for (int t = 0; t < 2000; ++t) {
    float x[32];
    int8_t q[32];
    const double sc = std::pow(10.0, rng.uniform(-6, 4));
    for (float& v : x) v = static_cast<float>(rng.normal() * sc);
    if (t % 7 == 0) x[rng.below(32)] *= 40.f;
    const uint16_t sb = kv8::quant_group(x, q);
    const float d = kernels::f16_to_f32(sb);
    float amax = 0;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    if (std::fabs(d - amax / 127.f) > amax / 127.f * 1.0e-3f + 4e-8f) ++bad_scale;
    for (int i = 0; i < 32; ++i) {
      if (q[i] < -127 || q[i] > 127) ++bad_range;
      // half a step, plus (only where the scale is a subnormal f16 and rounded down, amax / d > 127) the clamp at 127
      if (d > 0 && std::fabs(x[i] - kv8::dequant_f32(q[i], sb)) > (0.5f * d + std::max(0.f, amax - 127.f * d)) * 1.001f + 1e-7f * std::fabs(x[i])) ++bad_err;
    }
  }
  if (bad_err || bad_range || bad_scale) std::fprintf(stderr, "kv8 quantiser: %d values off by more than half a step, %d out of range, %d scales off\n", bad_err, bad_range, bad_scale);
  CHECK(bad_err == 0 && bad_range == 0 && bad_scale == 0);
  float zeros[32] = {};
  int8_t qz[32];
  CHECK(kv8::quant_group(zeros, qz) == 0 && std::all_of(qz, qz + 32, [](int8_t v) { return v == 0; }));
  // a whole cell through the layout and back: the dequantised f16 words are what dequant_f16 gives, and the neighbours are untouched
  std::vector<uint8_t> blk(kv8::kBlockBytes, 0xCD);
  float cell[256];
  for (float& v : cell) v = static_cast<float>(rng.normal());
  kv8::store_cell_head(blk.data(), 2, 1, cell);
  uint16_t back[256];
  kv8::load_cell_head_f16(blk.data(), 2, 1, back);
  bool close = true;
  for (int i = 0; i < 256; ++i) close = close && std::fabs(kernels::f16_to_f32(back[i]) - cell[i]) < 0.02;
  CHECK(close);
  CHECK(kv8::value_offset(2, 0) + 256 <= kv8::kScaleOff && blk[kv8::value_offset(2, 0)] == 0xCD && blk[kv8::scale_offset(3, 1)] == 0xCD);
}


// the compressed attention caches (kernels/support/kv_fmt.hpp): rotation, quantisers, layouts
static void test_kvf() {
  namespace kvf = kernels::kvf;
  // the rotation is the Sylvester Hadamard matrix H (entries (-1)^popcount(i & j) / sqrt(n)), orthonormal and its own inverse
  kernels::Rng rng(0x4b56);
  for (uint32_t n : {64u, 256u}) {
    float x[256], y[256];
    for (uint32_t i = 0; i < n; ++i) x[i] = static_cast<float>(rng.normal() * 3.0);
    std::copy(x, x + n, y);
    kvf::wht(y, n);
    double worst = 0, e0 = 0, e1 = 0;
    for (uint32_t i = 0; i < n; ++i) {
      double a = 0;
      for (uint32_t j = 0; j < n; ++j) a += ((__builtin_popcount(i & j) & 1) ? -1.0 : 1.0) * x[j];
      a /= std::sqrt(double(n));
      worst = std::max(worst, std::fabs(a - y[i]));
      e0 += double(x[i]) * x[i];
      e1 += double(y[i]) * y[i];
    }
    CHECK(worst < 2e-5);
    CHECK(std::fabs(e0 - e1) < 1e-4 * e0);
    kvf::wht(y, n);
    double back = 0;
    for (uint32_t i = 0; i < n; ++i) back = std::max(back, std::fabs(double(y[i]) - x[i]));
    CHECK(back < 2e-5);
  }
  // layouts: every (cell, head) has its value bytes and 16 scale bytes inside its block, no two overlap, together they fill the block
  for (kvf::Fmt f : {kvf::Q8, kvf::Q4, kvf::NVFP4}) {
    std::vector<int> owner(kvf::block_bytes(f), 0);
    bool inside = true;
    for (uint32_t c = 0; c < 4; ++c)
      for (uint32_t h = 0; h < 2; ++h) {
        const uint64_t v = kvf::value_offset(f, c, h), sc = kvf::scale_offset(f, c, h);
        inside = inside && v + kvf::value_bytes(f) <= kvf::scale_off(f) && sc >= kvf::scale_off(f) && sc + 16 <= kvf::block_bytes(f);
        for (uint64_t b = v; b < v + kvf::value_bytes(f) && b < owner.size(); ++b) ++owner[b];
        for (uint64_t b = sc; b < sc + 16 && b < owner.size(); ++b) ++owner[b];
      }
    CHECK(inside && std::all_of(owner.begin(), owner.end(), [](int o) { return o == 1; }));
    CHECK(kvf::value_offset(f, 4, 0) == kvf::block_bytes(f) && kvf::layer_bytes(f, 131072) == 32768ull * kvf::block_bytes(f));
  }
  // UE4M3: every byte decodes and encodes back to itself (the decoded value is half of the real one: the encoder takes the real one)
  bool ue_ok = true;
  for (uint32_t b = 1; b < 0x78; ++b) ue_ok = ue_ok &&   // (bytes 0x78 .. 0x7E: the encoder's ceiling is 0x7E for everything from 2^8)
     kvf::f32_to_ue4m3(2.0f * kvf::ue4m3_to_f32(static_cast<uint8_t>(b))) == b;
  CHECK(ue_ok && kvf::f32_to_ue4m3(0.f) == 0 && kvf::f32_to_ue4m3(1e9f) == 0x7E && kvf::ue4m3_to_f32(0) == 0.f);
  // q4: the largest value (with its sign) is code 0 (-8 * d with d = max / -8) and every value is within half a step
  bool q4_ok = true, fp4_ok = true;
  for (int t = 0; t < 200; ++t) {
    float x[32];
    const double sc = t % 5 == 0 ? 1000.0 : t % 7 == 0 ? 0.05 : 1.0;
    for (int i = 0; i < 32; ++i) x[i] = static_cast<float>(rng.normal() * sc);
    uint8_t n[32];
    const uint16_t sb = kvf::quant_group_q4(x, n);
    const float d = kernels::f16_to_f32(sb);
    float amax = 0, mx = 0;
    for (int i = 0; i < 32; ++i) if (amax < std::fabs(x[i])) { amax = std::fabs(x[i]); mx = x[i]; }
    int im = 0;
    for (int i = 0; i < 32; ++i) if (std::fabs(x[i]) == amax) { im = i; break; }
    q4_ok = q4_ok && n[im] == 0 && std::fabs(d * -8.0f - mx) <= std::fabs(mx) * 1e-3f;
    // half a step; a value of the sign opposite to the extreme can sit at +8 and is clamped to +7 (one step)
    for (int i = 0; i < 32; ++i) q4_ok = q4_ok && n[i] <= 15 && std::fabs(x[i] - float(int(n[i]) - 8) * d) <= 1.0f * std::fabs(d) * 1.002f + 1e-7f * std::fabs(x[i]);
    float xf[16];
    for (int i = 0; i < 16; ++i) xf[i] = x[i];
    uint8_t nf[16];
    const uint8_t ue = kvf::quant_group_nvfp4(xf, nf);
    const float raw = 2.0f * kvf::ue4m3_to_f32(ue);   // the real scale
    for (int i = 0; i < 16; ++i) {
      const float v = float(kvf::kE2M1x2[nf[i]]) * 0.5f * raw;
      fp4_ok = fp4_ok && nf[i] <= 15 && std::fabs(xf[i] - v) <= raw * 1.001f + 1e-7f * std::fabs(xf[i]) + 1e-12f;
    }
  }
  CHECK(q4_ok);
  CHECK(fp4_ok);
  // store / read back through a block: the dequantised values are within the format's error of the input, in the cell and head asked for; the neighbours keep their poison
  for (kvf::Fmt f : {kvf::Q8, kvf::Q4, kvf::NVFP4}) {
    std::vector<uint8_t> blk(kvf::block_bytes(f), 0xCD);
    float cell[256];
    for (int i = 0; i < 256; ++i) cell[i] = static_cast<float>(rng.normal() * 2.0);
    kvf::store_cell_head(f, blk.data(), 2, 1, cell);
    double num = 0, den = 0;
    for (uint32_t i = 0; i < 256; ++i) { const double v = kvf::dequant_f32(f, blk.data(), 2, 1, i); num += (v - cell[i]) * (v - cell[i]); den += double(cell[i]) * cell[i]; }
    CHECK(std::sqrt(num / den) < (f == kvf::Q8 ? 0.01 : f == kvf::Q4 ? 0.12 : 0.15));
    CHECK(blk[kvf::value_offset(f, 2, 0)] == 0xCD && blk[kvf::scale_offset(f, 3, 1)] == 0xCD);
  }
}

int main() {
  test_widths_by_use();
  test_window_sampling();
  test_validator();
  test_workspace();
  test_hash();
  test_layouts();
  test_names();
  test_split_groups();
  test_checksum();
  test_head_table();
  test_kv8();
  test_kvf();
  std::printf("engine unit test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
