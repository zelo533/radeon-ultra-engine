// Model tests of the engine (label model; CPU only; skips with exit code 77 when RUE_MODEL / RUE_NGRAM / RUE_ORACLE are unset):
//   * the manifest and arena plan of the real weights file (counts, bytes, no straddling, experts of a layer together);
//   * the n-gram hash against the i32 row ids of the llama.cpp oracle (leaf_1 of every position of acts/short24 and the last two
//     positions of acts/long2100), the gathered rows against node_0 and the embedding row against model.input_embed;
//   * host time per token of hash + gather + embedding copy, with and without the pre-fault of the n-gram file.
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <cmath>
#include <map>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

#include "engine/host_step.hpp"
#include "engine/loader.hpp"
#include "engine/manifest.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/quant.hpp"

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

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  std::vector<uint32_t> v;
  for (size_t i = 0; i < s.size();) {
    if (s[i] >= '0' && s[i] <= '9') {
      uint64_t x = 0;
      while (i < s.size() && s[i] >= '0' && s[i] <= '9') x = x * 10 + static_cast<uint64_t>(s[i++] - '0');
      v.push_back(static_cast<uint32_t>(x));
    } else {
      ++i;
    }
  }
  return v;
}

struct Stat { double sum = 0, mn = 0, mx = 0; bool have = false; };

// sum / min / max of leaf_1 of every position, straight from index.tsv (columns: pos name op shape dtype file sum min max ...)
std::map<int, Stat> read_leaf_stats(const std::string& index_tsv) {
  std::map<int, Stat> out;
  std::ifstream f(index_tsv);
  std::string line;
  while (std::getline(f, line)) {
    std::vector<std::string> c;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, '\t')) c.push_back(x);
    if (c.size() < 9 || c[1] != "leaf_1" || c[4] != "i32") continue;
    Stat s;
    s.sum = std::atof(c[6].c_str());
    s.mn = std::atof(c[7].c_str());
    s.mx = std::atof(c[8].c_str());
    s.have = true;
    out[std::atoi(c[0].c_str())] = s;
  }
  return out;
}

void test_manifest(const gguf::File& m) {
  Manifest mf = build_manifest(m);
  CHECK(mf.missing.empty());
  CHECK(mf.unexpected.empty());
  CHECK(mf.gdn_layers == 30 && mf.attn_layers == 10);
  CHECK(mf.device_tensors == 880);
  uint64_t all = 0;
  for (const gguf::Tensor& t : m.tensors()) all += t.nbytes;
  CHECK(all == mf.device_bytes + mf.host_bytes + mf.skipped_bytes);
  CHECK(mf.host_bytes == 1017118720);                       // token_embd.weight only
  const double gib = static_cast<double>(mf.device_bytes) / 1073741824.0;
  CHECK(gib > 14.72 && gib < 14.75);                        // DESIGN 2: 14.73 GiB of GPU weights
  ManifestOptions with_mtp;
  with_mtp.include_mtp = true;
  Manifest mm = build_manifest(m, with_mtp);
  CHECK(mm.missing.empty() && mm.skipped_bytes == 0 && mm.device_bytes == mf.device_bytes + mf.skipped_bytes);

  ModelPlan plan = plan_model(m);
  CHECK(plan.arenas.size() == 8);
  uint64_t sum = 0;
  std::vector<int> arena_of_layer_exps(41, -1);
  for (size_t a = 0; a < plan.arenas.size(); ++a) {
    const ArenaPlan& ap = plan.arenas[a];
    CHECK(ap.used <= kArenaBytes);
    uint64_t end = 0;
    for (const PlacedTensor& pt : ap.tensors) {
      CHECK(pt.offset % kTensorAlign == 0 && pt.offset >= end);   // aligned, in order, no overlap
      end = pt.offset + pt.bytes;
      CHECK(end <= ap.used);                                      // never straddles the arena
      sum += pt.bytes;
      const ManifestEntry& e = plan.manifest.entries[pt.entry];
      if (e.expert) {
        int& al = arena_of_layer_exps[static_cast<size_t>(e.layer)];
        if (al < 0) al = static_cast<int>(a);
        CHECK(al == static_cast<int>(a));
      }
    }
  }
  CHECK(sum == mf.device_bytes && plan.payload_bytes == sum);
  std::printf("manifest: %d device tensors, %.3f GiB, %zu arenas (%.1f..%.1f MiB)\n", mf.device_tensors, gib, plan.arenas.size(),
              std::min_element(plan.arenas.begin(), plan.arenas.end(), [](auto& a, auto& b) { return a.used < b.used; })->used / 1048576.0,
              std::max_element(plan.arenas.begin(), plan.arenas.end(), [](auto& a, auto& b) { return a.used < b.used; })->used / 1048576.0);
}

// Weights that do not fit the card: the routed experts of chosen layers go to host arenas (PlanOptions::host), everything else is placed as before.
void test_host_plan(const gguf::File& m) {
  ModelPlan base = plan_model(m);
  PlanOptions po;
  po.host = [](const ManifestEntry& e) { return e.expert && e.layer >= 30 && e.layer < 40; };
  ModelPlan hp = plan_model(m, {}, po);
  CHECK(hp.host_bytes > 0 && hp.total_bytes + hp.host_bytes >= base.total_bytes && hp.total_bytes < base.total_bytes);
  CHECK(hp.payload_bytes == base.payload_bytes);
  uint64_t host_payload = 0;
  size_t host_tensors = 0;
  for (const ArenaPlan& ap : hp.arenas) {
    CHECK(ap.used <= kArenaBytes);
    for (const PlacedTensor& pt : ap.tensors) {
      const ManifestEntry& e = hp.manifest.entries[pt.entry];
      const bool want = e.expert && e.layer >= 30 && e.layer < 40;
      CHECK(ap.host == want);
      if (ap.host) { host_payload += pt.bytes; ++host_tensors; }
    }
  }
  CHECK(host_tensors == 30);   // gate, up, down of ten layers
  CHECK(host_payload > 0 && hp.host_bytes >= host_payload);
  std::printf("host plan: %zu expert tensors (%.2f GiB) in system memory, %.2f GiB left on the card (all on the card: %.2f GiB)\n", host_tensors, hp.host_bytes / 1073741824.0,
              hp.total_bytes / 1073741824.0, base.total_bytes / 1073741824.0);
}

// The loader converts in chunks of whole tiles, on several threads: repack of chunks must equal repack of the whole tensor,
// and unrepack must undo it, for every tensor that has a codec.
void test_codecs(const gguf::File& m) {
  ModelPlan plan = plan_model(m);
  std::vector<const PlacedTensor*> todo;
  for (auto& ap : plan.arenas)
    for (auto& pt : ap.tensors)
      if (pt.codec) todo.push_back(&pt);
  std::atomic<size_t> next{0}, bad{0};
  std::mutex mu;
  std::vector<std::string> names;
  auto work = [&] {
    std::vector<uint8_t> whole, chunked, back;
    for (;;) {
      size_t i = next.fetch_add(1);
      if (i >= todo.size()) break;
      const PlacedTensor& pt = *todo[i];
      const gguf::Tensor& t = *plan.manifest.entries[pt.entry].tensor;
      const quant::LtlCodec& c = *pt.codec;
      const uint64_t tiles = t.nbytes / c.tile_bytes;
      whole.resize(t.nbytes);
      chunked.resize(t.nbytes);
      back.resize(t.nbytes);
      c.repack(t.data, whole.data(), tiles);
      const uint64_t g = codec_chunk_tiles(c);
      CHECK(g > 0);
      for (uint64_t a = 0; a < tiles; a += g * 97) {
        uint64_t n = std::min<uint64_t>(g * 97, tiles - a);
        c.repack(t.data + a * c.tile_bytes, chunked.data() + a * c.tile_bytes, n);
      }
      c.unrepack(whole.data(), back.data(), tiles);
      const bool chunk_differs = whole != chunked;
      const bool not_inverse = std::memcmp(back.data(), t.data, t.nbytes) != 0;
      if (chunk_differs || not_inverse) {
        ++bad;
        std::lock_guard<std::mutex> lk(mu);
        uint64_t first = 0;
        while (not_inverse && first < t.nbytes && back[first] == t.data[first]) ++first;
        names.push_back(strf("%s (%s)%s%s first differing byte %llu = tile %llu", t.name.c_str(), gguf::type_name(t.type), chunk_differs ? " CHUNKED != WHOLE" : "",
                             not_inverse ? " UNREPACK(REPACK(X)) != X" : "", (unsigned long long)first, (unsigned long long)(first / c.tile_bytes)));
      }
    }
  };
  std::vector<std::thread> th;
  for (int i = 0; i < 8; ++i) th.emplace_back(work);
  for (auto& x : th) x.join();
  CHECK(bad == 0);
  for (auto& n : names) std::fprintf(stderr, "  codec round trip failed: %s\n", n.c_str());
  std::printf("codecs: %zu tensors converted and restored on 8 threads, %zu failed\n", todo.size(), bad.load());
}

void check_dump(const HostStep& hs, const gguf::File& m, const std::string& dir, const std::vector<uint32_t>& ids, std::vector<int> positions, const char* tag) {
  kernels::OracleSet os(dir);
  const NgramHasher& h = hs.hasher();
  (void)m;
  for (int p : positions) {
    int32_t mine[16];
    h.rows_at(ids.data(), static_cast<size_t>(p), mine);
    auto nodes = os.find(p, "leaf_1");
    CHECK(!nodes.empty());
    if (nodes.empty() || !nodes[0]->has_data()) continue;
    std::vector<int32_t> ref = os.load_i32(*nodes[0]);
    CHECK(ref.size() == 16);
    bool same = ref.size() == 16 && std::memcmp(ref.data(), mine, sizeof mine) == 0;
    CHECK(same);
    if (!same) {
      for (int i = 0; i < 16; ++i) std::fprintf(stderr, "  %s pos %d head %d: mine %d oracle %d\n", tag, p, i, mine[i], ref.size() == 16 ? ref[static_cast<size_t>(i)] : -1);
    }
    // the gathered rows, dequantised, equal node_0 (GET_ROWS 128 x 16 f32) bit for bit
    auto n0 = os.find(p, "node_0");
    if (!n0.empty() && n0[0]->has_data()) {
      std::vector<float> want = os.load_f32(*n0[0]);
      std::vector<float> got(16 * 128);
      for (int r = 0; r < 16; ++r) quant::dequantize(gguf::Type::Q8_0, hs.ngram_row(mine[r]), got.data() + r * 128, 128);
      CHECK(want.size() == got.size() && std::memcmp(want.data(), got.data(), got.size() * 4) == 0);
    }
    auto emb = os.find(p, "model.input_embed");
    if (!emb.empty() && emb[0]->has_data()) {
      std::vector<float> want = os.load_f32(*emb[0]);
      std::vector<float> got(2048);
      quant::dequantize(gguf::Type::BF16, hs.embedding_row(ids[static_cast<size_t>(p)]), got.data(), 2048);
      CHECK(want.size() == 2048 && std::memcmp(want.data(), got.data(), 2048 * 4) == 0);
    }
  }
}

void test_hash_oracle(const gguf::File& m, const gguf::File& ng) {
  HostStep hs(m, ng);
  const std::string root = kernels::oracle_root();
  {
    const std::string dir = root + "/acts/short24";
    std::vector<uint32_t> ids = read_ids(dir + "/ids.json");
    CHECK(ids.size() == 24);
    check_dump(hs, m, dir, ids, {0, 1, 2, 3, 7, 23}, "short24");
    // positions without data: compare the index statistics (sum, min, max of the 16 row ids) with ours
    auto st = read_leaf_stats(dir + "/index.tsv");
    int compared = 0;
    for (size_t p = 0; p < ids.size() && p < 24; ++p) {
      auto it = st.find(static_cast<int>(p));
      CHECK(it != st.end());
      if (it == st.end()) continue;
      int32_t mine[16];
      hs.hasher().rows_at(ids.data(), p, mine);
      double sum = 0;
      int32_t mn = mine[0], mx = mine[0];
      for (int i = 0; i < 16; ++i) {
        sum += mine[i];
        mn = std::min(mn, mine[i]);
        mx = std::max(mx, mine[i]);
      }
      CHECK(static_cast<double>(mn) == it->second.mn && static_cast<double>(mx) == it->second.mx);
      CHECK(std::abs(sum - it->second.sum) <= 1e-8 * std::abs(it->second.sum) + 1.0);
      ++compared;
    }
    std::printf("hash vs oracle: short24 6 positions exact (rows, gathered rows, embeddings), %d positions by sum/min/max\n", compared);
  }
  {
    const std::string dir = root + "/acts/long2100";
    std::vector<uint32_t> ids = read_ids(dir + "/ids.json");
    CHECK(ids.size() == 2100);
    if (ids.size() == 2100) check_dump(hs, m, dir, ids, {2098, 2099}, "long2100");
    std::printf("hash vs oracle: long2100 positions 2098, 2099 exact\n");
  }
}

// Cold pre-fault: drop a 3 GiB slice of the n-gram file from the page cache (only clean pages nobody maps), then read it back with 1
// and with 8 threads. A slice, not the whole table: other jobs may use the same file.
void test_prefault_slice(const gguf::File& ng) {
  const MappedFile& mf = ng.map();
  const size_t off = size_t(8) << 30, len = size_t(3) << 30;
  auto resident = [&] { return measure_residency(mf.data() + off, len).fraction(); };
  for (unsigned threads : {1u, 8u}) {
    mf.populate(off, len);   // make sure the slice is fully cached first, so that the drop is the only difference
    // our own mapping would keep the slice cached: unmap it first, then drop the clean pages of THIS RANGE only
    madvise(const_cast<uint8_t*>(mf.data()) + off, len, MADV_DONTNEED);
    drop_file_cache(mf.path(), off, len);
    const double before = resident();
    std::atomic<size_t> next{0};
    double t0 = now_s();
    std::vector<std::thread> th;
    for (unsigned i = 0; i < threads; ++i)
      th.emplace_back([&] {
        for (;;) {
          size_t o = next.fetch_add(size_t(32) << 20);
          if (o >= len) break;
          mf.populate(off + o, std::min(size_t(32) << 20, len - o));
        }
      });
    for (auto& t : th) t.join();
    double dt = now_s() - t0;
    std::printf("cold pre-fault of a 3 GiB slice of the n-gram file: %u thread(s): resident %.1f%% before, %.2f s = %.2f GB/s\n", threads, 100 * before, dt, double(len) / dt / 1e9);
  }
}

void test_host_time(const gguf::File& m, const gguf::File& ng) {
  HostStep hs(m, ng);
  kernels::Rng rng(5);
  const int N = 20000;
  std::vector<uint32_t> toks(N + 2);
  for (auto& t : toks) t = rng.below(248320);
  std::vector<uint8_t> dst(step::kEmbBytes + 16 * step::kPleRowBytes);
  ResidencyReport before = hs.prefault_ngram(false);
  auto run = [&](const char* tag, int off, int count) {
    std::vector<double> th, tg, te;
    for (int i = off; i < off + count; ++i) {
      int32_t rows[16];
      double a = now_s();
      hs.hasher().rows_at(toks.data(), static_cast<size_t>(i + 2), rows);
      double b = now_s();
      hs.gather_ple(rows, dst.data() + step::kEmbBytes);
      double c = now_s();
      hs.copy_embedding(toks[static_cast<size_t>(i + 2)], dst.data());
      double d = now_s();
      th.push_back((b - a) * 1e6);
      tg.push_back((c - b) * 1e6);
      te.push_back((d - c) * 1e6);
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    auto p99 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() * 99 / 100]; };
    std::printf("host step parts (%s, %d tokens): hash %.2f us (p99 %.2f) | gather 16 x 136 B %.2f us (p99 %.2f) | embedding 4 KiB %.2f us (p99 %.2f)\n", tag, count, med(th), p99(th),
                med(tg), p99(tg), med(te), p99(te));
  };
  std::printf("n-gram table residency before pre-fault: %.2f%% of %.1f GiB (check %.2f s)\n", 100 * before.fraction_before, before.bytes / 1073741824.0, before.check_s);
  run("before pre-fault", 0, 5000);
  ResidencyReport after = hs.prefault_ngram(true);
  std::printf("pre-fault (MADV_POPULATE_READ): %.2f s, resident %.2f%% -> %.2f%%\n", after.populate_s, 100 * after.fraction_before, 100 * after.fraction_after);
  run("after pre-fault", 5000, 15000);
  CHECK(after.fraction_after >= before.fraction_before);
}

}  // namespace

int main() {
  if (!kernels::have_model() || env_str("RUE_NGRAM").empty() || kernels::oracle_root().empty()) {
    std::puts("engine model test: skipped (RUE_MODEL / RUE_NGRAM / RUE_ORACLE not set)");
    return 77;
  }
  try {
    const gguf::File& m = kernels::model_file();
    const gguf::File& ng = kernels::ngram_file();
    test_manifest(m);
    test_codecs(m);
    test_hash_oracle(m, ng);
    test_prefault_slice(ng);
    test_host_time(m, ng);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine model test: exception: %s\n", e.what());
    return 1;
  }
  std::printf("engine model test: %d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
