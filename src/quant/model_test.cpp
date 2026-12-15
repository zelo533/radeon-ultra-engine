// Full-file parity: every tensor of $RUE_MODEL decoded by our CPU decoders and by ggml's to_float, compared bit for
// bit; the n-gram table ($RUE_NGRAM) sampled (about 1 % of its rows, in runs). Prints one line per type.
// Exit 0 only if every type is bit-identical. Exit 77 (skipped) when RUE_MODEL is not set.
//   RUE_THREADS=N limits the worker threads (default: all cores); RUE_NGRAM_PERCENT=P changes the sample (default 1).
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "oracle_util.hpp"

using namespace rue;
using gguf::Type;

namespace {

struct Item {
  const gguf::Tensor* t;
  uint64_t row0, n_rows;
  size_t acc;   // which accumulator (type) this item belongs to
};

struct Acc {
  std::string label;
  Type type = Type::F32;
  uint64_t tensors = 0, bytes = 0;
  oracle::Diff diff;
};

uint64_t mix(uint64_t x) {   // splitmix64 finaliser: which sample runs of the n-gram table are taken
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

}  // namespace

int main() {
  const std::string model = env_str("RUE_MODEL");
  if (model.empty()) {
    std::printf("RUE_MODEL is not set: skipped\n");
    return 77;
  }
  const std::string ngram = env_str("RUE_NGRAM");
  const long threads_env = env_long("RUE_THREADS", 0);
  const unsigned n_threads = threads_env > 0 ? unsigned(threads_env) : std::max(1u, std::thread::hardware_concurrency());
  const long ngram_percent = env_long("RUE_NGRAM_PERCENT", 1);

  gguf::File mf = gguf::File::open(model);
  std::printf("model: %s (%zu tensors, %.2f GB)\n", model.c_str(), mf.tensors().size(), double(mf.map().size()) / 1e9);
  std::unique_ptr<gguf::File> nf;
  if (!ngram.empty()) {
    nf = std::make_unique<gguf::File>(gguf::File::open(ngram));
    std::printf("ngram: %s (%zu tensors, %.2f GB), sampling %ld %% of rows\n", ngram.c_str(), nf->tensors().size(),
                double(nf->map().size()) / 1e9, ngram_percent);
  }

  std::vector<Acc> accs;
  std::vector<Item> items;
  auto acc_for = [&](const std::string& label, Type t) {
    for (size_t i = 0; i < accs.size(); i++)
      if (accs[i].label == label) return i;
    Acc a;
    a.label = label;
    a.type = t;
    accs.push_back(a);
    return accs.size() - 1;
  };
  const uint64_t kChunkElems = 1u << 21;   // 2M elements (8 MB of floats) per work item
  int unsupported = 0;
  auto add_tensor = [&](const gguf::Tensor& t, const std::string& prefix) {
    if (!quant::supported(t.type)) {
      std::fprintf(stderr, "tensor %s has type %s, not supported by the decoders\n", t.name.c_str(), gguf::type_name(t.type));
      unsupported++;
      return;
    }
    size_t a = acc_for(prefix + gguf::type_name(t.type), t.type);
    accs[a].tensors++;
    accs[a].bytes += t.nbytes;
    const uint64_t rows_per = std::max<uint64_t>(1, kChunkElems / std::max<uint64_t>(1, t.row_elems()));
    for (uint64_t r = 0; r < t.n_rows(); r += rows_per) items.push_back({&t, r, std::min(rows_per, t.n_rows() - r), a});
  };
  for (const gguf::Tensor& t : mf.tensors()) add_tensor(t, "");
  if (nf) {
    for (const gguf::Tensor& t : nf->tensors()) {
      if (!quant::supported(t.type)) {
        std::fprintf(stderr, "ngram tensor %s has type %s, not supported\n", t.name.c_str(), gguf::type_name(t.type));
        unsupported++;
        continue;
      }
      size_t a = acc_for(std::string("ngram:") + gguf::type_name(t.type), t.type);
      accs[a].tensors++;
      // sample: runs of 256 rows, run k taken when hash(k) % 100 < percent; the first and the last run always
      const uint64_t run = 256, nruns = (t.n_rows() + run - 1) / run;
      uint64_t sampled = 0;
      for (uint64_t k = 0; k < nruns; k++) {
        if (!(k == 0 || k + 1 == nruns || mix(k) % 100 < uint64_t(ngram_percent))) continue;
        const uint64_t r0 = k * run, n = std::min(run, t.n_rows() - r0);
        items.push_back({&t, r0, n, a});
        sampled += n;
      }
      accs[a].bytes += sampled * t.row_bytes();
    }
  }
  std::printf("%zu work items, %u threads\n", items.size(), n_threads);

  std::atomic<size_t> next{0};
  std::mutex mu;
  const double t0 = now_s();
  auto worker = [&]() {
    std::vector<float> ours, ref;
    std::vector<Acc> local(accs.size());
    for (;;) {
      size_t i = next.fetch_add(1);
      if (i >= items.size()) break;
      const Item& it = items[i];
      const uint64_t n = it.n_rows * it.t->row_elems();
      ours.resize(n);
      ref.resize(n);
      quant::dequantize_rows(*it.t, it.row0, it.n_rows, ours.data());
      oracle::ggml_decode(it.t->type, it.t->data + it.row0 * it.t->row_bytes(), ref.data(), int64_t(n));
      local[it.acc].diff.add(oracle::compare(ours.data(), ref.data(), size_t(n)));
    }
    std::lock_guard<std::mutex> lock(mu);
    for (size_t a = 0; a < accs.size(); a++) accs[a].diff.add(local[a].diff);
  };
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < n_threads; i++) pool.emplace_back(worker);
  for (auto& th : pool) th.join();
  const double dt = now_s() - t0;

  int bad = unsupported;
  std::printf("\n%-14s %8s %16s %12s  %-14s %12s %12s %12s\n", "type", "tensors", "elements", "GB", "bit-identical",
              "differing", "max abs", "max rel");
  uint64_t total_el = 0, total_bytes = 0, total_tensors = 0;
  for (const Acc& a : accs) {
    const bool ok = a.diff.bit_diff == 0 && a.diff.n > 0;
    if (!ok) bad++;
    std::printf("%-14s %8llu %16llu %12.3f  %-14s %12llu %12.3g %12.3g\n", a.label.c_str(), (unsigned long long)a.tensors,
                (unsigned long long)a.diff.n, double(a.bytes) / 1e9, ok ? "yes" : "NO",
                (unsigned long long)a.diff.bit_diff, a.diff.max_abs, a.diff.max_rel);
    total_el += a.diff.n;
    total_bytes += a.bytes;
    if (a.label.rfind("ngram:", 0) != 0) total_tensors += a.tensors;
  }
  std::printf("\ntotal: %llu model tensors, %llu elements compared, %.2f GB of tensor data, %.1f s (%.2f GB/s)\n",
              (unsigned long long)total_tensors, (unsigned long long)total_el, double(total_bytes) / 1e9, dt,
              double(total_bytes) / 1e9 / dt);
  std::printf("model_test: %s\n", bad ? "FAILED" : "every type bit-identical");
  return bad ? 1 : 0;
}
