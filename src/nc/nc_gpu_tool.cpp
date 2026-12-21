// rue-ncgpu: the Mistral 5 Nano card engine (nc_core) at token level, for parity, greedy runs and speed.
//
//   rue-ncgpu run    --model M (--ids "1 2 3" | --ids-file F) [-n 64] [--ctx 4096] [--gaps] [--out F] [--draft auto|copy|none]
//        consumes the prompt, generates n greedy tokens; prints the ids, their fnv1a (as rue-gpuparity), prompt / decode
//        speed, expert-store statistics and memory. --gaps: the top-2 logit gap of every generated token (plain steps).
//        --draft (default $RUE_M5N_DRAFT, else auto = copy; as rue serve): speculative decoding (nc_spec.hpp), the same ids.
//   rue-ncgpu parity --model M (--ids ... | --ids-file F) [-n 16] [--threads 8]
//        teacher-forced against the CPU reference (nc_ref, Mode::Float) on the same tokens: top-1 agreement, logit error,
//        the top-2 gap where the two disagree; then n greedy tokens of both. For small models (the synthetic toy).
//        --ref2 ggml|act32: compare the reference against itself in another arithmetic instead (the noise scale of the model).
//   rue-ncgpu bench  --model M [--fill 512] [-n 64] [--ctx 4096] [--ids-file F]
//        consumes `fill` tokens (the file's ids repeated, else a fixed pseudo-random sequence), then times n greedy tokens.
//   rue-ncgpu spec   --model M [--src DIR] [--sizes 512,4096] [--only ...] [--configs none,copy:4:4,...] [-n 256] [--repeat 3]
//   rue-ncgpu mtpacc --model M [--src DIR] [--sizes 512,4096] [--only ...] [-n 128] [--depth 3] [--threads 8]
//        speculative decoding measurements (nc_spec_bench.cpp).
//   rue-ncgpu idx    --model M --ids-file F --ctx C --positions P1,P2,... : prefill to each position, then check the last MQA
//        layer's indexer scores (bit-equal) and selection against the CPU reference's functions, prefill slab and one decode step.
//   rue-ncgpu taps   --model M --ids-file F --out DIR [--positions "a,b,..." | last] [--ctx C] [--fill P]
//        teacher-forced over all ids; writes a dump in rue-ref's format (top64.tsv of every position; at the listed positions
//        the taps L<block>.l_out and result_norm, plus all logits) for `rue-ref compare` against the oracle or rue-ref run.
// Environment: RUE_M5N_POLICY, RUE_M5N_FILL, RUE_M5N_CACHE_MIB, RUE_M5N_HOST_MIB, RUE_M5N_RANK, RUE_M5N_FILL_MAX,
// RUE_M5N_VERBOSE, RUE_DEVICE.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/serve_sampler.hpp"
#include "nc/nc_core.hpp"
#include "nc/nc_spec.hpp"
#include "ref/dump.hpp"
#include "ref/nc_ref.hpp"

using namespace rue;

namespace rue::nc {
int spec_bench(NcCore& core, const std::string& model, const std::string& src, const std::string& configs, const std::string& sizes,
               const std::string& only, int n_gen, int reps);
int mtp_accept(NcCore& core, const std::string& model, const std::string& src, const std::string& sizes, const std::string& only,
               int n_gen, int depth, int threads);
}  // namespace rue::nc

namespace {

std::vector<int32_t> parse_ids(const std::string& s) {
  std::vector<int32_t> v;
  std::string t;
  for (char c : s) {
    if ((c >= '0' && c <= '9') || c == '-') {
      t += c;
    } else if (!t.empty()) {
      v.push_back(std::stoi(t));
      t.clear();
    }
  }
  if (!t.empty()) v.push_back(std::stoi(t));
  return v;
}

uint64_t fnv1a(const std::vector<int32_t>& v) {
  uint64_t h = 1469598103934665603ull;
  for (int32_t t : v) h = (h ^ static_cast<uint64_t>(t)) * 1099511628211ull;
  return h;
}

struct Top2 {
  int32_t a = -1, b = -1;
  float la = -INFINITY, lb = -INFINITY;
};
Top2 top2(const float* l, int n) {
  Top2 t;
  for (int i = 0; i < n; ++i) {
    if (l[i] > t.la) {
      t.b = t.a, t.lb = t.la;
      t.a = i, t.la = l[i];
    } else if (l[i] > t.lb) {
      t.b = i, t.lb = l[i];
    }
  }
  return t;
}

void print_stats(const nc::NcCore& c, const char* what) {
  const nc::ExpertStats& s = c.expert_stats();
  const nc::NcTiming& t = c.timing();
  const double p = s.picks ? static_cast<double>(s.picks) : 1.0;
  std::printf("%s: %llu tokens; expert picks %llu: VRAM hits %.2f %%, host tier %.2f %%, cold %.2f %% (%.2f per token), "
              "fills %llu (%.1f per token), demotes %llu; cold load %.1f ms, store %.1f ms; card wait %.1f ms, record %.1f ms, host %.1f ms "
              "in %llu segments; %.2f ms per token; host workers answered %llu experts (%.1f ms)\n",
              what, static_cast<unsigned long long>(t.tokens), static_cast<unsigned long long>(s.picks), 100.0 * s.vram_hits / p,
              100.0 * s.host_hits / p, 100.0 * s.cold / p, t.tokens ? static_cast<double>(s.cold) / t.tokens : 0.0,
              static_cast<unsigned long long>(s.fills), t.tokens ? static_cast<double>(s.fills) / t.tokens : 0.0,
              static_cast<unsigned long long>(s.demotes), s.cold_ms, s.mail_ms,
              t.wait_ms, t.record_ms, t.host_ms, static_cast<unsigned long long>(t.segments), t.tokens ? t.total_ms / t.tokens : 0.0,
              static_cast<unsigned long long>(t.host_experts), t.hostmoe_ms);
  if (t.latchecks) std::printf("%s: latent check: %llu host jobs, %llu saw the latent change while they ran\n", what,
                               static_cast<unsigned long long>(t.latchecks), static_cast<unsigned long long>(t.latchanged));
  if (t.mail_ms > 0)
    std::printf("%s: one submit: the host waited %.1f ms for mails (%.2f ms per token; the rest of card wait overlaps host work)\n", what,
                t.mail_ms, t.tokens ? t.mail_ms / t.tokens : 0.0);
  if (s.reseeds)
    std::printf("%s: reseed after prefill: %llu times, %llu experts moved into VRAM, %.1f ms\n", what,
                static_cast<unsigned long long>(s.reseeds), static_cast<unsigned long long>(s.reseed_moved), s.reseed_ms);
  if (s.copy_batches)
    std::printf("%s: copy queue: %llu submits, host waits %llu (%.1f ms), main submits that waited %llu\n", what,
                static_cast<unsigned long long>(s.copy_batches), static_cast<unsigned long long>(s.host_waits), s.host_wait_ms,
                static_cast<unsigned long long>(s.gpu_waits));
}

int usage() {
  std::fprintf(stderr, "usage: rue-ncgpu run|parity|bench|det|ckpt|idx|taps|wtest|spec|mtpacc --model M [--ids \"...\" | --ids-file F] [-n N] [--ctx C] [--fill P] "
                       "[--gaps] [--out F] [--threads T] [--repeat R (bench, spec)]\n"
                       "  spec/mtpacc: [--src DIR] [--sizes 512,4096] [--only code,edit,chat,think] [--configs none,copy:4:4,...] [--depth D]\n");
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string mode = argv[1];
  int repeat = 1;
  std::string model = env_str("RUE_MODEL"), ids_s, ids_file, out, ref2, positions = "last";
  int n = -1, ctx = 4096, fill = 512, threads = 0;
  bool gaps = false, fill_set = false;
  std::string src = env_str("RUE_SRC", "."), sizes = "512,4096", only, configs = "none,copy:4:4";
  int depth = 3;
  std::string draft = env_str("RUE_M5N_DRAFT", "auto");
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) fail("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--ids") ids_s = next();
    else if (a == "--ids-file") ids_file = next();
    else if (a == "-n") n = std::stoi(next());
    else if (a == "--ctx") ctx = std::stoi(next());
    else if (a == "--fill") fill = std::stoi(next()), fill_set = true;
    else if (a == "--threads") threads = std::stoi(next());
    else if (a == "--gaps") gaps = true;
    else if (a == "--out") out = next();
    else if (a == "--repeat") repeat = std::max(1, std::stoi(next()));
    else if (a == "--ref2") ref2 = next();
    else if (a == "--positions") positions = next();
    else if (a == "--src") src = next();
    else if (a == "--sizes") sizes = next();
    else if (a == "--only") only = next();
    else if (a == "--configs") configs = next();
    else if (a == "--depth") depth = std::stoi(next());
    else if (a == "--draft") draft = next();
    else return usage();
  }
  try {
    std::vector<int32_t> ids = parse_ids(ids_s);
    if (!ids_file.empty()) {
      std::ifstream f(ids_file);
      if (!f) fail("cannot read %s", ids_file.c_str());
      std::stringstream ss;
      ss << f.rdbuf();
      ids = parse_ids(ss.str());
    }
    nc::NcCoreOptions co = nc::NcCoreOptions::from_env(model, ctx);
    co.threads = threads;
    const double t_load = now_s();
    nc::NcCore core(co);
    std::printf("loaded in %.1f s; %s\n", now_s() - t_load, core.describe().c_str());
    const int V = core.config().n_vocab;
    std::vector<float> logits(V);

    if (mode == "run") {
      if (ids.empty()) fail("run: no prompt ids");
      if (n < 0) n = 64;
      const double t0 = now_s();
      core.prefill(ids.data(), static_cast<int>(ids.size()) - 1);
      const double t1 = now_s();
      nc::ExpertStats ps = core.expert_stats();
      print_stats(core, "prompt");
      core.reset_stats();
      std::vector<int32_t> gen;
      int32_t cur = ids.back();
      nc::SpecOptions so = nc::SpecOptions::from_env();
      so.draft = nc::parse_draft(draft);
      if (so.draft == nc::DraftKind::Auto) so.draft = nc::DraftKind::Copy;
      if (gaps) so.draft = nc::DraftKind::None;
      if (so.draft != nc::DraftKind::None) {
        nc::SpecDecoder dec(core, so);
        engine::Sampler sampler(engine::SamplingParams{});   // greedy
        std::vector<int32_t> text = ids;
        dec.run(text, sampler, n, [](int32_t) { return nc::SpecDecoder::Emit::Keep; });
        gen.assign(text.begin() + static_cast<long>(ids.size()), text.end());
        const nc::SpecStats& st = dec.stats();
        std::printf("drafting %s: %llu windows, %llu steps, %llu drafted, %llu kept (%.2f tokens per window)\n", nc::draft_name(so.draft),
                    static_cast<unsigned long long>(st.windows), static_cast<unsigned long long>(st.steps),
                    static_cast<unsigned long long>(st.drafted), static_cast<unsigned long long>(st.accepted), st.mean_accept_len());
      }
      for (int i = static_cast<int>(gen.size()); i < n; ++i) {
        const int32_t t = core.step(cur, true, gaps ? logits.data() : nullptr);
        if (gaps) {
          const Top2 tt = top2(logits.data(), V);
          std::printf("  %3d: %6d  gap %.4f (2nd %d)%s\n", i, t, tt.la - tt.lb, tt.b, tt.a == t ? "" : "  ARGMAX MISMATCH");
        }
        gen.push_back(t);
        cur = t;
      }
      const double t2 = now_s();
      std::printf("prompt %zu tokens in %.2f s (%.2f tok/s)\n", ids.size() - 1, t1 - t0, (ids.size() - 1) / std::max(1e-9, t1 - t0));
      std::printf("decode %d tokens in %.2f s (%.2f tok/s), context %d .. %d\n", n, t2 - t1, n / std::max(1e-9, t2 - t1),
                  static_cast<int>(ids.size()), static_cast<int>(ids.size()) + n);
      print_stats(core, "decode");
      std::printf("ids:");
      for (int32_t t : gen) std::printf(" %d", t);
      std::printf("\ngenerated token ids: fnv1a %016llx over %zu tokens\n", static_cast<unsigned long long>(fnv1a(gen)), gen.size());
      if (!out.empty()) {
        FILE* f = std::fopen(out.c_str(), "w");
        if (!f) fail("cannot write %s", out.c_str());
        for (int32_t t : gen) std::fprintf(f, "%d\n", t);
        std::fclose(f);
      }
      std::printf("%s\n", core.describe().c_str());
      (void)ps;
      return 0;
    }

    if (mode == "taps") {
      if (ids.empty() || out.empty()) fail("taps: needs --ids-file and --out");
      const int N = static_cast<int>(ids.size());
      std::vector<int> want;
      if (positions == "last") want.push_back(N - 1);
      else for (const int32_t p : parse_ids(positions)) want.push_back(p < 0 ? N + p : p);
      ref::DumpWriter w(out);
      // --fill F (> 0, given explicitly): positions 0 .. F-1 are consumed by prefill() without output; the dump starts at F
      const int from = fill_set ? std::clamp(fill, 0, N - 1) : 0;
      if (from > 0) {
        const double tp = now_s();
        core.prefill(ids.data(), from);
        std::printf("taps: prefill of %d positions in %.2f s\n", from, now_s() - tp);
      }
      core.set_taps(true);
      for (int i = from; i < N; ++i) {
        const double t0 = now_s();
        const int32_t am = core.step(ids[i], true, logits.data());
        const double dt = now_s() - t0;
        ref::TopKRow row = ref::top_k_row(logits.data(), V, 64);
        row.pos = i;
        row.token = ids[i];
        if (row.argmax != am) std::fprintf(stderr, "taps: pos %d: card argmax %d, host argmax %d\n", i, am, row.argmax);
        w.top64(row);
        const bool dump = std::find(want.begin(), want.end(), i) != want.end();
        ref::Taps taps;
        if (dump) {
          const int64_t E = core.config().n_embd;
          for (int b = 0;; ++b) {
            const float* t = core.tap_l_out(b);
            if (!t) break;
            std::vector<float> il(static_cast<size_t>(3 * E));   // card: stream-major [3][E]; nc_ref: [E][3] (stream fastest)
            for (int64_t e = 0; e < E; ++e)
              for (int s = 0; s < 3; ++s) il[static_cast<size_t>(e * 3 + s)] = t[static_cast<size_t>(s * E + e)];
            taps.f32("L" + std::to_string(b) + ".l_out", il.data(), {3, E});
          }
          taps.f32("result_norm", core.tap_result_norm(), {E});
          FILE* rf = std::fopen((out + "/routes.tsv").c_str(), "a");   // pos block sorted expert ids
          for (int b = 0; core.tap_l_out(b); ++b) {
            const uint32_t* m = core.mail_ids(b);
            if (!m || !rf) continue;
            std::vector<uint32_t> v(m, m + 10);
            std::sort(v.begin(), v.end());
            std::fprintf(rf, "%d\t%d", i, b);
            for (uint32_t x : v) std::fprintf(rf, "\t%u", x);
            std::fprintf(rf, "\n");
          }
          if (rf) std::fclose(rf);
          w.write_logits(i, logits.data(), V);
        }
        w.position(i, ids[i], dump ? &taps : nullptr, row.argmax, dt);
      }
      w.write_meta("{\"engine\": \"rue-ncgpu\", \"mode\": \"card\"}");
      std::printf("taps: %d positions, dumped %zu, written to %s\n", N, want.size(), out.c_str());
      return 0;
    }

    // idx: the lightning indexer at long context. --checks P1,P2,...: prefill up to each P (prompt ids from --ids-file, repeated
    // when shorter), check the last prefill slab's columns, then one step(ids[P - 1]) and check the decode's scores and selection
    // (NcCore::debug_idx_check: bit-equal scores, equal selection against nc::indexer_scores / nc::top_k).
    if (mode == "idx") {
      if (ids.empty()) fail("idx: no prompt ids");
      std::vector<int32_t> cps = parse_ids(positions == "last" ? std::to_string(ctx - 1) : positions);
      int done = 0, bad = 0;
      for (const int32_t cp : cps) {
        if (cp <= done + 1 || cp > ctx) fail("idx: checkpoints must increase and fit the context");
        std::vector<int32_t> seq;
        for (int i = done; i < cp; ++i) seq.push_back(ids[static_cast<size_t>(i) % ids.size()]);
        const double t0 = now_s();
        core.prefill(seq.data(), static_cast<int>(seq.size()) - 1);
        const double t1 = now_s();
        std::string r = core.debug_idx_check(true, 6);
        core.step(seq.back(), true);
        const double t2 = now_s();
        r += core.debug_idx_check(false);
        if (env_long("RUE_M5N_IDXBENCH", 0)) r += core.debug_idx_bench(200);
        std::printf("== checkpoint %d: prefill %zu tokens in %.2f s, step %.1f ms\n%s", cp, seq.size() - 1, t1 - t0, (t2 - t1) * 1000, r.c_str());
        bad += r.find("MISMATCH") != std::string::npos;
        done = cp;
      }
      std::printf("idx: %zu checkpoints, %s\n", cps.size(), bad ? "MISMATCH" : "all equal");
      std::printf("%s\n", core.describe().c_str());
      return bad ? 1 : 0;
    }

    if (mode == "spec") return nc::spec_bench(core, model, src, configs, sizes, only, n < 0 ? 256 : n, repeat);
    if (mode == "mtpacc") return nc::mtp_accept(core, model, src, sizes, only, n < 0 ? 128 : n, depth, threads > 0 ? threads : 8);
    if (mode == "bench") {
      if (n < 0) n = 64;
      if (fill + n + 1 > ctx) fail("bench: fill %d + %d tokens do not fit the context of %d", fill, n, ctx);
      std::vector<int32_t> seq;
      uint64_t x = 0x9E3779B97F4A7C15ull;
      for (int i = 0; i < fill; ++i) {
        if (!ids.empty()) {
          seq.push_back(ids[i % ids.size()]);
        } else {
          x ^= x << 13, x ^= x >> 7, x ^= x << 17;
          seq.push_back(static_cast<int32_t>(x % static_cast<uint64_t>(std::min(V, 32000))));
        }
      }
      // --repeat R: R runs in one process (reset between them), for determinism checks; --out F writes each run's
      // generated ids as one line
      FILE* fo = out.empty() ? nullptr : std::fopen(out.c_str(), "w");
      if (!out.empty() && !fo) fail("cannot write %s", out.c_str());
      for (int rep = 0; rep < repeat; ++rep) {
      if (rep) core.reset();
      core.reset_stats();
      const double t0 = now_s();
      core.prefill(seq.data(), fill - 1);
      const double t1 = now_s();
      print_stats(core, "fill");
      core.reset_stats();
      std::vector<int32_t> gen;
      int32_t cur = seq.back();
      for (int i = 0; i < n; ++i) gen.push_back(cur = core.step(cur, true));
      const double t2 = now_s();
      std::printf("fill %d tokens in %.2f s (%.2f tok/s)\n", fill - 1, t1 - t0, (fill - 1) / std::max(1e-9, t1 - t0));
      std::printf("BENCH decode at context %d: %d tokens in %.3f s = %.2f tok/s\n", fill, n, t2 - t1, n / std::max(1e-9, t2 - t1));
      print_stats(core, "decode");
      std::printf("generated token ids: fnv1a %016llx over %zu tokens\n", static_cast<unsigned long long>(fnv1a(gen)), gen.size());
      if (fo) {
        for (size_t i = 0; i < gen.size(); ++i) std::fprintf(fo, "%s%d", i ? " " : "", gen[i]);
        std::fprintf(fo, "\n");
        std::fflush(fo);
      }
      }
      if (fo) std::fclose(fo);
      std::printf("%s\n", core.describe().c_str());
      return 0;
    }

    // det: --repeat R runs (reset between them) of prefill(fill - 1) + n greedy steps with logits; every run is compared with
    // run 0: the first step whose logits differ and, with RUE_M5N_DETLOG=1, the first MoE layer of that step whose latent,
    // router mail, host answer bits or host partials differ. --ids-file as bench (else random ids).
    if (mode == "det") {
      if (n < 0) n = 64;
      std::vector<int32_t> seq;
      uint64_t x = 0x9E3779B97F4A7C15ull;
      for (int i = 0; i < fill; ++i) {
        if (!ids.empty()) seq.push_back(ids[i % ids.size()]);
        else {
          x ^= x << 13, x ^= x >> 7, x ^= x << 17;
          seq.push_back(static_cast<int32_t>(x % static_cast<uint64_t>(std::min(V, 32000))));
        }
      }
      auto hl = [&](const float* p) {
        uint64_t h = 1469598103934665603ull;
        const uint8_t* b = reinterpret_cast<const uint8_t*>(p);
        for (size_t i = 0; i < static_cast<size_t>(V) * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
      };
      std::vector<uint64_t> lh0, dl0, tp0, pf0;
      std::vector<std::vector<uint8_t>> st0;
      std::vector<int32_t> gen0;
      const bool det_taps = env_flag("RUE_DET_TAPS");   // taps on step 0: the first block whose output differs
      const bool det_state = env_flag("RUE_DET_STATE");   // state hashes after the prefill: the first block whose state differs
      int state_differ = 0;
      const int NB = core.config().n_layer;
      int differ = 0;
      for (int rep = 0; rep < repeat; ++rep) {
        core.reset();
        core.reset_stats();
        core.prefill(seq.data(), fill - 1);
        std::vector<std::vector<uint8_t>> st;
        if (det_state) st = core.debug_state_bytes();
        static const long attn_rep = env_long("RUE_DET_ATTNREP", 0);   // reruns of the last attention partials on the same inputs
        if (attn_rep > 0 && rep == 0) {
          std::fputs(core.debug_attn_replay(static_cast<int>(attn_rep), env_flag("RUE_DET_ATTNREP_SERIAL"), env_flag("RUE_DET_ATTNREP_FULL")).c_str(), stdout);
          std::fflush(stdout);
        }
        const std::vector<uint64_t> pf = core.timing().pflog;
        const std::vector<std::vector<uint8_t>> pfa = core.timing().pfat;
        const std::vector<uint8_t> dpb = core.debug_part_bytes();
        static std::vector<uint8_t> dpb0;
        if (rep == 0) dpb0 = dpb;
        std::string pdiff;   // RUE_M5N_PARTDBG: the partials that differ (col, chunk, head, word: 0-255 vkq, 256 M, 257 S)
        if (rep > 0 && !dpb.empty() && dpb != dpb0) {
          const float* a = reinterpret_cast<const float*>(dpb.data());
          const float* a0 = reinterpret_cast<const float*>(dpb0.data());
          size_t nw = 0;
          for (size_t i = 0; i < dpb.size() / 4; ++i) {
            if (std::memcmp(&a[i], &a0[i], 4) == 0) continue;
            if (++nw <= 8) {
              const size_t col = i / (8 * 4160), ch = i / 4160 % 8, h = i % 4160 / 260, k = i % 260;
              // where else the wrong value sits in rep 0's partials of this column and chunk (an exact copy = data from another register)
              std::string src;
              const size_t base = (col * 8 + ch) * 4160;
              for (size_t j = 0; j < 4160 && src.size() < 60; ++j)
                if (std::memcmp(&a0[base + j], &a[i], 4) == 0) src += strf(" =h%zu.w%zu", j / 260, j % 260);
              for (size_t j = 0; j < 4160 && src.size() < 60; ++j)   // or in this rep's own partials (another word written twice)
                if (base + j != i && std::memcmp(&a[base + j], &a[i], 4) == 0) src += strf(" =now h%zu.w%zu", j / 260, j % 260);
              pdiff += strf(" [col %zu ch %zu h %zu w %zu: %.9g vs %.9g%s]", col, ch, h, k, a[i], a0[i], src.c_str());
            }
          }
          pdiff = strf("; partials: %zu words differ:", nw) + pdiff;
        } else if (rep > 0 && !dpb.empty()) pdiff = "; partials identical";
        static std::vector<std::vector<uint8_t>> pfa0;
        if (rep == 0) pfa0 = pfa;
        std::string adiff;   // RUE_M5N_PFDBG=2: the first segment whose attention output differs: columns and heads
        for (size_t sg = 0; rep > 0 && sg < pfa.size() && sg < pfa0.size(); ++sg) {
          if (pfa[sg] == pfa0[sg]) continue;
          const std::vector<uint8_t>& u = pfa[sg];
          const std::vector<uint8_t>& u0 = pfa0[sg];
          size_t ncol = 0, nbytes = 0;
          std::string cols;
          for (size_t c = 0; c * 4096 < u.size(); ++c) {
            std::string hs;
            size_t cb = 0;
            for (size_t h = 0; h < 16; ++h) {
              size_t hb = 0;
              for (size_t i = 0; i < 256; ++i) hb += u[c * 4096 + h * 256 + i] != u0[c * 4096 + h * 256 + i];
              if (hb) hs += strf(" h%zu:%zu", h, hb);
              cb += hb;
            }
            if (!cb) continue;
            ++ncol, nbytes += cb;
            if (ncol <= 12) cols += strf(" [col %zu%s]", c, hs.c_str());
          }
          adiff = strf("; attn out seg %zu: %zu columns, %zu bytes:%s", sg, ncol, nbytes, cols.c_str());
          break;
        }
        core.reset_stats();
        std::vector<uint64_t> lh;
        std::vector<int32_t> gen;
        int32_t cur = seq.back();
        std::vector<uint64_t> tp;
        for (int i = 0; i < n; ++i) {
          if (det_taps && i == 0) core.set_taps(true);
          gen.push_back(cur = core.step(cur, true, logits.data()));
          lh.push_back(hl(logits.data()));
          if (det_taps && i == 0) {
            for (int b = 0; b < NB; ++b) {
              const float* t = core.tap_l_out(b);
              uint64_t h = 1469598103934665603ull;
              const uint8_t* q = reinterpret_cast<const uint8_t*>(t);
              for (size_t k = 0; t && k < static_cast<size_t>(3 * core.config().n_embd) * 4; ++k) h = (h ^ q[k]) * 1099511628211ull;
              tp.push_back(h);
            }
            core.set_taps(false);
          }
        }
        const std::vector<uint64_t> dl = core.timing().detlog;
        if (rep == 0) {
          lh0 = lh, dl0 = dl, gen0 = gen, tp0 = tp, st0 = st, pf0 = pf;
          std::printf("DET rep 0: fnv1a %016llx, detlog %zu words\n", static_cast<unsigned long long>(fnv1a(gen)), dl.size());
          continue;
        }
        std::string sdiff;
        bool any_state = false;
        for (size_t b = 0; b < st.size() && b < st0.size(); ++b) {
          if (st[b] == st0[b]) continue;
          if (!any_state) ++state_differ;
          any_state = true;
          // where: GDP = state (786432 bytes) + 3 ring slots (67584 each); MQA = k, v (512 per cell), indexer k (256 per cell)
          const std::vector<uint8_t>& u = st[b];
          const std::vector<uint8_t>& u0 = st0[b];
          size_t first = SIZE_MAX, words = 0;
          for (size_t i = 0; i + 4 <= u.size() && i + 4 <= u0.size(); i += 4)
            if (std::memcmp(&u[i], &u0[i], 4) != 0) {
              if (first == SIZE_MAX) first = i;
              ++words;
            }
          float a = 0, a0 = 0;
          if (first != SIZE_MAX) std::memcpy(&a, &u[first], 4), std::memcpy(&a0, &u0[first], 4);
          std::string part;
          const bool gdp_layout = u.size() >= 786432 && (u.size() - 786432) % 67584 == 0 && (u.size() - 786432) / 67584 <= 3;
          if (gdp_layout) part = first < 786432 ? strf("GDP state float %zu (head %zu)", first / 4, first / 4 / (64 * 128))
                                                : strf("conv ring slot pos-%zu float %zu", (first - 786432) / 67584 + 1, (first - 786432) % 67584 / 4);
          else part = strf("KV byte %zu", first);
          sdiff += strf("; state block %zu: %zu words differ, first at %s: %.9g vs %.9g", b, words, part.c_str(), a, a0);
          break;
        }
        // the first segment with a difference (segment 0's "prev" words hold the previous rep's last layer: skipped), every word of it
        for (size_t w = 0; w < pf.size() && w < pf0.size(); ++w) {
          const size_t seg = w / 11, f = w % 11;
          if (pf[w] == pf0[w] || (seg == 0 && f >= 3 && f <= 5)) continue;
          static const char* what[11] = {"streams", "router mails", "latent", "prev expert hidden", "prev per-pick outputs", "prev combined",
                                        "GDP output", "MQA output", "MQA queries", "MQA raw kv", "attn input"};
          sdiff += strf("; prefill segment %zu differs in:", seg);
          for (size_t k = seg * 11; k < seg * 11 + 11 && k < pf.size(); ++k)
            if (pf[k] != pf0[k] && !(seg == 0 && k % 11 >= 3 && k % 11 <= 5)) sdiff += strf(" %s", what[k % 11]);
          break;
        }
        int s = 0;
        while (s < n && lh[s] == lh0[s]) ++s;
        if (s == n) {
          std::printf("DET rep %d: identical%s\n", rep, (sdiff + adiff + pdiff).c_str());
          continue;
        }
        ++differ;
        std::string where = "no detlog";
        const size_t per_step = n ? dl.size() / static_cast<size_t>(n) : 0;
        if (per_step && dl.size() == dl0.size()) {
          for (size_t w = 0; w < dl.size(); ++w)
            if (dl[w] != dl0[w]) {
              static const char* what[4] = {"latent", "mail", "host bits", "host partials"};
              const size_t job = w / 4;
              where = strf("first detlog difference: step %zu, MoE layer %zu, %s", job / (per_step / 4), job % (per_step / 4), what[w % 4]);
              break;
            }
        }
        for (size_t b = 0; b < tp.size() && b < tp0.size(); ++b)
          if (tp[b] != tp0[b]) {
            where += strf("; step 0 taps: first differing block %zu", b);
            break;
          }
        std::printf("DET rep %d: DIFF from step %d (token %s) fnv1a %016llx; %s%s\n", rep, s, gen[s] == gen0[s] ? "same" : "differs",
                    static_cast<unsigned long long>(fnv1a(gen)), where.c_str(), sdiff.c_str());
      }
      std::printf("DET summary: %d of %d runs differ from run 0", differ, repeat - 1);
      if (det_state) std::printf("; prefill state differs in %d", state_differ);
      std::printf("\n");
      return differ ? 1 : 0;
    }

    // ckpt: state checkpoints (NcCore::ckpt_save / ckpt_restore, research/m5n/CACHE.md) against a fresh read. --fill N tokens (as bench),
    // --positions M = the checkpoint position (default N / 3 + 17: not a multiple of the 2048 chunk). Per case the state after the whole
    // prompt (GDP state, 3 conv ring slots, MQA / indexer cells: debug_state_bytes) and -n greedy tokens with their logits must be
    // bit-identical to a fresh read:
    //   1 restore: read M, save, step 17 other tokens (dirties state and cells), restore, read M..N
    //   3 reuse:   restore three times from the same slot (the checkpoint survives a restore)
    //   2 window:  read M, window of 4 tokens, accept 3 (a pending lazy replay), save (flushes it), dirty, restore == fresh read of M + 3
    // A mismatch is repeated against a second fresh read: the batched prefill's own run to run flake (SPEC.md Identity) is then told apart.
    if (mode == "ckpt") {
      if (n < 0) n = 24;
      const int M = positions != "last" ? std::stoi(positions) : fill / 3 + 17;
      if (fill + n + 32 > ctx) fail("ckpt: fill %d + %d tokens do not fit the context of %d", fill, n, ctx);
      if (core.ckpt_slots() < 2) fail("ckpt: needs RUE_M5N_CKPT >= 2 (have %d)", core.ckpt_slots());
      std::vector<int32_t> seq, other;
      uint64_t x = 0x9E3779B97F4A7C15ull;
      for (int i = 0; i < fill + 64; ++i) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        const int32_t r = static_cast<int32_t>(x % static_cast<uint64_t>(std::min(V, 32000)));
        seq.push_back(!ids.empty() ? ids[static_cast<size_t>(i) % ids.size()] : r);
        other.push_back(static_cast<int32_t>((x >> 20) % static_cast<uint64_t>(std::min(V, 32000))));
      }
      struct Out {
        std::vector<std::vector<uint8_t>> st;
        std::vector<int32_t> gen;
        std::vector<uint64_t> lh;
      };
      auto tail = [&](int32_t cur, Out& o) {
        o.st = core.debug_state_bytes();
        for (int i = 0; i < n; ++i) {
          o.gen.push_back(cur = core.step(cur, true, logits.data()));
          uint64_t h = 1469598103934665603ull;
          for (size_t k = 0; k < static_cast<size_t>(V) * 4; ++k) h = (h ^ reinterpret_cast<const uint8_t*>(logits.data())[k]) * 1099511628211ull;
          o.lh.push_back(h);
        }
      };
      // a fresh read of seq[0 .. P) and the tail from seq[P]
      auto fresh = [&](int P) {
        Out o;
        core.reset();
        core.prefill(seq.data(), P);
        tail(seq[static_cast<size_t>(P)], o);
        return o;
      };
      auto same = [&](const Out& a, const Out& b, std::string& why) {
        if (a.st.size() != b.st.size()) return why = "state block count", false;
        for (size_t i = 0; i < a.st.size(); ++i)
          if (a.st[i] != b.st[i]) {
            size_t j = 0;
            while (j < a.st[i].size() && j < b.st[i].size() && a.st[i][j] == b.st[i][j]) ++j;
            why = strf("state of block %zu differs at byte %zu of %zu", i, j, a.st[i].size());
            return false;
          }
        if (a.gen != b.gen) return why = "greedy tokens differ", false;
        if (a.lh != b.lh) return why = "logits differ", false;
        return true;
      };
      int bad = 0;
      auto verdict = [&](const char* name, const Out& got, int P) {
        std::string why;
        const Out ref = fresh(P);
        const bool ok = same(got, ref, why);
        std::string note;
        if (!ok) {   // the flake check: a second fresh read of the same prompt
          const Out ref2 = fresh(P);
          std::string why2;
          if (!same(ref, ref2, why2)) note = " (a second fresh read differs from the first: the batched prefill's own flake, SPEC.md Identity; retry)";
        }
        if (ok) std::printf("CKPT %-36s bit-identical to a fresh read (%zu state blocks, %d tokens and their logits)\n", name, got.st.size(), n);
        else std::printf("CKPT %-36s DIFFERS: %s%s\n", name, why.c_str(), note.c_str());
        if (!ok) ++bad;
      };
      {   // 1 restore
        core.reset();
        core.prefill(seq.data(), M);
        const double t0 = now_s();
        core.ckpt_save(0);
        const double t1 = now_s();
        for (int i = 0; i < 17; ++i) core.step(other[static_cast<size_t>(i)], false);
        const double t2 = now_s();
        core.ckpt_restore(0);
        const double t3 = now_s();
        std::printf("CKPT save %.2f ms, restore %.2f ms (%.1f MiB per checkpoint); position after restore %d (saved at %d)\n", (t1 - t0) * 1000.0,
                    (t3 - t2) * 1000.0, static_cast<double>(core.ckpt_slot_bytes()) / 1048576.0, core.pos(), M);
        if (core.pos() != M) fail("restore: position %d, expected %d", core.pos(), M);
        core.prefill(seq.data() + M, fill - M);
        Out o;
        tail(seq[static_cast<size_t>(fill)], o);
        verdict("1 restore + read the rest", o, fill);
      }
      {   // 3 restore three times from one slot
        core.reset();
        core.prefill(seq.data(), M);
        core.ckpt_save(0);
        for (int rep = 0; rep < 2; ++rep) {
          core.ckpt_restore(0);
          core.prefill(seq.data() + M, 300 + rep * 5);
          if (rep == 0) core.step(other[3], false);
        }
        core.ckpt_restore(0);
        core.prefill(seq.data() + M, fill - M);
        Out o;
        tail(seq[static_cast<size_t>(fill)], o);
        verdict("3 restore three times from one slot", o, fill);
      }
      {   // 2 window
        core.reset();
        core.prefill(seq.data(), M);
        int32_t am[8];
        bool ran = true;
        try {
          core.window(seq.data() + M, 4, am);
          core.accept(3);
        } catch (const std::exception& e) {
          std::printf("CKPT 2 window: not run (%s)\n", e.what());
          ran = false;
        }
        if (ran) {
          core.ckpt_save(1);
          if (core.pos() != M + 3) fail("window: position %d, expected %d", core.pos(), M + 3);
          for (int i = 0; i < 9; ++i) core.step(other[static_cast<size_t>(i)], false);
          core.ckpt_restore(1);
          Out a;
          tail(seq[static_cast<size_t>(M + 3)], a);
          verdict("2 window + accept 3 + save + restore", a, M + 3);
        }
      }
      std::printf("CKPT summary: %d case(s) differ\n", bad);
      return bad ? 1 : 0;
    }

    // wtest: verify windows (NcCore::window / accept) against step(): the logits of every kept column bit for bit, token hashes,
    // and the cost of a window of k columns. --fill P prompt tokens, -n N greedy tokens as the reference.
    if (mode == "wtest") {
      if (n < 0) n = 48;
      if (fill + n + 16 > ctx) fail("wtest: fill %d + %d tokens do not fit the context of %d", fill, n, ctx);
      std::vector<int32_t> seq;
      for (int i = 0; i < fill; ++i) seq.push_back(ids.empty() ? (i * 7919) % 30000 + 100 : ids[i % ids.size()]);
      auto lhash = [](const float* l, int nv) {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < nv; ++i) {
          uint32_t b;
          std::memcpy(&b, l + i, 4);
          h = (h ^ b) * 1099511628211ull;
        }
        return h;
      };
      // reference: step() one token at a time
      core.reset();
      core.prefill(seq.data(), fill - 1);
      core.reset_stats();
      std::vector<int32_t> gen;
      std::vector<uint64_t> refh;
      int32_t cur = seq.back();
      const double ts0 = now_s();
      for (int i = 0; i < n; ++i) {
        gen.push_back(cur = core.step(cur, true, logits.data()));
        refh.push_back(lhash(logits.data(), V));
      }
      const double step_ms = (now_s() - ts0) * 1000.0 / n;
      {   // the same again: is step() itself reproducible (tokens, logits bits)?
        for (int rep = 0; rep < static_cast<int>(env_long("RUE_WTEST_REREF", 2)); ++rep) {
          core.reset();
          core.prefill(seq.data(), fill - 1);
          int32_t c2 = seq.back();
          int tok_diff = -1, log_diff = -1;
          for (int i = 0; i < n; ++i) {
            const int32_t g2 = core.step(c2, true, logits.data());
            if (tok_diff < 0 && g2 != gen[i]) tok_diff = i;
            if (log_diff < 0 && lhash(logits.data(), V) != refh[i]) log_diff = i;
            c2 = gen[i];   // teacher-forced on the first run's tokens
          }
          std::printf("reference again (%d): first token difference at %d, first logits difference at %d (-1 = none)\n", rep, tok_diff, log_diff);
        }
      }
      std::printf("reference: %d greedy tokens, %.2f ms per step; fnv1a %016llx\n", n, step_ms, static_cast<unsigned long long>(fnv1a(gen)));
      int bad_total = 0;
      for (int k : {1, 2, 3, 4, 6, 8}) {
        if (env_long("RUE_WTEST_DBG", 0)) break;
        for (int variant = 0; variant < 2; ++variant) {   // 0: right drafts (all kept), 1: a wrong draft every few columns
          core.reset();
          core.prefill(seq.data(), fill - 1);
          core.reset_stats();
          std::vector<float> wl(static_cast<size_t>(k) * V);
          std::vector<int32_t> out;
          int bad = 0, windows = 0;
          uint64_t rng = 0x243F6A8885A308D3ull + static_cast<uint64_t>(k);
          int32_t c0 = seq.back();
          const double t0 = now_s();
          while (static_cast<int>(out.size()) < n) {
            const int i = static_cast<int>(out.size());
            const int kk = std::min(k, n - i);
            std::vector<int32_t> t(kk), am(kk);
            t[0] = c0;
            int wrong = kk;   // first column whose input token is a wrong draft
            for (int c = 1; c < kk; ++c) {
              t[c] = gen[i + c - 1];
              if (variant == 1) {
                rng ^= rng << 13, rng ^= rng >> 7, rng ^= rng << 17;
                if (rng % 3 == 0 && wrong == kk) {
                  t[c] = (t[c] + 1 + static_cast<int32_t>(rng >> 40) % 1000) % V;
                  wrong = c;
                }
              }
            }
            core.window(t.data(), kk, am.data(), wl.data());
            ++windows;
            // longest prefix: column c's output is right while t[1..c] are right; keep columns 0 .. a-1 with a = wrong (the
            // bonus is the output of column a - 1)
            int a = 0;
            for (int c = 0; c < kk; ++c) {
              if (c > 0 && t[c] != am[c - 1]) break;
              ++a;
            }
            for (int c = 0; c < a; ++c) {
              const bool ok = am[c] == gen[i + c] && lhash(wl.data() + static_cast<size_t>(c) * V, V) == refh[i + c];
              if (!ok) {
                if (bad < 5) std::printf("  k %d v%d: MISMATCH at token %d (column %d): card %d ref %d\n", k, variant, i + c, c, am[c], gen[i + c]);
                ++bad;
              }
              out.push_back(am[c]);
            }
            if (variant == 1 && a != wrong) {
              if (bad < 5) std::printf("  k %d v%d: kept %d columns, the first wrong draft is column %d\n", k, variant, a, wrong);
              ++bad;
            }
            core.accept(a);
            c0 = out.back();
          }
          const double ms = (now_s() - t0) * 1000.0;
          out.resize(n);
          const nc::NcTiming& tm = core.timing();
          std::printf("WTEST k %d %s: %d windows (%.2f kept per window), %.2f ms per window, %.2f ms per kept token; host workers %.2f ms "
                      "per window, mail wait %.2f ms per window; fnv1a %016llx %s, %d mismatches\n",
                      k, variant ? "mixed" : "right", windows, static_cast<double>(n) / windows, ms / windows, ms / n,
                      tm.hostmoe_ms / std::max(1, windows), tm.mail_ms / std::max(1, windows), static_cast<unsigned long long>(fnv1a(out)),
                      fnv1a(out) == fnv1a(gen) ? "same" : "DIFFERENT", bad);
          bad_total += bad;
        }
      }
      if (env_long("RUE_WTEST_DBG", 0)) {   // isolate: logits or not, window after window
        auto run_case = [&](const char* name, std::vector<std::pair<int, int>> plan, bool want_logits) {   // (columns, keep)
          core.reset();
          core.prefill(seq.data(), fill - 1);
          std::vector<float> wl(8 * static_cast<size_t>(V));
          int i = 0;
          int32_t c0 = seq.back();
          std::string res;
          for (auto [nc_, keep] : plan) {
            std::vector<int32_t> t(nc_), am(nc_);
            t[0] = c0;
            for (int c = 1; c < nc_; ++c) t[c] = gen[i + c - 1];
            core.window(t.data(), nc_, am.data(), want_logits ? wl.data() : nullptr);
            for (int c = 0; c < nc_; ++c) res += am[c] == gen[i + c] ? "+" : "-";
            res += " ";
            core.accept(keep);
            i += keep;
            c0 = gen[i - 1];
          }
          std::printf("WDBG %-28s logits %d: %s\n", name, want_logits ? 1 : 0, res.c_str());
        };
        {   // per block: column c of a window against step() of the same token (taps), three times
          core.set_taps(true);
          int nb = 0;
          while (core.tap_l_out(nb)) ++nb;
          const size_t TS = static_cast<size_t>(3) * 3072;
          for (int col : {0, 1}) {
            core.set_taps(false);
            core.reset();
            core.prefill(seq.data(), fill - 1);
            if (col == 1) core.step(seq.back(), true);
            core.set_taps(true);
            core.step(col == 1 ? gen[0] : seq.back(), true);
            std::vector<float> ref_taps;
            for (int b = 0; b < nb; ++b) ref_taps.insert(ref_taps.end(), core.tap_l_out(b), core.tap_l_out(b) + TS);
            for (int rep = 0; rep < 3; ++rep) {
              core.set_taps(false);
              core.reset();
              core.prefill(seq.data(), fill - 1);
              core.set_taps(true);
              int32_t t2[2] = {seq.back(), gen[0]}, am2[2];
              setenv("RUE_M5N_WTAP_COL", col ? "1" : "0", 1);
              core.window(t2, 2, am2);
              core.accept(1);
              int first = -1;
              double maxd = 0;
              for (int b = 0; b < nb && first < 0; ++b)
                for (size_t e = 0; e < TS; ++e)
                  if (std::memcmp(core.tap_l_out(b) + e, ref_taps.data() + b * TS + e, 4) != 0) {
                    first = b;
                    for (size_t f = 0; f < TS; ++f) maxd = std::max(maxd, std::fabs(static_cast<double>(core.tap_l_out(b)[f]) - ref_taps[b * TS + f]));
                    break;
                  }
              std::printf("WDBG taps column %d rep %d: first block that differs %d (max diff %.3g there); argmax %d %d\n", col, rep, first, maxd, am2[0], am2[1]);
            }
          }
          core.set_taps(false);
          unsetenv("RUE_M5N_WTAP_COL");
        }
        for (bool lg : {false, true}) {
          run_case("2", {{2, 2}}, lg);
          run_case("3", {{3, 3}}, lg);
          run_case("1,2", {{1, 1}, {2, 2}}, lg);
          run_case("2,2", {{2, 2}, {2, 2}}, lg);
          run_case("2k1,2", {{2, 1}, {2, 2}}, lg);
          run_case("4,4,4", {{4, 4}, {4, 4}, {4, 4}}, lg);
          run_case("8,8", {{8, 8}, {8, 8}}, lg);
        }
      }
      // a window, then plain steps (the pending replay folds into step), then a prefill (flush), then a window again
      {
        core.reset();
        core.prefill(seq.data(), fill - 1);
        std::vector<int32_t> out, am(4);
        int32_t t4[4] = {seq.back(), gen[0], gen[1], gen[2]};
        core.window(t4, 4, am.data());
        core.accept(2);   // seq.back(), gen[0] consumed: next input gen[1]
        out.push_back(am[0]);
        out.push_back(am[1]);
        int32_t c1 = am[1];
        for (int i = 2; i < 6; ++i) out.push_back(c1 = core.step(c1, true));
        std::printf("WTEST window then step: %s\n", std::equal(out.begin(), out.end(), gen.begin()) ? "same" : "DIFFERENT");
        if (!std::equal(out.begin(), out.end(), gen.begin())) ++bad_total;
      }
      {   // a window, then a prefill (the pending replay is flushed first), then a step
        core.reset();
        core.prefill(seq.data(), fill - 1);
        std::vector<int32_t> am(3);
        int32_t t3[3] = {seq.back(), gen[0], gen[1]};
        core.window(t3, 3, am.data());
        core.accept(3);
        const int32_t pf[2] = {gen[2], gen[3]};
        core.prefill(pf, 2);
        const int32_t o5 = core.step(gen[4], true);
        const bool ok = am[0] == gen[0] && am[1] == gen[1] && am[2] == gen[2] && o5 == gen[5];
        std::printf("WTEST window then prefill: %s\n", ok ? "same" : "DIFFERENT");
        if (!ok) ++bad_total;
      }
      std::printf("WTEST total mismatches %d\n", bad_total);
      return bad_total ? 1 : 0;
    }

    if (mode == "parity") {
      if (ids.empty()) fail("parity: no prompt ids");
      if (n < 0) n = 16;
      ref::nc::Options ro;
      ro.mode = ref::Mode::Float;
      ro.threads = threads > 0 ? threads : 8;
      ro.attn_threads = ro.threads;
      ro.n_ctx = ctx;
      auto R = ref::nc::Reference::load(model, ro);
      ref::nc::State st = R->new_state();
      std::vector<float> rl(V);
      // --ref2 MODE: the "card" column is a second CPU reference in MODE (how far two exact-arithmetic variants drift apart
      // on this model: the scale against which the card's Q8_0 + act32 error is judged)
      std::unique_ptr<ref::nc::Reference> R2;
      ref::nc::State st2;
      if (!ref2.empty()) {
        ref::nc::Options r2o = ro;
        r2o.mode = ref::parse_mode(ref2);
        R2 = ref::nc::Reference::load(model, r2o);
        st2 = R2->new_state();
      }
      auto card_step = [&](int32_t tok) -> int32_t {
        if (!R2) return core.step(tok, true, logits.data());
        R2->step(st2, tok, logits.data());
        return top2(logits.data(), V).a;
      };
      int agree = 0, total = 0;
      double max_err = 0, max_mag = 0, sum_err = 0, late_err = 0;
      for (size_t i = 0; i < ids.size(); ++i) {
        R->step(st, ids[i], rl.data());
        const int32_t g = card_step(ids[i]);
        const Top2 a = top2(rl.data(), V), b = top2(logits.data(), V);
        if (b.a != g) fail("position %zu: argmax kernel %d, host argmax of the card logits %d", i, g, b.a);
        double e = 0, m = 0;
        for (int k = 0; k < V; ++k) {
          e = std::max(e, static_cast<double>(std::fabs(rl[k] - logits[k])));
          m = std::max(m, static_cast<double>(std::fabs(rl[k])));
        }
        if (i == 2047 || i == 2048) std::printf("  pos %zu: max |logit diff| %.4f\n", i, e);
        if (i >= 2048) late_err = std::max(late_err, e);
        max_err = std::max(max_err, e);
        max_mag = std::max(max_mag, m);
        sum_err += e;
        ++total;
        if (a.a == b.a) {
          ++agree;
        } else {
          std::printf("  pos %zu: ref top-1 %d (gap %.4f to %d), card %d (gap %.4f); card logit of ref's top-1 %.4f\n", i, a.a,
                      a.la - a.lb, a.b, b.a, b.la - b.lb, logits[a.a]);
        }
      }
      std::printf("teacher-forced %d positions: top-1 agree %d / %d; max |logit diff| %.4f (mean of per-position max %.4f), "
                  "max |logit| %.2f\n",
                  total, agree, total, max_err, sum_err / std::max(1, total), max_mag);
      if (total > 2048) std::printf("  sparse attention region (pos >= 2048): max |logit diff| %.4f\n", late_err);
      // free-running greedy continuation from the same state on both
      std::vector<int32_t> ga, gb;
      int32_t ca = top2(rl.data(), V).a, cb = top2(logits.data(), V).a;
      int first_div = -1;
      for (int i = 0; i < n; ++i) {
        ga.push_back(ca);
        gb.push_back(cb);
        if (ca != cb && first_div < 0) first_div = i;
        if (first_div >= 0) break;
        R->step(st, ca, rl.data());
        cb = card_step(cb);
        ca = top2(rl.data(), V).a;
      }
      std::printf("greedy: %s", first_div < 0 ? "identical" : "first divergence at");
      if (first_div >= 0) std::printf(" %d (ref %d, card %d)", first_div, ga.back(), gb.back());
      std::printf(" over %zu tokens; card fnv1a %016llx\n", gb.size(), static_cast<unsigned long long>(fnv1a(gb)));
      print_stats(core, "card");
      return agree == total ? 0 : 1;
    }
    return usage();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-ncgpu: %s\n", e.what());
    return 1;
  }
}
