//   rue-mtpcatch --mode engine --draft none|mtp|dflash2|auto [--n N] [--gen G] [--text ...]
//       a whole engine (as `rue serve`): reads N tokens of the text twice (prefix reuse off), prints the set_prompt wall time and what every drafter's commit() cost the read, then greedy
//       generates G tokens and prints the token hash and the round statistics (tokens per round, drafts accepted / verified): the acceptance after the batched read against the old
//       path (RUE_PREFILL_MTP=off in the environment), and the answers with drafting against --draft none.
// rue-mtpcatch: the draft block's cache after a batched prompt read (GpuPrefill with the catch-up stages) against the old path (the same chunks, then
// MtpDrafter::commit's 8-row passes), and what the read costs with and without it.
//
//   rue-mtpcatch --mode cells [--n N] [--text FILE[,FILE...]] [--kv CELLS] [--chunk C]
//       reads the first N tokens of the text twice (same weights, same chunks, so the same residuals): (A) with the batched catch-up stages in the chunk plans, (B) without them and
//       with MtpDrafter::commit's passes of 8 rows after every chunk. Compares the block's K and V cells (f16 [cell][2][256]), the pooled keys, the raw index-key ring and h_keep:
//       relative error per cell (rms of the difference over the rms of B's cell), counts of identical cells. Exit 1 when a cell differs by more than --tol (default 2e-2, ~f16 resolution x
//       the float order of the products) or the rings / h_keep differ at all.
//   rue-mtpcatch --mode speed [--n N] [--text ...] [--reps R]
//       the time of the read: plain (no drafter work), batched catch-up (A), old passes (B); host and card time as the prefill stats see them.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <sstream>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"
#include "engine/api.hpp"
#include "engine/dflash2_drafter.hpp"
#include "engine/prefill_taps.hpp"
#include "engine/mtp_drafter.hpp"
#include "engine/round_loop.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("cannot read %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

float h2f(uint16_t h) {
  const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
  float v;
  if (e == 0) v = std::ldexp(float(m), -24);
  else if (e == 31) v = m ? NAN : INFINITY;
  else v = std::ldexp(float(m + 1024), int(e) - 25);
  return s ? -v : v;
}

struct Dump {
  std::vector<uint16_t> k, v, pooled, ring;
  std::vector<float> h;
  std::vector<uint16_t> tk;   // the trunk's own K cells of its last attention layer (a check that the trunk is the same in both reads)
};

Dump dump(MtpDrafter& d, uint32_t n, GpuCore& core) {
  Dump o;
  const MtpState& st = d.state_ref();
  o.k.resize(size_t(n) * 512);
  o.v.resize(size_t(n) * 512);
  o.pooled.resize(size_t(n / 4) * 128);
  o.ring.resize(37 * 128);
  st.kv_k.download(o.k.data(), o.k.size() * 2);
  st.kv_v.download(o.v.data(), o.v.size() * 2);
  st.pooled.download(o.pooled.data(), o.pooled.size() * 2);
  st.idx_raw.download(o.ring.data(), o.ring.size() * 2);
  o.h.resize(8192);
  d.download_h_keep(o.h.data());
  const vk::Allocation& tkv = core.seq().kv_k.back();
  o.tk.resize(size_t(n) * 512);
  tkv.download(o.tk.data(), o.tk.size() * 2);
  return o;
}

struct Cmp {
  double max_rel = 0, sum_rel = 0, p99 = 0;
  size_t rows = 0, identical = 0, worst = 0, first_bad = SIZE_MAX, nbad = 0;
};
Cmp compare_rows(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, size_t row_words, size_t nrows) {
  Cmp c;
  std::vector<double> rel;
  for (size_t r = 0; r < nrows; ++r) {
    double num = 0, den = 0;
    bool same = true;
    for (size_t i = 0; i < row_words; ++i) {
      const uint16_t x = a[r * row_words + i], y = b[r * row_words + i];
      if (x != y) same = false;
      const double dx = double(h2f(x)) - double(h2f(y)), dy = h2f(y);
      num += dx * dx;
      den += dy * dy;
    }
    const double e = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
    rel.push_back(e);
    c.sum_rel += e;
    c.identical += same;
    if (e > c.max_rel) { c.max_rel = e; c.worst = r; }
    if (e > 0.05) { ++c.nbad; if (c.first_bad == SIZE_MAX) c.first_bad = r; }
  }
  c.rows = nrows;
  std::sort(rel.begin(), rel.end());
  c.p99 = rel.empty() ? 0 : rel[size_t(0.99 * (rel.size() - 1))];
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string mode = "cells", text, draft = "none";
    uint32_t n = 5300, kv = 0, reps = 2, gen = 300, cut = 0;
    bool selfcheck = false, nomtp = false, warm = false;
    double tol = 2e-2;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string { if (i + 1 >= argc) fail("missing value after %s", a.c_str()); return argv[++i]; };
      if (a == "--mode") mode = next();
      else if (a == "--n") n = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--text") text = next();
      else if (a == "--kv") kv = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--reps") reps = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--tol") tol = std::stod(next());
      else if (a == "--draft") draft = next();
      else if (a == "--selfcheck") selfcheck = true;
      else if (a == "--warm") warm = true;
      else if (a == "--nomtp") nomtp = true;   // trunkdet: lay the prefill workspace out without the draft block's stages (as it was before the catch-up stages)
      else if (a == "--cut") cut = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--gen") gen = static_cast<uint32_t>(std::stoul(next()));
      else fail("usage: rue-mtpcatch --mode cells|speed [--n N] [--text FILE[,FILE]] [--kv CELLS] [--reps R] [--tol X]");
    }
    if (text.empty()) fail("--text FILE[,FILE...] is required (natural text, tokenised without a template)");
    if (mode == "engine") {
      EngineOptions eo;
      eo.context = 65536;
      eo.draft = draft;
      std::unique_ptr<Engine> eng = make_gpu_engine(eo);
      std::vector<int32_t> ids;
      {
        gguf::File mf = gguf::File::open(env_str("RUE_MODEL"));
        tok::Tokenizer tk = tok::Tokenizer::load(mf);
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
      const size_t m0 = ids.size();
      while (ids.size() < n) ids.push_back(ids[ids.size() % m0]);
      ids.resize(n);
      std::unique_ptr<Session> sess = eng->new_session();
      RoundLoop* rl = gpu_engine_rounds(*eng);
      for (int rep = 0; rep < 2; ++rep) {
        if (rl) rl->reset_stats();
        sess->set_prompt(ids, false, {});
        const RunStats rs = sess->stats();
        std::printf("read %d: %d tokens in %.1f ms (%.0f tok/s)", rep, rs.prompt_tokens, rs.prompt_ms, rs.prompt_tokens / (rs.prompt_ms / 1000.0));
        if (rl) std::printf("   commit() wall: mtp %.2f ms, dflash2 %.2f ms, copy %.2f ms", rl->stats().commit_us[draft::kMtp] / 1000.0, rl->stats().commit_us[draft::kDflash2] / 1000.0, rl->stats().commit_us[draft::kCopy] / 1000.0);
        std::printf("\n");
      }
      if (rl) rl->reset_stats();
      std::vector<int32_t> out;
      SamplingParams sp;   // greedy
      sess->generate(sp, static_cast<int>(gen), [&](std::span<const int32_t> t) { out.insert(out.end(), t.begin(), t.end()); return true; });
      uint64_t h = 1469598103934665603ull;
      for (int32_t t : out) { h ^= static_cast<uint64_t>(static_cast<uint32_t>(t)); h *= 1099511628211ull; }
      std::printf("generated %zu tokens, fnv %016llx, first: %d %d %d %d\n", out.size(), (unsigned long long)h, out.size() > 0 ? out[0] : -1, out.size() > 1 ? out[1] : -1, out.size() > 2 ? out[2] : -1, out.size() > 3 ? out[3] : -1);
      if (rl) std::printf("rounds %llu tokens %llu (%.3f per round) drafts verified %llu accepted %llu (%.3f)\n", (unsigned long long)rl->stats().rounds, (unsigned long long)rl->stats().tokens, rl->stats().tokens_per_round(),
                          (unsigned long long)rl->stats().drafts_verified, (unsigned long long)rl->stats().drafts_accepted,
                          rl->stats().drafts_verified ? double(rl->stats().drafts_accepted) / double(rl->stats().drafts_verified) : 0.0);
      return 0;
    }
    GpuCoreOptions go;
    go.kv_cells = kv ? kv : (n + 64 + 3) / 4 * 4;
    go.features = true;
    go.prefill_mtp = mode != "d2cells" && !nomtp;
    go.prefill_taps = mode == "d2cells";
    go.calibrate = false;
    GpuCore core(go);
    GpuPrefill& pf = core.prefill();
    MtpDrafterOptions mo;
    mo.verbose = false;
    MtpDrafter drafter(core, mo);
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
    if (ids.size() < n) {   // cycle the text (documents repeat; the drafter's cache does not care)
      const size_t m = ids.size();
      while (ids.size() < n) ids.push_back(ids[ids.size() % m]);
    }
    ids.resize(n);
    std::printf("text: %u tokens, kv %u cells, chunk %u, prefill workspace %.0f MiB\n", n, go.kv_cells, pf.capacity(), pf.workspace_bytes() / 1048576.0);

    // one read of the prompt: variant 0 = nothing for the drafter, 1 = batched catch-up stages (A), 2 = the old passes after every chunk (B)
    auto read = [&](int variant, uint32_t cut = 0) {   // cut > 0: two feeds, [0, cut) and [cut, n) (a prefix reused, a chunk that starts inside a block of four positions)
      core.reset_state();
      drafter.truncate(0);
      if (variant == 1) pf.attach_mtp(&drafter.model_ref(), &drafter.state_ref(), drafter.h_keep_address());
      else pf.detach_mtp();
      if (variant == 1) pf.mtp_next_h(drafter.prefill_begin(0));
      pf.chunk_hook = nullptr;
      if (variant != 0) {
        pf.chunk_hook = [&](uint32_t pos0, uint32_t m) {
          RowFeatures f;
          f.r_final = pf.final_residual_address();
          f.r_final_stride = GpuPrefill::kFinalResidualRowBytes;
          f.mtp_done = variant == 1;
          std::vector<uint32_t> t(ids.begin() + pos0, ids.begin() + pos0 + m);
          drafter.commit(pos0, t, f);
        };
      }
      const double t0 = now_s();
      uint32_t r = pf.feed(ids, 0, cut ? cut : n);
      if (cut && r == cut) {
        if (variant == 1) pf.mtp_next_h(drafter.prefill_begin(cut));
        r = pf.feed(ids, cut, n);
      }
      const double dt = now_s() - t0;
      pf.chunk_hook = nullptr;
      pf.mtp_next_h(0);
      if (r != n) fail("feed stopped at %u of %u", r, n);
      return dt;
    };

    if (mode == "cells") {
      // --warm: a throwaway read first, so that the two timed reads below start from the same memory state (the first read after the load starts on memory nothing has used; later reads start
      // on what the previous read left) and from warm pipelines and caches. It is no longer needed for the cells: the trunk's result does not depend on that memory (the sparse attention
      // kernel loads the value cells behind a chunk's last row as zero, and the poison tests cover it); it only makes the two read times comparable.
      if (warm) read(0, cut);
      const double ta = cut ? read(1, cut) : read(1);
      const Dump A = dump(drafter, n, core);
      const double tb = cut ? read(2, cut) : read(2);
      const Dump B = dump(drafter, n, core);
      if (cut) std::printf("(A read in two feeds, cut at %u)\n", cut);
      std::printf("read times: batched catch-up %.3f s, old passes %.3f s\n", ta, tb);
      if (selfcheck) {   // the trunk's own repeatability: the old path read again against itself
        read(2, cut);
        const Dump C = dump(drafter, n, core);
        double d2 = 0, n2 = 0;
        for (int i = 0; i < 8192; ++i) { d2 += double(C.h[i] - B.h[i]) * double(C.h[i] - B.h[i]); n2 += double(B.h[i]) * double(B.h[i]); }
        const Cmp k2 = compare_rows(C.k, B.k, 512, n);
        read(1, cut);   // the batched path once more, after the old path: the same trunk as the first batched read?
        const Dump D = dump(drafter, n, core);
        const Cmp tka = compare_rows(D.tk, A.tk, 512, n), tkb = compare_rows(D.tk, C.tk, 512, n);
        std::printf("order check: trunk K cells of A2 against A: identical %zu of %zu (max rel %.3e); against B2 (old path): identical %zu (max rel %.3e)\n", tka.identical, tka.rows, tka.max_rel, tkb.identical, tkb.max_rel);
        std::printf("selfcheck (old path twice): h_keep rel diff %.3e, K cells identical %zu of %zu, max rel %.3e\n", n2 > 0 ? std::sqrt(d2 / n2) : 0.0, k2.identical, k2.rows, k2.max_rel);
      }
      Cmp ck = compare_rows(A.k, B.k, 512, n), cv = compare_rows(A.v, B.v, 512, n);
      Cmp cp = compare_rows(A.pooled, B.pooled, 128, n / 4);
      Cmp cr = compare_rows(A.ring, B.ring, 128, 37);
      double hd = 0, hn = 0;
      for (int i = 0; i < 8192; ++i) { hd += double(A.h[i] - B.h[i]) * double(A.h[i] - B.h[i]); hn += double(B.h[i]) * double(B.h[i]); }
      auto line = [&](const char* name, const Cmp& c) {
        std::printf("%-14s rows %6zu  identical %6zu  max rel %.3e (row %zu)  p99 %.3e  mean %.3e", name, c.rows, c.identical, c.max_rel, c.worst, c.p99, c.rows ? c.sum_rel / c.rows : 0.0);
        if (c.nbad) std::printf("  [%zu rows above 0.05, first %zu]", c.nbad, c.first_bad);
        std::printf("\n");
      };
      line("K cells", ck);
      line("V cells", cv);
      line("pooled keys", cp);
      line("index ring", cr);
      line("TRUNK K L39", compare_rows(A.tk, B.tk, 512, n));
      std::printf("h_keep rel diff %.3e\n", hn > 0 ? std::sqrt(hd / hn) : 0.0);
      const bool ok = ck.max_rel <= tol && cv.max_rel <= tol && cp.max_rel <= tol && cr.max_rel <= tol && (hn > 0 ? std::sqrt(hd / hn) : 0.0) == 0.0;
      std::printf("%s (tolerance %.1e)\n", ok ? "PASS" : "FAIL", tol);
      return ok ? 0 : 1;
    }
    if (mode == "d2cells") {   // DFlash2: the K / V ring after the batched inject (prefill tap arrays, matrix-core products) against the old path (TapGather + 8-row passes)
      Dflash2DrafterOptions d2o;
      d2o.verbose = false;
      Dflash2Drafter d2(core, d2o);
      d2.warm();
      TapGather tg(core, pf);
      const uint32_t tap_from = n > 2048 ? n - 2048 : 0;
      auto run_variant = [&](bool batched) {
        core.reset_state();
        d2.truncate(0);
        d2.reset_timing();
        pf.chunk_hook = [&](uint32_t pos0, uint32_t m) {
          RowFeatures f;
          f.r_final = pf.final_residual_address();
          f.r_final_stride = GpuPrefill::kFinalResidualRowBytes;
          const uint32_t b0 = pos0 >= tap_from ? 0 : std::min(m, tap_from - pos0);
          auto ids_of = [&](uint32_t a, uint32_t b) { return std::vector<uint32_t>(ids.begin() + pos0 + a, ids.begin() + pos0 + b); };
          if (b0 > 0) {
            RowFeatures fs = f;
            fs.taps_skipped = true;
            d2.commit(pos0, ids_of(0, b0), fs);
          }
          if (b0 >= m) return;
          if (batched && m - b0 >= d2.batch_rows()) {
            RowFeatures fb = f;
            fb.taps_prefill = true;
            fb.taps_row0 = b0;
            d2.commit(pos0 + b0, ids_of(b0, m), fb);
            return;
          }
          for (uint32_t b = b0; b < m; b += TapGather::kMaxRows) {
            const uint32_t c = std::min<uint32_t>(TapGather::kMaxRows, m - b);
            RowFeatures fb = f;
            tg.copy(b, c);
            fb.taps = core.tap_address(0);
            fb.taps_stride = GpuCore::kTapSlotBytes;
            d2.commit(pos0 + b, ids_of(b, b + c), fb);
          }
        };
        const double t0 = now_s();
        pf.feed(ids, 0, n);
        const double dt = now_s() - t0;
        pf.chunk_hook = nullptr;
        std::printf("%s inject: read %.4f s, commit wall %.2f ms (card %.2f ms, %llu passes)\n", batched ? "batched" : "old", dt, d2.timing().commit_us / 1000.0, d2.timing().commit_gpu_us / 1000.0, (unsigned long long)d2.timing().passes);
        std::vector<uint16_t> ring(5u << 20);   // K layers then V layers: 10 MiB of f16
        d2.drafter().ring_arena().download(0, ring.data(), ring.size() * 2);
        return ring;
      };
      const std::vector<uint16_t> A = run_variant(true), B = run_variant(false);
      const uint32_t first = n > 2048 ? n - 2048 : 0;
      for (int kv = 0; kv < 2; ++kv) {
        std::vector<uint16_t> a, b;
        for (uint32_t l = 0; l < 5; ++l)
          for (uint32_t pos = first; pos < n; ++pos) {
            const size_t off = size_t(kv) * 5 * (1u << 19) + size_t(l) * (1u << 19) + size_t(pos & 2047u) * 256;
            a.insert(a.end(), A.begin() + off, A.begin() + off + 256);
            b.insert(b.end(), B.begin() + off, B.begin() + off + 256);
          }
        const Cmp c = compare_rows(a, b, 256, a.size() / 256);
        std::printf("DFlash2 %s ring cells (%zu): identical %zu, max rel %.3e, p99 %.3e, mean %.3e\n", kv ? "V" : "K", c.rows, c.identical, c.max_rel, c.p99, c.rows ? c.sum_rel / c.rows : 0.0);
      }
      return 0;
    }
    if (mode == "trunkdet") {   // the trunk alone (no drafter work at all): is a second read of the same two feeds identical to the first?
      std::vector<Dump> d;
      for (int i = 0; i < 3; ++i) {
        read(0, cut);
        d.push_back(dump(drafter, n, core));
      }
      for (int i = 1; i < 3; ++i) {
        const Cmp c = compare_rows(d[i].tk, d[0].tk, 512, n);
        std::printf("trunk K cells, read %d against read 0 (cut %u): identical %zu of %zu, max rel %.3e%s\n", i, cut, c.identical, c.rows, c.max_rel, c.nbad ? strf("  [first bad row %zu]", c.first_bad).c_str() : "");
      }
      return 0;
    }
    if (mode == "stages") {   // debugging: a parity-mode prefill (one submit per stage) with the stage names printed as they finish (find the stage of a device fault)
      PrefillOptions po;
      po.chunk = 512;
      po.parity = true;
      po.mtp = true;
      po.verbose = false;
      GpuPrefill pp(core, po);
      pp.attach_mtp(&drafter.model_ref(), &drafter.state_ref(), drafter.h_keep_address());
      pp.mtp_next_h(drafter.prefill_begin(0));
      std::fprintf(stderr, "addresses: h_keep %llx  R2 %llx (+%llx)  kv_k %llx  kv_v %llx  idx_raw %llx  pooled %llx\n", (unsigned long long)drafter.h_keep_address(), (unsigned long long)pp.final_residual_address(),
                   (unsigned long long)(512ull * 32768), (unsigned long long)drafter.state_ref().kv_k.address, (unsigned long long)drafter.state_ref().kv_v.address,
                   (unsigned long long)drafter.state_ref().idx_raw.address, (unsigned long long)drafter.state_ref().pooled.address);
      pp.stage_hook = [&](uint32_t pos0, uint32_t T, const std::string& st, Workspace&) {
        if (st.rfind("L40", 0) == 0 || st.rfind("L39", 0) == 0) { std::fprintf(stderr, "stage done: pos0 %u T %u %s\n", pos0, T, st.c_str()); std::fflush(stderr); }
      };
      core.reset_state();
      pp.feed(ids, 0, n);
      std::printf("stages: fed %u tokens\n", n);
      return 0;
    }
    if (mode == "speed") {
      read(0);   // warm
      for (uint32_t r = 0; r < reps; ++r) {
        const double t0 = read(0), t1 = read(1), t2 = read(2);
        std::printf("rep %u: plain read %.4f s (%.0f tok/s)  batched catch-up %.4f s (%.0f tok/s, %+.2f %%)  old passes %.4f s (%.0f tok/s, %+.2f %%)\n", r, t0, n / t0, t1, n / t1,
                    (t1 / t0 - 1) * 100, t2, n / t2, (t2 / t0 - 1) * 100);
      }
      return 0;
    }
    fail("unknown mode %s", mode.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-mtpcatch: %s\n", e.what());
    return 2;
  }
}
