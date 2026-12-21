// rue-kvab: the 8-bit attention cache against the f16 cache on the same tokens, teacher-forced: the logits of every position after the read, as KL(f16 || q8) and top-1 agreement.
// A smoke measurement of the build, not the quality study: one text, a few thousand positions. Two cores one after the other (the card holds one), the f16 logits are kept on the host as f16.
//   rue-kvab --text FILE[,FILE] [--feed N] [--steps M] [--cells C]
//   rue-kvab --served code,think [--gen N]   the two short served prompts (the token ids of the campaign prompts, src/engine/data/mtp_*_gen.json): the f16 core reads the prompt with decode steps and
//            generates N greedy tokens, the 8-bit core is teacher-forced on that sequence; KL(f16 || q8) over the prompt and the generated positions, and at the first position where the greedy
//            tokens differ the top-5 of both with the margins
//   rue-kvab --text FILE --kv FORMAT [--control] ...   FORMAT (default q8-norot, the 8-bit cache of the branch tune/kv8) against f16; --control adds a third run, f16 again with the first N - 1 tokens read by decode steps
//            instead of the batched read (the model's noise floor: another float order, nothing else): read the KL of FORMAT against it
//   --feed N    the first N - 1 tokens are read with the batched prompt read (pf_kv / pf_attn2 write and read the cache), then --steps decode steps with the logits head follow (default N = 0: decode steps only)
//   --steps M   positions compared (default 1,500); --cells C  the context of both cores (default feed + steps + 16, at most 65,536)
// The text is repeated up to the length needed. Positions below 2,051 use the dense attention plan, from 2,051 on the indexer plan; the report splits the two.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"
#include "kernels/kernel.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {
std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Run {
  std::vector<std::vector<uint16_t>> logits;   // [step][vocab] f16
  std::vector<uint32_t> top1;
  double read_s = 0, step_s = 0;
};

Run run(const std::string& mode, uint32_t cells, const std::vector<int32_t>& ids, uint32_t feed, uint32_t steps, bool batched = true) {
  GpuCoreOptions go;
  go.kv_cells = cells;
  go.kv = mode;
  go.calibrate = false;
  go.verbose = false;
  GpuCore core(go);
  Run r;
  const double t0 = now_s();
  uint32_t pos = 0;
  if (feed > 1 && batched) {
    GpuPrefill& pf = core.prefill();
    if (pf.feed(ids, 0, feed - 1) != feed - 1) fail("the batched read stopped early");
    pos = feed - 1;
  } else if (feed > 1) {   // the control: the same tokens read by decode steps (another float order)
    for (uint32_t i = 0; i + 1 < feed; ++i) core.step(static_cast<uint32_t>(ids[i]), HeadMode::None);
    pos = feed - 1;
  }
  r.read_s = now_s() - t0;
  const double t1 = now_s();
  for (uint32_t i = 0; i < steps; ++i) {
    core.step(static_cast<uint32_t>(ids[pos + i]), HeadMode::Logits);
    const std::vector<float> lg = core.read_logits();
    std::vector<uint16_t> h(lg.size());
    uint32_t best = 0;
    for (size_t j = 0; j < lg.size(); ++j) {
      h[j] = kernels::f32_to_f16(lg[j]);
      if (lg[j] > lg[best]) best = static_cast<uint32_t>(j);
    }
    r.logits.push_back(std::move(h));
    r.top1.push_back(best);
  }
  r.step_s = now_s() - t1;
  std::printf("  %s cache (%u cells): read %.1f s, %u decode steps with logits %.1f s\n", kv_format_name(core.kv_format()).c_str(), cells, r.read_s, steps, r.step_s);
  return r;
}

std::string data_dir() {
  const std::string src = env_str("RUE_SRC");
  return (src.empty() ? std::string("src/engine/data") : src + "/src/engine/data");
}
std::vector<int32_t> json_ids(const std::string& js, const char* key) {
  const size_t k = js.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("no key %s", key);
  const size_t a = js.find('[', k), b = js.find(']', a);
  std::vector<int32_t> v;
  for (size_t i = a + 1; i < b;) {
    if (js[i] >= '0' && js[i] <= '9') {
      int32_t x = 0;
      while (i < b && js[i] >= '0' && js[i] <= '9') x = x * 10 + (js[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}

// full-vocabulary KL(p || q) of two logit rows (f16 as stored), double precision
double kl_rows(const std::vector<uint16_t>& x, const std::vector<uint16_t>& y) {
  double mx = -1e300, my = -1e300;
  for (size_t j = 0; j < x.size(); ++j) { mx = std::max<double>(mx, kernels::f16_to_f32(x[j])); my = std::max<double>(my, kernels::f16_to_f32(y[j])); }
  double zx = 0, zy = 0;
  for (size_t j = 0; j < x.size(); ++j) { zx += std::exp(kernels::f16_to_f32(x[j]) - mx); zy += std::exp(kernels::f16_to_f32(y[j]) - my); }
  double kl = 0;
  for (size_t j = 0; j < x.size(); ++j) {
    const double lp = kernels::f16_to_f32(x[j]) - mx - std::log(zx), lq = kernels::f16_to_f32(y[j]) - my - std::log(zy);
    const double p = std::exp(lp);
    if (p > 1e-12) kl += p * (lp - lq);
  }
  return kl;
}

// the logits (as f16) after every token of `ids`, in decode steps; then `gen` greedy tokens appended to ids (gen = 0: teacher-forced on ids as given)
// feed_n > 1: the first feed_n - 1 tokens are read by the batched prompt read (empty rows stand for their logits), as `rue serve` reads a prompt of 16 tokens or more
std::vector<std::vector<uint16_t>> decode_logits(GpuCore& core, std::vector<int32_t>& ids, uint32_t gen, size_t feed_n = 0) {
  core.reset_state();
  std::vector<std::vector<uint16_t>> out;
  const size_t n0 = ids.size();
  size_t start = 0;
  if (feed_n > 1) {
    if (core.prefill().feed(ids, 0, static_cast<uint32_t>(feed_n - 1)) != feed_n - 1) fail("the batched read stopped early");
    out.assign(feed_n - 1, {});
    start = feed_n - 1;
  }
  for (size_t i = start; i < n0 + gen; ++i) {
    core.step(static_cast<uint32_t>(ids[i]), HeadMode::Logits);
    const std::vector<float> lg = core.read_logits();
    std::vector<uint16_t> h(lg.size());
    uint32_t best = 0;
    for (size_t j = 0; j < lg.size(); ++j) {
      h[j] = kernels::f32_to_f16(lg[j]);
      if (lg[j] > lg[best]) best = static_cast<uint32_t>(j);
    }
    out.push_back(std::move(h));
    if (i + 1 == ids.size() && i + 1 < n0 + gen) ids.push_back(static_cast<int32_t>(best));   // the greedy continuation
  }
  return out;
}


// quantise and dequantise one head of 256 values in groups of G (the scale as the 8-bit cache's: f16(amax / 127), q = round(x / d)); G = 32 is exactly kernels/support/kv_q8.hpp
void qdq_head(float* x, uint32_t G, float levels = 127.f) {
  for (uint32_t o = 0; o < 256; o += G) {
    if (G == 32 && levels == 127.f) {
      int8_t q[32];
      const uint16_t sb = kernels::kv8::quant_group(x + o, q);
      for (uint32_t i = 0; i < 32; ++i) x[o + i] = kernels::kv8::dequant_f32(q[i], sb);
    } else {
      float amax = 0;
      for (uint32_t i = 0; i < G; ++i) amax = std::max(amax, std::fabs(x[o + i]));
      const float d = kernels::f16_to_f32(kernels::f32_to_f16(amax / levels));
      for (uint32_t i = 0; i < G; ++i) x[o + i] = d > 0 ? std::min(levels, std::max(-levels, std::nearbyint(x[o + i] / d))) * d : 0.f;
    }
  }
}

// the f16 core with every new cell replaced by its quantised-dequantised value right after its step (K and / or V, all layers): what an ideal 8-bit cache would hold, except that the
// token's own cell is read unquantised by its own step
std::vector<std::vector<uint16_t>> emulate(GpuCore& core, const std::vector<int32_t>& ids, bool doK, bool doV, uint32_t G, float levels) {
  core.reset_state();
  std::vector<std::vector<uint16_t>> out;
  SeqState& s = core.seq();
  for (size_t i = 0; i < ids.size(); ++i) {
    core.step(static_cast<uint32_t>(ids[i]), HeadMode::Logits);
    const std::vector<float> lg = core.read_logits();
    std::vector<uint16_t> h(lg.size());
    for (size_t j = 0; j < lg.size(); ++j) h[j] = kernels::f32_to_f16(lg[j]);
    out.push_back(std::move(h));
    for (int kv = 0; kv < 2; ++kv) {
      if ((kv == 0 && !doK) || (kv == 1 && !doV)) continue;
      for (size_t l = 0; l < s.kv_k.size(); ++l) {
        const vk::Allocation& a = kv ? s.kv_v[l] : s.kv_k[l];
        uint16_t c[512];
        a.download(c, sizeof c, i * 1024);
        float x[512];
        for (int e = 0; e < 512; ++e) x[e] = kernels::f16_to_f32(c[e]);
        qdq_head(x, G, levels);
        qdq_head(x + 256, G, levels);
        for (int e = 0; e < 512; ++e) c[e] = kernels::f32_to_f16(x[e]);
        a.upload(c, sizeof c, i * 1024);
      }
    }
  }
  return out;
}

// the cells of one run: [kv][layer] -> f16 [n][2][256]
using Cells = std::vector<std::vector<std::vector<uint16_t>>>;
Cells read_cells(GpuCore& core, size_t n) {
  Cells c(2);
  for (size_t l = 0; l < core.seq().kv_k.size(); ++l) {
    c[0].push_back(kv_read_f16(core.seq().kv_k[l], core.kv_format().k, 0, n));
    c[1].push_back(kv_read_f16(core.seq().kv_v[l], core.kv_format().v, 0, n));
  }
  return c;
}

struct Top { uint32_t id; float l; };
std::vector<Top> top5(const std::vector<uint16_t>& h) {
  std::vector<Top> v;
  for (size_t j = 0; j < h.size(); ++j) v.push_back({static_cast<uint32_t>(j), kernels::f16_to_f32(h[j])});
  std::partial_sort(v.begin(), v.begin() + 5, v.end(), [](const Top& a, const Top& b) { return a.l > b.l || (a.l == b.l && a.id < b.id); });
  v.resize(5);
  return v;
}

std::string g_kv = "q8-norot";   // the cache format of the second core of --served (--kv)

// --cellstats: the f16 cache of a real text after the batched read: per attention layer the distribution of the largest magnitude of the 16-dim groups of K and V (as stored, and after the
// rotation of the cache formats), the mean of amax / rms of the 32-dim groups, and how many 16-dim groups an NVFP4 scale cannot hold (amax < 5.9e-3: the UE4M3 scale flushes to zero)
int cellstats(const std::string& text, uint32_t feed) {
  gguf::File wf = gguf::File::open(env_str("RUE_MODEL"));
  tok::Tokenizer tk = tok::Tokenizer::load(wf);
  std::string all;
  for (size_t a = 0; a <= text.size();) { size_t b = text.find(',', a); if (b == std::string::npos) b = text.size(); all += slurp(text.substr(a, b - a)) + "\n"; a = b + 1; }
  std::vector<int32_t> ids = tk.encode(all, false);
  if (ids.size() < feed) fail("only %zu tokens", ids.size());
  GpuCoreOptions go;
  go.kv_cells = (feed + 16 + 3) / 4 * 4;
  go.kv = "f16";
  go.calibrate = false;
  go.verbose = false;
  GpuCore core(go);
  if (core.prefill().feed(ids, 0, feed) != feed) fail("the batched read stopped early");
  std::printf("f16 cache after %u tokens of %s: groups of 16 dims, amax percentiles (1 %% / 10 %% / 50 %% / 90 %%), fraction below the NVFP4 floor 5.9e-3, mean amax / rms of 32-dim groups\n", feed, text.c_str());
  std::printf("  layer kv   as stored: p1 p10 p50 p90     | floor %% | a/r  || rotated (K: 256, V: 64): p1 p10 p50 p90 | floor %% | a/r\n");
  for (size_t l = 0; l < core.seq().kv_k.size(); ++l)
    for (int kv = 0; kv < 2; ++kv) {
      const std::vector<uint16_t> c = kv_read_f16(kv ? core.seq().kv_v[l] : core.seq().kv_k[l], kernels::kvf::F16, 0, feed);
      std::vector<float> x(c.size()), r(c.size());
      for (size_t i = 0; i < c.size(); ++i) x[i] = kernels::f16_to_f32(c[i]);
      r = x;
      for (size_t h = 0; h < feed * 2; ++h) { if (kv) kernels::kvf::rotate_v(&r[h * 256]); else kernels::kvf::rotate_k(&r[h * 256]); }
      auto stat = [&](const std::vector<float>& v, double* pc, double* floor, double* ar) {
        std::vector<double> am;
        double ars = 0;
        size_t groups = 0, low = 0;
        for (size_t g = 0; g * 16 < v.size(); ++g) {
          double m = 0;
          for (int e = 0; e < 16; ++e) m = std::max(m, double(std::fabs(v[g * 16 + e])));
          am.push_back(m);
          low += m < 5.9e-3;
        }
        for (size_t g = 0; g * 32 < v.size(); ++g) {
          double m = 0, ss = 0;
          for (int e = 0; e < 32; ++e) { m = std::max(m, double(std::fabs(v[g * 32 + e]))); ss += double(v[g * 32 + e]) * v[g * 32 + e]; }
          if (ss > 0) { ars += m / std::sqrt(ss / 32); ++groups; }
        }
        std::sort(am.begin(), am.end());
        for (int k = 0; k < 4; ++k) pc[k] = am[static_cast<size_t>(std::array<double, 4>{0.01, 0.10, 0.50, 0.90}[k] * (am.size() - 1))];
        *floor = 100.0 * low / am.size();
        *ar = groups ? ars / groups : 0;
      };
      double p0[4], p1[4], f0, f1, a0, a1;
      stat(x, p0, &f0, &a0);
      stat(r, p1, &f1, &a1);
      // the first cell (the attention sink, position 0): its largest magnitude and rms against the median cell's, as stored and rotated
      auto cellmax = [&](const std::vector<float>& v, size_t cell) { double m = 0, ss = 0; for (int e = 0; e < 512; ++e) { m = std::max(m, double(std::fabs(v[cell * 512 + e]))); ss += double(v[cell * 512 + e]) * v[cell * 512 + e]; } return std::array<double, 2>{m, std::sqrt(ss / 512)}; };
      const auto c0 = cellmax(x, 0), c1 = cellmax(x, 1), r0 = cellmax(r, 0);
      std::printf("  %2zu    %c    %8.4f %8.4f %8.4f %8.4f | %6.2f | %5.2f || %8.4f %8.4f %8.4f %8.4f | %6.2f | %5.2f   cell 0: max %.2f rms %.2f (rotated: max %.2f rms %.2f), cell 1: max %.2f rms %.2f\n", l, kv ? 'V' : 'K', p0[0], p0[1], p0[2], p0[3], f0, a0, p1[0], p1[1], p1[2], p1[3], f1, a1,
                  c0[0], c0[1], r0[0], r0[1], c1[0], c1[1]);
    }
  return 0;
}

int served(const std::string& names, uint32_t gen) {
  std::vector<std::string> list;
  for (size_t a = 0; a <= names.size();) { size_t b = names.find(',', a); if (b == std::string::npos) b = names.size(); if (b > a) list.push_back(names.substr(a, b - a)); a = b + 1; }
  std::vector<std::vector<int32_t>> seq(list.size());
  std::vector<size_t> nprompt(list.size());
  for (size_t k = 0; k < list.size(); ++k) {
    seq[k] = json_ids(slurp(data_dir() + "/mtp_" + list[k] + "_gen.json"), "prompt_ids");
    nprompt[k] = seq[k].size();
  }
  // [variant][prompt][position]: variant 0 = decode steps only, 1 = batched prompt read then decode steps
  std::vector<Cells> CA(list.size()), CB(list.size());
  std::vector<std::vector<std::pair<std::string, std::vector<std::vector<uint16_t>>>>> EM(list.size());
  std::vector<std::vector<std::vector<std::vector<uint16_t>>>> LA(2, std::vector<std::vector<std::vector<uint16_t>>>(list.size())), LB = LA;
  gguf::File wf = gguf::File::open(env_str("RUE_MODEL"));
  tok::Tokenizer tk = tok::Tokenizer::load(wf);
  for (int pass = 0; pass < 2; ++pass) {
    GpuCoreOptions go;
    go.kv_cells = 1024;
    go.kv = pass == 0 ? "f16" : g_kv;
    go.calibrate = false;
    go.verbose = false;
    GpuCore core(go);
    std::printf("%s cache: %u cells\n", kv_format_name(core.kv_format()).c_str(), core.capacity());
    for (size_t k = 0; k < list.size(); ++k)
      for (int v = 0; v < 2; ++v) {
        auto& dst = pass == 0 ? LA[v][k] : LB[v][k];
        dst = decode_logits(core, seq[k], pass == 0 && v == 0 ? gen : 0, v == 1 ? nprompt[k] : 0);
        if (v == 0) (pass == 0 ? CA[k] : CB[k]) = read_cells(core, seq[k].size());
        if (pass == 0 && v == 0) {
          struct E { const char* name; bool k, v; uint32_t g; float levels; };
          for (const E& e : {E{"K and V, groups of 32, +-127 (the 8-bit cache)", true, true, 32, 127.f}, E{"K only, groups of 32, +-127", true, false, 32, 127.f}, E{"V only, groups of 32, +-127", false, true, 32, 127.f},
                             E{"K and V, groups of 16, +-127", true, true, 16, 127.f}, E{"K and V, groups of 8, +-127", true, true, 8, 127.f},
                             E{"K and V, groups of 32, +-1023 (11 bits)", true, true, 32, 1023.f}, E{"K and V, groups of 32, +-8191 (14 bits)", true, true, 32, 8191.f}})
            EM[k].push_back({e.name, emulate(core, seq[k], e.k, e.v, e.g, e.levels)});
        }
        // pass 0, variant 0 generated the sequence (seq[k] is now prompt + gen); the other three runs are teacher-forced on it. Variant 1 of pass 0 needs the length it had before: it is
        // given the whole sequence with gen = 0, which is what the 8-bit core gets as well.
      }
  }
  for (size_t k = 0; k < list.size(); ++k)
    for (int v = 0; v < 2; ++v) {
      const auto& A = LA[v][k];
      const auto& B = LB[v][k];
      std::printf("== prompt '%s' (%zu prompt tokens, %zu generated by the f16 core, teacher-forced on both), %s\n", list[k].c_str(), nprompt[k], seq[k].size() - nprompt[k], v ? "prompt read in one batch, then decode steps" : "decode steps only");
      auto ok = [&](size_t i) { return i < A.size() && !A[i].empty() && !B[i].empty(); };
      auto stats = [&](const char* nm, size_t lo, size_t hi) {
        std::vector<double> kl;
        uint32_t agree = 0;
        for (size_t i = lo; i < hi && i < A.size(); ++i) {
          if (!ok(i)) continue;
          kl.push_back(kl_rows(A[i], B[i]));
          agree += top5(A[i])[0].id == top5(B[i])[0].id;
        }
        if (kl.empty()) return;
        double m = 0, mx = 0;
        for (double x : kl) { m += x; mx = std::max(mx, x); }
        std::sort(kl.begin(), kl.end());
        std::printf("  %-34s %4zu positions: mean KL %.3e, median %.3e, p99 %.3e, max %.3e; greedy top-1 agreement %u of %zu\n", nm, kl.size(), m / kl.size(), kl[kl.size() / 2], kl[static_cast<size_t>(0.99 * (kl.size() - 1))], mx, agree, kl.size());
      };
      stats("prompt positions (0 .. n-2)", 0, nprompt[k] - 1);
      stats("generated positions (n-1 ..)", nprompt[k] - 1, A.size());
      for (size_t i = 0; i < A.size(); ++i) {
        if (!ok(i)) continue;
        const auto ta = top5(A[i]), tb = top5(B[i]);
        if (ta[0].id == tb[0].id) continue;
        std::printf("  first top-1 difference at position %zu (%s): f16 margin %.4f, q8 margin %.4f, KL %.3e\n", i, i + 1 < nprompt[k] ? "inside the prompt" : strf("generated token %zu", i + 1 - nprompt[k]).c_str(), ta[0].l - ta[1].l, tb[0].l - tb[1].l, kl_rows(A[i], B[i]));
        auto show = [&](const char* nm, const std::vector<Top>& t, const std::vector<uint16_t>& other) {
          std::printf("    %s top-5:", nm);
          for (const Top& e : t) std::printf("  %u '%s' %.3f (other engine's logit %.3f)", e.id, tk.decode(std::vector<int32_t>{static_cast<int32_t>(e.id)}).c_str(), static_cast<double>(e.l), static_cast<double>(kernels::f16_to_f32(other[e.id])));
          std::printf("\n");
        };
        show("f16", ta, B[i]);
        show("q8 ", tb, A[i]);
        break;
      }
    }

  // ---- where does the difference come from: per-position KL of the first positions, the f16 core with emulated quantisation, the cells themselves ----
  for (size_t k = 0; k < list.size(); ++k) {
    const auto& A = LA[0][k];
    const auto& B = LB[0][k];
    std::printf("== prompt '%s': KL(f16 || 8-bit) per position, first 16:", list[k].c_str());
    for (size_t i = 0; i < 16 && i < A.size(); ++i) std::printf(" %.3f", kl_rows(A[i], B[i]));
    std::printf("\n");
    auto agg = [&](const std::vector<std::vector<uint16_t>>& X, const std::vector<std::vector<uint16_t>>& Y, size_t lo, size_t hi, double* mean, uint32_t* agree) {
      double m = 0;
      uint32_t ag = 0, n = 0;
      for (size_t i = lo; i < hi && i < X.size(); ++i) { m += kl_rows(X[i], Y[i]); ag += top5(X[i])[0].id == top5(Y[i])[0].id; ++n; }
      *mean = n ? m / n : 0;
      *agree = ag;
      return n;
    };
    std::printf("   emulation in the f16 core (each new cell quantised and dequantised on the host right after its step):\n");
    std::printf("   %-44s | KL vs f16: prompt / generated | top-1 gen | KL(8-bit core || emulation) generated\n", "");
    for (const auto& e : EM[k]) {
      double mp, mg, mq;
      uint32_t ap, ag, aq;
      agg(A, e.second, 0, nprompt[k] - 1, &mp, &ap);
      const size_t ng = agg(A, e.second, nprompt[k] - 1, A.size(), &mg, &ag);
      agg(B, e.second, nprompt[k] - 1, A.size(), &mq, &aq);
      std::printf("   %-44s | %.3e / %.3e | %3u of %zu | %.3e\n", e.first.c_str(), mp, mg, ag, ng, mq);
    }
    {   // the control: the same f16 core, prompt read by decode steps against prompt read in one batch (the float order of the products differs, nothing else)
      double mg;
      uint32_t ag;
      const size_t ng = agg(A, LA[1][k], nprompt[k] - 1, A.size(), &mg, &ag);
      std::printf("   %-44s | %-9s %.3e | %3u of %zu |   (control: f16 decode steps against f16 with the batched read)\n", "f16 decode-only || f16 batched read", "", mg, ag, ng);
      double mq;
      uint32_t aq;
      agg(B, LB[1][k], nprompt[k] - 1, A.size(), &mq, &aq);
      std::printf("   %-44s | %-9s %.3e | %3u of %zu |   (the 8-bit core: decode-only against batched read)\n", "q8 decode-only || q8 batched read", "", mq, aq, ng);
    }
    {
      double mp, mg;
      uint32_t ap, ag;
      agg(A, B, 0, nprompt[k] - 1, &mp, &ap);
      const size_t ng = agg(A, B, nprompt[k] - 1, A.size(), &mg, &ag);
      std::printf("   %-44s | %.3e / %.3e | %3u of %zu |\n", "the 8-bit engine (for comparison)", mp, mg, ag, ng);
    }
    // the cells: dequantised 8-bit cache against the f16 cache, same tokens
    std::printf("   cells of the 8-bit cache against the f16 cache (positions 0 .. %zu): rms of the difference / rms of the f16 cells, and the largest |difference| / amax of its 32-group\n", seq[k].size() - 1);
    for (int kv = 0; kv < 2; ++kv)
      for (size_t l = 0; l < CA[k][kv].size(); l += (l == 0 || l + 2 >= CA[k][kv].size()) ? 1 : 3) {
        const auto& a = CA[k][kv][l];
        const auto& b = CB[k][kv][l];
        double num = 0, den = 0, worst = 0, ratio_sum = 0;
        size_t groups = 0, outl = 0;
        for (size_t g = 0; g * 32 < a.size(); ++g) {
          double amax = 0, ss = 0;
          for (int e = 0; e < 32; ++e) { const double v = kernels::f16_to_f32(a[g * 32 + e]); amax = std::max(amax, std::fabs(v)); ss += v * v; }
          for (int e = 0; e < 32; ++e) {
            const double v = kernels::f16_to_f32(a[g * 32 + e]), w = kernels::f16_to_f32(b[g * 32 + e]);
            num += (v - w) * (v - w);
            den += v * v;
            if (amax > 0) worst = std::max(worst, std::fabs(v - w) / amax);
          }
          const double rms = std::sqrt(ss / 32);
          if (rms > 0) { ratio_sum += amax / rms; ++groups; outl += amax > 5.0 * rms; }
        }
        std::printf("   %c layer %2zu: rms diff / rms %.3e, worst |diff| / group amax %.3e (the step of the format is 3.9e-3 / 2), groups with amax > 5 x rms: %.1f %%, mean amax / rms %.2f\n", kv ? 'V' : 'K', l, std::sqrt(num / den), worst,
                    groups ? 100.0 * outl / groups : 0.0, groups ? ratio_sum / groups : 0.0);
      }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM are not set\n");
      return 77;
    }
    std::string text, srv, kvfmt = "q8-norot";
    bool control = false, cellstats_mode = false;
    uint32_t feed = 0, steps = 1500, cells = 0, gen = 200;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string { if (i + 1 >= argc) fail("missing value after %s", a.c_str()); return argv[++i]; };
      if (a == "--text") text = next();
      else if (a == "--feed") feed = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--steps") steps = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--cells") cells = static_cast<uint32_t>(std::stoul(next()));
      else if (a == "--served") srv = next();
      else if (a == "--kv") kvfmt = next();
      else if (a == "--control") control = true;
      else if (a == "--cellstats") cellstats_mode = true;
      else if (a == "--gen") gen = static_cast<uint32_t>(std::stoul(next()));
      else fail("usage: rue-kvab --text FILE[,FILE] [--feed N] [--steps M] [--cells C]");
    }
    if (!srv.empty()) { g_kv = kvfmt; return served(srv, gen); }
    if (cellstats_mode) return cellstats(text, feed ? feed : 4096);
    if (text.empty()) fail("--text FILE[,FILE...] is required");
    const uint32_t need = std::max(feed, 1u) - 1 + steps + 1;
    if (!cells) cells = (need + 16 + 3) / 4 * 4;
    std::vector<int32_t> ids;
    {
      GpuCoreOptions go;   // the tokenizer lives in the model file: open it without the card
      gguf::File f = gguf::File::open(env_str("RUE_MODEL"));
      tok::Tokenizer tk = tok::Tokenizer::load(f);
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
    const size_t text_tokens = ids.size();
    while (ids.size() < need) ids.push_back(ids[ids.size() % text_tokens]);
    ids.resize(need);
    std::printf("text: %zu tokens (repeated to %zu), feed %u, %u compared positions, %u cells\n", text_tokens, ids.size(), feed, steps, cells);
    Run a = run("f16", cells, ids, feed, steps);
    Run b = run(kvfmt, cells, ids, feed, steps);
    Run c;
    if (control) c = run("f16", cells, ids, feed, steps, false);
    const uint32_t first = std::max(feed, 1u) - 1;
    auto report = [&](const char* title, const Run& a, const Run& b) {
      std::printf("== %s\n", title);
      struct Acc { double kl = 0, max = 0; uint32_t n = 0, agree = 0; std::vector<double> all; } dense, sparse, both;
      for (uint32_t i = 0; i < steps; ++i) {
        const std::vector<uint16_t>& x = a.logits[i];
        const std::vector<uint16_t>& y = b.logits[i];
        double mx = -1e300, my = -1e300;
        for (size_t j = 0; j < x.size(); ++j) { mx = std::max<double>(mx, kernels::f16_to_f32(x[j])); my = std::max<double>(my, kernels::f16_to_f32(y[j])); }
        double zx = 0, zy = 0;
        for (size_t j = 0; j < x.size(); ++j) { zx += std::exp(kernels::f16_to_f32(x[j]) - mx); zy += std::exp(kernels::f16_to_f32(y[j]) - my); }
        double kl = 0;
        for (size_t j = 0; j < x.size(); ++j) {
          const double lp = kernels::f16_to_f32(x[j]) - mx - std::log(zx), lq = kernels::f16_to_f32(y[j]) - my - std::log(zy);
          const double p = std::exp(lp);
          if (p > 1e-12) kl += p * (lp - lq);
        }
        const bool agree = a.top1[i] == b.top1[i];
        for (Acc* s : {first + i < 2051 ? &dense : &sparse, &both}) {
          s->kl += kl;
          s->max = std::max(s->max, kl);
          s->n++;
          s->agree += agree;
          s->all.push_back(kl);
        }
      }
      auto line = [](const char* nm, Acc& s) {
        if (!s.n) return;
        std::sort(s.all.begin(), s.all.end());
        std::printf("%-26s %5u positions: mean KL %.3e, p99 %.3e, max %.3e; greedy top-1 agreement %.2f %% (%u of %u)\n", nm, s.n, s.kl / s.n, s.all[static_cast<size_t>(0.99 * (s.n - 1))], s.max,
                    100.0 * s.agree / s.n, s.agree, s.n);
      };
      line("positions < 2,051 (dense)", dense);
      line("positions >= 2,051 (indexer)", sparse);
      line("all", both);

    };
    report(("f16 || " + kvfmt).c_str(), a, b);
    if (control) {
      report("f16 || f16 (control: the prompt read by decode steps instead of the batched read)", a, c);
      report((kvfmt + " || f16 control").c_str(), c, b);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-kvab: %s\n", e.what());
    return 1;
  }
}
