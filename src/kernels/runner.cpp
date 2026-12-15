#include "kernels/runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rue::kernels {

namespace {

constexpr size_t kGuard = 256;          // poisoned bytes after every buffer: catches out-of-bounds writes
constexpr uint8_t kPoison = 0xCD;
constexpr double kCacheBytes = 96.0 * 1024 * 1024;   // a bound above the card's 80 MB memory-side cache: the "cold" flag below wants the pool 4 x larger than this

struct ElemView {
  const uint8_t* p;
  Elem e;
  double f(size_t i) const {
    switch (e) {
      case Elem::U8: return p[i];
      case Elem::I8: return static_cast<int8_t>(p[i]);
      case Elem::U16: { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return v; }
      case Elem::F16: { uint16_t v; std::memcpy(&v, p + 2 * i, 2); return f16_to_f32(v); }
      case Elem::U32: { uint32_t v; std::memcpy(&v, p + 4 * i, 4); return v; }
      case Elem::I32: { int32_t v; std::memcpy(&v, p + 4 * i, 4); return v; }
      case Elem::F32: { float v; std::memcpy(&v, p + 4 * i, 4); return v; }
    }
    return 0;
  }
  int64_t i64(size_t i) const { return static_cast<int64_t>(f(i)); }
};

bool is_float(Elem e) { return e == Elem::F16 || e == Elem::F32; }

std::string describe_value(const ElemView& v, size_t i) {
  if (is_float(v.e)) return strf("%.9g", v.f(i));
  return strf("%lld (0x%llx)", static_cast<long long>(v.i64(i)), static_cast<unsigned long long>(v.i64(i)));
}

Blobs host_blobs(const Problem& p) {
  Blobs host(p.bufs.size());
  for (size_t i = 0; i < p.bufs.size(); ++i) {
    host[i].assign(p.bufs[i].bytes, p.bufs[i].role == Role::Output ? kPoison : 0);
    std::copy(p.bufs[i].init.begin(), p.bufs[i].init.end(), host[i].begin());
  }
  return host;
}

struct Placed {
  std::vector<std::vector<vk::Allocation>> at;   // at[buffer][copy]
  unsigned copies = 1;
  uint64_t addr(size_t buf, unsigned call, const Problem& p) const {
    const auto& v = at[buf];
    return v[p.bufs[buf].role == Role::Weights ? call % v.size() : 0].address;
  }
  std::vector<uint64_t> addrs(const Problem& p, unsigned call) const {
    std::vector<uint64_t> a(at.size());
    for (size_t i = 0; i < at.size(); ++i) a[i] = addr(i, call, p);
    return a;
  }
};

void write_guard(const vk::Allocation& a, size_t bytes) {
  std::vector<uint8_t> g(kGuard, kPoison);
  a.arena->upload(a.offset + bytes, g.data(), kGuard);
}

// Records `calls` calls of the problem's launches (barrier policy as requested) into `rec`.
void record_chain(vk::Recorder& rec, const vk::Pipeline& pipe, const Problem& p, const Placed& placed, unsigned calls, bool barrier_between_calls) {
  rec.begin();
  for (unsigned c = 0; c < calls; ++c) {
    std::vector<Launch> ls = p.launches(placed.addrs(p, c), c);
    for (size_t k = 0; k < ls.size(); ++k) {
      rec.dispatch(pipe, ls[k].push.data(), static_cast<uint32_t>(ls[k].push.size()), ls[k].gx, ls[k].gy, ls[k].gz);
      if (p.barrier_between_launches && k + 1 < ls.size()) rec.barrier();
    }
    if (barrier_between_calls && c + 1 < calls) rec.barrier();
  }
  rec.end();
}

std::string join_msgs(const std::vector<std::string>& v) {
  std::string s;
  for (auto& x : v) s += (s.empty() ? "" : "; ") + x;
  return s;
}

// Reads the outputs back, runs the reference and compares. Appends problems to `msgs`.
void check_outputs(const Problem& p, const Placed& placed, const Blobs& host, unsigned calls, ParityResult* pr, std::vector<std::string>& msgs) {
  Reference ref;
  ref.expected.assign(p.bufs.size(), {});
  ref.tol.assign(p.bufs.size(), {});
  p.reference(host, calls, ref);
  for (size_t i = 0; i < p.bufs.size(); ++i) {
    if (p.bufs[i].role != Role::Output) continue;
    // guard bytes behind the buffer
    std::vector<uint8_t> g(kGuard);
    placed.at[i][0].arena->download(placed.at[i][0].offset + p.bufs[i].bytes, g.data(), kGuard);
    for (size_t k = 0; k < kGuard; ++k)
      if (g[k] != kPoison) {
        msgs.push_back(strf("buffer '%s': the kernel wrote %zu bytes beyond its end (guard byte %zu changed)", p.bufs[i].name.c_str(), k + 1, k));
        break;
      }
  }
  for (const Check& c : p.checks) {
    const BufferSpec& b = p.bufs[c.buffer];
    std::vector<uint8_t> got(b.bytes);
    placed.at[c.buffer][0].download(got.data(), b.bytes);
    if (ref.expected[c.buffer].size() != b.bytes) {
      msgs.push_back(strf("reference produced %zu bytes for buffer '%s', expected %zu", ref.expected[c.buffer].size(), b.name.c_str(), b.bytes));
      continue;
    }
    const std::vector<double>* tol = ref.tol[c.buffer].empty() ? nullptr : &ref.tol[c.buffer];
    CompareResult cr = compare_elements(b.name, got, ref.expected[c.buffer], c, tol);
    if (pr) {
      pr->elements += cr.elements;
      pr->max_abs_err = std::max(pr->max_abs_err, cr.max_abs_err);
      pr->max_rel_err = std::max(pr->max_rel_err, cr.max_rel_err);
    }
    if (!cr.ok) msgs.push_back(cr.message);
  }
  if (p.validate) {
    Blobs got(p.bufs.size());
    for (size_t i = 0; i < p.bufs.size(); ++i) {
      if (p.bufs[i].role != Role::Output) continue;
      got[i].resize(p.bufs[i].bytes);
      placed.at[i][0].download(got[i].data(), p.bufs[i].bytes);
    }
    const std::string m = p.validate(host, got, calls);
    if (!m.empty()) msgs.push_back(m);
  }
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

}  // namespace

// ---- comparison -----------------------------------------------------------------------------------------------------
CompareResult compare_elements(const std::string& name, const std::vector<uint8_t>& got, const std::vector<uint8_t>& expected, const Check& c,
                               const std::vector<double>* extra) {
  CompareResult r;
  const size_t es = elem_size(c.elem);
  if (got.size() != expected.size() || got.size() % es) {
    r.ok = false;
    r.message = strf("buffer '%s': size mismatch (got %zu bytes, expected %zu)", name.c_str(), got.size(), expected.size());
    return r;
  }
  r.elements = got.size() / es;
  ElemView g{got.data(), c.elem}, e{expected.data(), c.elem};
  std::string first;
  int shown = 0;
  for (size_t i = 0; i < r.elements; ++i) {
    bool bad = false;
    double ev = e.f(i), gv = g.f(i);
    double tol_extra = (extra && i < extra->size()) ? (*extra)[i] : 0.0;
    if (is_float(c.elem)) {
      if (std::isnan(ev) || std::isnan(gv)) {
        bad = !(std::isnan(ev) && std::isnan(gv));
      } else if (std::isinf(ev) || std::isinf(gv)) {
        bad = ev != gv;
      } else {
        double err = std::fabs(gv - ev);
        double allowed = c.abs_tol + c.rel_tol * std::fabs(ev) + tol_extra;
        r.max_abs_err = std::max(r.max_abs_err, err);
        if (std::fabs(ev) > 1e-30) r.max_rel_err = std::max(r.max_rel_err, err / std::fabs(ev));
        bad = err > allowed;
      }
    } else {
      double err = std::fabs(gv - ev);
      r.max_abs_err = std::max(r.max_abs_err, err);
      if (std::fabs(ev) > 0) r.max_rel_err = std::max(r.max_rel_err, err / std::fabs(ev));
      bad = err > c.abs_tol + tol_extra;
    }
    if (bad) {
      ++r.mismatches;
      if (shown < 4) {
        first += strf("%s[%zu] got %s expected %s", shown ? ", " : "", i, describe_value(g, i).c_str(), describe_value(e, i).c_str());
        ++shown;
      }
    }
  }
  if (r.mismatches) {
    r.ok = false;
    r.message = strf("buffer '%s': %zu of %zu elements differ (max abs err %.3g, max rel err %.3g): %s", name.c_str(), r.mismatches, r.elements,
                     r.max_abs_err, r.max_rel_err, first.c_str());
  }
  return r;
}

// ---- Runner ---------------------------------------------------------------------------------------------------------
Runner::Runner(vk::Context& ctx) : ctx_(ctx), pipes_(ctx) { pipes_.add_shaders(kernel_shaders()); }

ParityResult Runner::parity(const KernelDef& def, const Params& variant, const Params& shape, const std::string& kind, uint64_t seed, bool barrier) {
  ParityResult r;
  r.id = RunId{def.name, variant.str(), shape.str(), kind};
  try {
    Rng rng(seed);
    Problem p = def.generate(GenCtx{shape, variant, kind, rng});
    std::string bad = validate_problem(p);
    if (!bad.empty()) {
      r.message = "invalid problem: " + bad;
      return r;
    }
    r.note = p.note;
    Blobs host = host_blobs(p);

    size_t total = 0;
    for (auto& b : p.bufs) total += vk::align_up(b.bytes + kGuard, vk::kAllocAlign) + vk::kAllocAlign;
    vk::ArenaSet::Options so;
    so.chunk = std::max<size_t>(total + (1 << 20), 4u << 20);
    so.name = "parity";
    vk::ArenaSet set(ctx_, so);
    Placed placed;
    placed.at.resize(p.bufs.size());
    for (size_t i = 0; i < p.bufs.size(); ++i) {
      vk::Allocation a = set.alloc(p.bufs[i].bytes + kGuard);
      a.upload(host[i].data(), p.bufs[i].bytes);
      write_guard(a, p.bufs[i].bytes);
      placed.at[i].push_back(a);
    }
    const vk::Pipeline& pipe = pipes_.get(def.pipeline(variant));
    const unsigned calls = std::max(1u, p.parity_calls);
    vk::Recorder rec(ctx_);
    record_chain(rec, pipe, p, placed, calls, barrier);
    vk::Submitter sub(ctx_);
    sub.submit(rec);
    sub.wait(vk::Submitter::Wait::Block, 60.0);

    std::vector<std::string> msgs;
    check_outputs(p, placed, host, calls, &r, msgs);
    r.ok = msgs.empty();
    r.message = join_msgs(msgs);
  } catch (const rue::Error& e) {
    r.ok = false;
    r.message = std::string("error: ") + e.what();
  }
  return r;
}

BenchResult Runner::bench(const KernelDef& def, const Params& variant, const Params& shape, const BenchOptions& opts) {
  BenchResult r;
  r.id = RunId{def.name, variant.str(), shape.str(), "random"};
  try {
    Rng rng(opts.seed);
    Problem p = def.generate(GenCtx{shape, variant, r.id.kind, rng});
    std::string bad = validate_problem(p);
    if (!bad.empty()) {
      r.message = "invalid problem: " + bad;
      return r;
    }
    r.note = p.note;
    r.weight_bytes = p.weight_bytes;
    Blobs host = host_blobs(p);

    // ---- the cold pool: copies of the Weights buffers, so that consecutive calls never hit the 80 MB cache ----
    size_t repl = 0, others = 0;
    for (auto& b : p.bufs) {
      size_t sz = vk::align_up(b.bytes + kGuard, vk::kAllocAlign) + vk::kAllocAlign;
      (b.role == Role::Weights ? repl : others) += sz;
    }
    unsigned copies = 1;
    if (repl > 0) {
      double want = std::ceil(opts.pool_mib * 1048576.0 / static_cast<double>(repl));
      copies = static_cast<unsigned>(std::clamp(want, 1.0, 8192.0));
      uint64_t avail = ctx_.device_memory_available();
      uint64_t fit = avail > others ? (avail - others) / repl : 0;
      if (fit < copies) copies = static_cast<unsigned>(std::max<uint64_t>(fit, 1));
    }
    r.copies = copies;
    r.pool_bytes = static_cast<uint64_t>(repl) * copies;
    r.cold = static_cast<double>(r.pool_bytes) >= 4 * kCacheBytes;

    vk::ArenaSet::Options so;
    so.chunk = std::max<size_t>(vk::kMaxArenaBytes, 0);
    so.name = "bench";
    so.prefer_mapped = opts.mapped_pool;
    vk::ArenaSet set(ctx_, so);
    Placed placed;
    placed.copies = copies;
    placed.at.resize(p.bufs.size());
    for (size_t i = 0; i < p.bufs.size(); ++i) {
      const unsigned n = p.bufs[i].role == Role::Weights ? copies : 1;
      for (unsigned c = 0; c < n; ++c) {
        vk::Allocation a = set.alloc(p.bufs[i].bytes + kGuard);
        if (c == 0) {
          a.upload(host[i].data(), p.bufs[i].bytes);
          write_guard(a, p.bufs[i].bytes);
        }
        placed.at[i].push_back(a);
      }
      // replicate copy 0 into the others with GPU copies (batched)
      if (n > 1) {
        const vk::Allocation& src = placed.at[i][0];
        for (unsigned c0 = 1; c0 < n; c0 += 512) {
          unsigned c1 = std::min(n, c0 + 512);
          ctx_.one_shot([&](VkCommandBuffer cb) {
            for (unsigned c = c0; c < c1; ++c) {
              const vk::Allocation& dst = placed.at[i][c];
              VkBufferCopy region{src.offset, dst.offset, p.bufs[i].bytes};
              vkCmdCopyBuffer(cb, src.arena->buffer(), dst.arena->buffer(), 1, &region);
            }
          });
        }
      }
    }

    const vk::Pipeline& pipe = pipes_.get(def.pipeline(variant));
    vk::Recorder::Options ro;
    ro.profile = vk::ProfileMode::Frame;
    ro.name = "bench";
    vk::Recorder rec(ctx_, ro);
    vk::Submitter sub(ctx_);

    // ---- pick the chain length from a short pilot ----
    unsigned reps = opts.reps;
    if (reps == 0) {
      const unsigned pilot = 16;
      record_chain(rec, pipe, p, placed, pilot, opts.barrier);
      double best = 1e30;
      for (int k = 0; k < 4; ++k) {
        sub.submit(rec);
        sub.wait(vk::Submitter::Wait::Poll, 60.0);
        best = std::min(best, rec.frame_us() / pilot);
      }
      reps = static_cast<unsigned>(std::clamp(opts.target_us / std::max(best, 0.05), 8.0, 30000.0));
    }
    r.reps = reps;
    record_chain(rec, pipe, p, placed, reps, opts.barrier);

    // ---- warm-up: keep the card busy for a while so that clocks are up (a short chain after idle is slower) ----
    {
      double t0 = now_s();
      int n = 0;
      while (n < 2 || (now_s() - t0) * 1e3 < opts.warm_ms) {
        sub.submit(rec);
        sub.wait(vk::Submitter::Wait::Poll, 60.0);
        if (++n > 100000) break;
      }
    }
    // ---- timed runs ----
    std::vector<double> us;
    for (unsigned k = 0; k < std::max(1u, opts.runs); ++k) {
      sub.submit(rec);
      sub.wait(vk::Submitter::Wait::Poll, 60.0);
      us.push_back(rec.frame_us() / reps);
    }
    r.runs = static_cast<unsigned>(us.size());
    r.us_median = median(us);
    r.us_min = *std::min_element(us.begin(), us.end());
    r.us_max = *std::max_element(us.begin(), us.end());
    r.gbps = (p.weight_bytes > 0 && r.us_median > 0) ? static_cast<double>(p.weight_bytes) / (r.us_median * 1e3) : 0;
    r.ok = true;

    if (opts.profile) {
      vk::Recorder::Options po;
      po.profile = vk::ProfileMode::Dispatches;
      po.name = "bench-profile";
      vk::Recorder prof(ctx_, po);
      record_chain(prof, pipe, p, placed, 64, opts.barrier);
      sub.submit(prof);
      sub.wait(vk::Submitter::Wait::Poll, 60.0);
      sub.submit(prof);
      sub.wait(vk::Submitter::Wait::Poll, 60.0);
      r.profile_table = prof.profile_table();
    }

    // ---- verification at the benchmark's own chain length, on fresh data ----
    if (opts.verify) {
      for (size_t i = 0; i < p.bufs.size(); ++i)
        if (p.bufs[i].role != Role::Weights) {
          placed.at[i][0].upload(host[i].data(), p.bufs[i].bytes);
          write_guard(placed.at[i][0], p.bufs[i].bytes);
        }
      sub.submit(rec);
      sub.wait(vk::Submitter::Wait::Poll, 60.0);
      std::vector<std::string> msgs;
      check_outputs(p, placed, host, reps, nullptr, msgs);
      r.verified = msgs.empty();
      if (!msgs.empty()) {
        r.ok = false;
        r.message = "result differs from the CPU reference after the timed chain: " + join_msgs(msgs);
      }
    }
  } catch (const rue::Error& e) {
    r.ok = false;
    r.message = std::string("error: ") + e.what();
  }
  return r;
}

}  // namespace rue::kernels
