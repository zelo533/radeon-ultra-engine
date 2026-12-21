// rue-kbench: parity tests and cold-pool benchmarks of every registered kernel. See src/kernels/README.md.
//
//   rue-kbench list [--json]
//   rue-kbench info
//   rue-kbench parity NAME|all [--variant SPEC] [--shape SPEC] [--kind K] [--seed N] [-v]
//   rue-kbench bench  NAME|all [--variant SPEC] [--shape SPEC] [--sweep] [--top N] [--pool-mib N] [--target-us N] [--reps N]
//                              [--runs N] [--warm-ms N] [--no-barrier] [--no-verify] [--profile] [--mem mapped|local] [--seed N] [--json]
//
// SPEC = name=value,name=a|b,...   (variant axes / shape parameters; see `list`). Global: --device X (default: the first RDNA3 desktop card
// or RUE_DEVICE). Exit code 0 = everything ran and matched; 1 = a parity or verification failure; 2 = usage or setup error.
// With --json the results are JSON lines on stdout (one object per measurement) and the human text goes to stderr.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/runner.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

struct Args {
  std::string cmd, target;
  std::string variant, shape, kind, device;
  bool sweep = false, json = false, verbose = false, defaults = false;   // defaults: the axes a --variant filter does not name stay at their default (parity)
  int top = 10;
  uint64_t seed = 1;
  BenchOptions bench;
  bool seed_given = false;
};

[[noreturn]] void usage(const char* msg = nullptr) {
  if (msg) std::fprintf(stderr, "rue-kbench: %s\n", msg);
  std::fprintf(stderr,
               "usage: rue-kbench list [--json] | info | parity NAME|all [--variant SPEC] [--defaults] [--shape SPEC] [--kind K] [--seed N] [--no-barrier] [-v]\n"
               "       rue-kbench bench NAME|all [--variant SPEC] [--shape SPEC] [--sweep] [--top N] [--pool-mib N] [--target-us N]\n"
               "                        [--reps N] [--runs N] [--warm-ms N] [--no-barrier] [--no-verify] [--profile] [--mem mapped|local] [--seed N] [--json]\n"
               "       SPEC = axis=value,axis=a|b (see `rue-kbench list`); global option --device INDEX|0xPCIID|NAME\n");
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  if (argc < 2) usage();
  a.cmd = argv[1];
  int i = 2;
  if ((a.cmd == "parity" || a.cmd == "bench") && i < argc && argv[i][0] != '-') a.target = argv[i++];
  auto val = [&](const char* opt) -> std::string {
    if (i + 1 >= argc) usage(strf("%s needs a value", opt).c_str());
    return argv[++i];
  };
  for (; i < argc; ++i) {
    std::string o = argv[i];
    if (o == "--variant") a.variant = val("--variant");
    else if (o == "--shape") a.shape = val("--shape");
    else if (o == "--kind") a.kind = val("--kind");
    else if (o == "--device") a.device = val("--device");
    else if (o == "--sweep") a.sweep = true;
    else if (o == "--defaults") a.defaults = true;
    else if (o == "--json") a.json = true;
    else if (o == "-v" || o == "--verbose") a.verbose = true;
    else if (o == "--top") a.top = std::atoi(val("--top").c_str());
    else if (o == "--seed") { a.seed = std::strtoull(val("--seed").c_str(), nullptr, 0); a.bench.seed = a.seed; a.seed_given = true; }
    else if (o == "--pool-mib") a.bench.pool_mib = std::atof(val("--pool-mib").c_str());
    else if (o == "--target-us") a.bench.target_us = std::atof(val("--target-us").c_str());
    else if (o == "--reps") a.bench.reps = static_cast<unsigned>(std::atoi(val("--reps").c_str()));
    else if (o == "--runs") a.bench.runs = static_cast<unsigned>(std::atoi(val("--runs").c_str()));
    else if (o == "--warm-ms") a.bench.warm_ms = std::atof(val("--warm-ms").c_str());
    else if (o == "--no-barrier") a.bench.barrier = false;
    else if (o == "--no-verify") a.bench.verify = false;
    else if (o == "--profile") a.bench.profile = true;
    else if (o == "--mem") {
      std::string m = val("--mem");
      if (m != "mapped" && m != "local") usage("--mem mapped|local");
      a.bench.mapped_pool = m == "mapped";
    }
    else usage(strf("unknown option %s", o.c_str()).c_str());
  }
  return a;
}

// ---- JSON helpers (no dependency) ----
std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (static_cast<unsigned char>(c) < 0x20) o += strf("\\u%04x", c);
    else o += c;
  }
  return o + "\"";
}
std::string jobj(const Params& p) {
  std::string s = "{";
  for (size_t i = 0; i < p.items().size(); ++i) s += (i ? "," : "") + jstr(p.items()[i].first) + ":" + std::to_string(p.items()[i].second);
  return s + "}";
}

std::vector<const KernelDef*> select_kernels(const Args& a) {
  auto& reg = Registry::instance();
  if (a.target.empty() || a.target == "all") return reg.all();
  const KernelDef* d = reg.find(a.target);
  if (!d) {
    std::string have;
    for (auto* k : reg.all()) have += (have.empty() ? "" : ", ") + k->name;
    fail("no kernel named '%s' (registered: %s)", a.target.c_str(), have.c_str());
  }
  return {d};
}

std::vector<Params> select_shapes(const KernelDef& k, const Args& a, bool bench) {
  if (!a.shape.empty()) return {k.complete_shape(Params::parse(a.shape))};
  return bench ? k.bench_shapes : k.parity_shapes;
}

int cmd_list(const Args& a) {
  for (const KernelDef* k : Registry::instance().all()) {
    if (a.json) {
      std::string axes = "[";
      for (size_t i = 0; i < k->axes.size(); ++i) {
        const Axis& x = k->axes[i];
        std::string vals = "[";
        for (size_t j = 0; j < x.values.size(); ++j) vals += (j ? "," : "") + std::to_string(x.values[j]);
        axes += (i ? "," : "") + std::string("{\"name\":") + jstr(x.name) + ",\"default\":" + std::to_string(x.def) + ",\"values\":" + vals + "]}";
      }
      axes += "]";
      std::printf("{\"kernel\":%s,\"shader\":%s,\"doc\":%s,\"axes\":%s,\"variants\":%zu}\n", jstr(k->name).c_str(), jstr(k->shader).c_str(),
                  jstr(k->doc).c_str(), axes.c_str(), k->count_variants({}, k->bench_shapes.front(), true));
      continue;
    }
    std::printf("%s  (shader %s)\n  %s\n", k->name.c_str(), k->shader.c_str(), k->doc.c_str());
    for (const Axis& x : k->axes) {
      std::string vals;
      for (int64_t v : x.values) vals += (vals.empty() ? "" : ",") + std::to_string(v);
      const char* kind = x.kind == AxisKind::Spec ? "spec constant" : x.kind == AxisKind::Subgroup ? "subgroup size" : x.kind == AxisKind::Shader ? "shader variant" : "info";
      std::printf("  axis %-8s %-14s default %-5lld values %s\n", x.name.c_str(), kind, static_cast<long long>(x.def), vals.c_str());
    }
    std::printf("  default variant: %s; %zu variants valid for the first bench shape\n", k->default_variant().str().c_str(),
                k->count_variants({}, k->bench_shapes.front(), true));
    for (auto& s : k->parity_shapes) std::printf("  parity shape  %s\n", s.str().c_str());
    for (auto& s : k->bench_shapes) std::printf("  bench shape   %s\n", s.str().c_str());
    std::string kinds;
    for (auto& s : k->kinds) kinds += (kinds.empty() ? "" : ", ") + s;
    std::printf("  data kinds: %s\n", kinds.c_str());
  }
  return 0;
}

int cmd_parity(const Args& a, Runner& run) {
  FILE* out = a.json ? stderr : stdout;
  ParamFilter filter = a.variant.empty() ? ParamFilter{} : parse_filter(a.variant);
  int total = 0, failed = 0;
  for (const KernelDef* k : select_kernels(a)) {
    for (const Params& shape : select_shapes(*k, a, false)) {
      std::vector<std::string> kinds = a.kind.empty() ? k->kinds : std::vector<std::string>{a.kind};
      std::vector<Params> vs = k->variants(filter, shape, !a.defaults);
      if (vs.empty()) {
        std::fprintf(out, "parity %s %s: no valid variant for this shape\n", k->name.c_str(), shape.str().c_str());
        continue;
      }
      for (const std::string& kind : kinds) {
        int ok_here = 0;
        double worst_abs = 0, worst_rel = 0;
        for (const Params& v : vs) {
          ParityResult r = run.parity(*k, v, shape, kind, a.seed, a.bench.barrier);
          ++total;
          if (r.ok) {
            ++ok_here;
            worst_abs = std::max(worst_abs, r.max_abs_err);
            worst_rel = std::max(worst_rel, r.max_rel_err);
          } else {
            ++failed;
            std::fprintf(out, "FAIL parity %s [%s] %s %s: %s\n", k->name.c_str(), v.str().c_str(), shape.str().c_str(), kind.c_str(), r.message.c_str());
          }
          if (a.verbose && r.ok) std::fprintf(out, "  ok parity %s [%s] %s %s (%zu elements, max abs %.3g)\n", k->name.c_str(), v.str().c_str(), shape.str().c_str(), kind.c_str(), r.elements, r.max_abs_err);
          if (a.json)
            std::printf("{\"type\":\"parity\",\"kernel\":%s,\"variant\":%s,\"shape\":%s,\"kind\":%s,\"ok\":%s,\"elements\":%zu,\"max_abs_err\":%.6g,\"max_rel_err\":%.6g,\"message\":%s}\n",
                        jstr(k->name).c_str(), jobj(v).c_str(), jobj(shape).c_str(), jstr(kind).c_str(), r.ok ? "true" : "false", r.elements, r.max_abs_err, r.max_rel_err, jstr(r.message).c_str());
        }
        std::fprintf(out, "parity %-14s %-32s %-12s %3d/%zu variants ok (max abs err %.3g, max rel err %.3g)\n", k->name.c_str(), shape.str().c_str(), kind.c_str(), ok_here, vs.size(), worst_abs, worst_rel);
      }
    }
  }
  std::fprintf(out, "parity: %d runs, %d failed\n", total, failed);
  return failed ? 1 : 0;
}

void print_bench(FILE* out, const BenchResult& r) {
  if (!r.ok) {
    std::fprintf(out, "FAIL bench %s [%s] %s: %s\n", r.id.kernel.c_str(), r.id.variant.c_str(), r.id.shape.c_str(), r.message.c_str());
    return;
  }
  std::fprintf(out, "bench %-12s [%s] %s: %9.3f us/call [%.3f..%.3f]", r.id.kernel.c_str(), r.id.variant.c_str(), r.id.shape.c_str(), r.us_median, r.us_min, r.us_max);
  if (r.gbps > 0) std::fprintf(out, "  %7.1f GB/s", r.gbps);
  std::fprintf(out, "  (reps %u x %u runs, pool %.2f GiB in %u copies%s, %s)\n", r.reps, r.runs, r.pool_bytes / 1073741824.0, r.copies, r.cold ? " cold" : " NOT COLD",
               r.verified ? "verified" : "unverified");
  if (!r.profile_table.empty()) std::fprintf(out, "%s", r.profile_table.c_str());
}

void print_bench_json(const KernelDef& k, const Params& variant, const Params& shape, const BenchResult& r) {
  std::printf("{\"type\":\"bench\",\"kernel\":%s,\"variant\":%s,\"shape\":%s,\"ok\":%s,\"us_median\":%.6g,\"us_min\":%.6g,\"us_max\":%.6g,\"gbps\":%.6g,"
              "\"weight_bytes\":%llu,\"reps\":%u,\"runs\":%u,\"copies\":%u,\"pool_bytes\":%llu,\"cold\":%s,\"verified\":%s,\"message\":%s}\n",
              jstr(k.name).c_str(), jobj(variant).c_str(), jobj(shape).c_str(), r.ok ? "true" : "false", r.us_median, r.us_min, r.us_max, r.gbps,
              static_cast<unsigned long long>(r.weight_bytes), r.reps, r.runs, r.copies, static_cast<unsigned long long>(r.pool_bytes), r.cold ? "true" : "false",
              r.verified ? "true" : "false", jstr(r.message).c_str());
}

int cmd_bench(const Args& a, Runner& run) {
  FILE* out = a.json ? stderr : stdout;
  ParamFilter filter = a.variant.empty() ? ParamFilter{} : parse_filter(a.variant);
  int failed = 0;
  for (const KernelDef* k : select_kernels(a)) {
    for (const Params& shape : select_shapes(*k, a, true)) {
      std::vector<Params> vs = k->variants(filter, shape, a.sweep);
      if (vs.empty()) {
        std::fprintf(out, "bench %s %s: no valid variant for this shape (variant filter '%s')\n", k->name.c_str(), shape.str().c_str(), a.variant.c_str());
        continue;
      }
      if (a.sweep) std::fprintf(out, "sweep %s %s: %zu variants\n", k->name.c_str(), shape.str().c_str(), vs.size());
      std::vector<std::pair<Params, BenchResult>> results;
      for (const Params& v : vs) {
        if (a.sweep) {   // every candidate is checked on the kernel's small shapes before it is timed
          bool bad = false;
          for (const Params& ps : k->parity_shapes) {
            if (!k->is_valid(v, ps)) continue;
            ParityResult pr = run.parity(*k, v, ps, "random", a.seed);
            if (!pr.ok) {
              std::fprintf(out, "FAIL parity before bench %s [%s] %s: %s\n", k->name.c_str(), v.str().c_str(), ps.str().c_str(), pr.message.c_str());
              bad = true;
              break;
            }
          }
          if (bad) {
            ++failed;
            continue;
          }
        }
        BenchResult r = run.bench(*k, v, shape, a.bench);
        if (!r.ok) ++failed;
        if (!a.sweep || a.verbose || !r.ok) print_bench(out, r);
        if (a.json) print_bench_json(*k, v, shape, r);
        if (r.ok) results.emplace_back(v, r);
      }
      if (a.sweep && !results.empty()) {
        std::sort(results.begin(), results.end(), [](auto& x, auto& y) { return x.second.us_median < y.second.us_median; });
        std::fprintf(out, "best %d of %zu for %s %s:\n", std::min<int>(a.top, static_cast<int>(results.size())), results.size(), k->name.c_str(), shape.str().c_str());
        for (int i = 0; i < a.top && i < static_cast<int>(results.size()); ++i) print_bench(out, results[static_cast<size_t>(i)].second);
        const auto& worst = results.back().second;
        std::fprintf(out, "worst: [%s] %.3f us/call; median of all: %.3f us/call\n", worst.id.variant.c_str(), worst.us_median, results[results.size() / 2].second.us_median);
      }
    }
  }
  return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args a = parse(argc, argv);
    if (a.cmd == "list") return cmd_list(a);
    if (a.cmd != "parity" && a.cmd != "bench" && a.cmd != "info") usage(strf("unknown command '%s'", a.cmd.c_str()).c_str());
    vk::Context::Options co;
    co.device = a.device;
    vk::Context ctx(co);
    if (a.cmd == "info") {
      std::fputs(ctx.describe().c_str(), stdout);
      return 0;
    }
    Runner run(ctx);
    FILE* hdr = a.json ? stderr : stdout;
    std::fprintf(hdr, "# device: %s | driver %s %s | direct-mapped VRAM: %s\n", ctx.info().name.c_str(), ctx.info().driver_name.c_str(), ctx.info().driver_info.c_str(),
                 ctx.direct_map_available() ? "yes" : "no");
    return a.cmd == "parity" ? cmd_parity(a, run) : cmd_bench(a, run);
  } catch (const rue::Error& e) {
    std::fprintf(stderr, "rue-kbench: %s\n", e.what());
    return 2;
  }
}
