// Shared helpers of the oracle tools. Header only; every tool is one .cpp that includes this.
// Built against the llama.cpp tree at $RUE_LLAMACPP (commit b344b48); see tools/oracle/README.md.
// With ORACLE_M5N defined (build.sh with ORACLE_TREE=m5n: the tree $RUE_LLAMACPP_M5N, llama.cpp 77ea610b2) the tools serve
// Mistral 5 Nano (nemochonk): the model defaults to $RUE_M5N_MODEL and no second (n-gram) shard is passed by default.
#pragma once

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace oracle {

using njson = nlohmann::ordered_json;

[[noreturn]] static inline void ofatal(const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "oracle: ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
    exit(2);
}

static inline std::string env_or(const char * name, const std::string & def = "") {
    const char * v = getenv(name);
    return v && *v ? std::string(v) : def;
}

static inline std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) ofatal("cannot read %s", path.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- process memory: peak resident set size, split into anonymous and file-backed (mmap) parts ------------------
struct MemInfo { long hwm_kb = 0, rss_anon_kb = 0, rss_file_kb = 0; };
static inline MemInfo mem_info() {
    MemInfo m;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        long v = 0;
        if (sscanf(line.c_str(), "VmHWM: %ld kB", &v) == 1) m.hwm_kb = v;
        else if (sscanf(line.c_str(), "RssAnon: %ld kB", &v) == 1) m.rss_anon_kb = v;
        else if (sscanf(line.c_str(), "RssFile: %ld kB", &v) == 1) m.rss_file_kb = v;
    }
    return m;
}

// ---- token id files ----------------------------------------------------------------------------------------------
// Accepted: whitespace/comma separated integers; a JSON array of integers; a JSON object with an "ids" (or
// "tokens") array (what oracle_tok prints).
static inline std::vector<llama_token> read_ids(const std::string & path) {
    std::string s = read_file(path);
    size_t i = 0;
    while (i < s.size() && isspace((unsigned char) s[i])) i++;
    std::vector<llama_token> ids;
    if (i < s.size() && (s[i] == '[' || s[i] == '{')) {
        njson j = njson::parse(s);
        const njson * arr = &j;
        if (j.is_object()) {
            if (j.contains("ids")) arr = &j["ids"];
            else if (j.contains("tokens")) arr = &j["tokens"];
            else ofatal("%s: JSON object without ids/tokens", path.c_str());
        }
        for (auto & v : *arr) ids.push_back((llama_token) v.get<int64_t>());
    } else {
        const char * p = s.c_str();
        char * end = nullptr;
        while (*p) {
            while (*p && (isspace((unsigned char) *p) || *p == ',')) p++;
            if (!*p) break;
            long v = strtol(p, &end, 10);
            if (end == p) ofatal("%s: cannot parse an integer at '%.20s'", path.c_str(), p);
            ids.push_back((llama_token) v);
            p = end;
        }
    }
    return ids;
}

// ---- model and context -------------------------------------------------------------------------------------------
struct Options {
#ifdef ORACLE_M5N
    std::string model = env_or("RUE_M5N_MODEL", env_or("RUE_MODEL"));
    std::string ngram;        // nemochonk files are one shard
#else
    std::string model = env_or("RUE_MODEL");
    std::string ngram = env_or("RUE_NGRAM");
#endif
    int  threads    = 16;     // generation (single token) threads
    int  threads_b  = 0;      // prompt/batch threads; 0 = same as threads
    int  n_ctx      = 4096;
    int  n_batch    = 512;    // logical batch for prompt feeding
    int  n_ubatch   = 512;
    bool load_mtp   = false;  // load the MTP block (blk.40) too; the main logits must not change
    bool vocab_only = false;
    bool no_repack  = false;  // load weights without CPU repacking (extra buffer types off)
    bool no_ngram   = false;  // do NOT pass the n-gram shard (only for the pitfall tests)
    int  flash_attn = -1;     // -1 auto (llama.cpp default), 0 off, 1 on
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;
    bool verbose_llama = true;  // llama.cpp log lines on stderr
};

static void log_cb(enum ggml_log_level level, const char * text, void * ud) {
    (void) level;
    if (ud && *(bool *) ud) fputs(text, stderr);
    else if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static inline ggml_type parse_cache_type(const std::string & s) {
    if (s == "f16") return GGML_TYPE_F16;
    if (s == "f32") return GGML_TYPE_F32;
    if (s == "bf16") return GGML_TYPE_BF16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    ofatal("unsupported cache type '%s' (f16, f32, bf16, q8_0)", s.c_str());
}

struct Runtime {
    llama_model *       model = nullptr;
    llama_context *     ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    ~Runtime() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};

static bool g_log_stderr = true;

// Loads the model CPU-only. The device list is an explicit empty (NULL-terminated) list, so llama.cpp never selects
// the Vulkan device, and n_gpu_layers is 0. The n-gram table is the explicit second path (the split-path API behind
// `--ple` / `--shard`), because $RUE_MODEL has a non-stock file name ("...-mtp1207-00001-of-00002.gguf") so
// the loader's "-0000N-of-00002" name pattern would not find the real table.
static inline void load_runtime(Runtime & rt, const Options & o, ggml_backend_sched_eval_callback cb = nullptr, void * cb_ud = nullptr) {
    g_log_stderr = o.verbose_llama;
    // An empty (but set) list makes the Vulkan backend register zero devices, so it is not even enumerated.
    // (the tree is built with Vulkan; without this it prints "Found 2 Vulkan devices" and creates an instance)
    setenv("GGML_VK_VISIBLE_DEVICES", "", 0);
    llama_log_set(log_cb, &g_log_stderr);
    llama_backend_init();

    if (o.model.empty()) ofatal("no model: set RUE_MODEL or pass --model");
    static ggml_backend_dev_t no_devs[1] = { nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.devices      = no_devs;
    mp.n_gpu_layers = 0;
    mp.vocab_only   = o.vocab_only;
    mp.load_mtp     = o.load_mtp;
    mp.use_extra_bufts = !o.no_repack;   // llama.cpp default is true (CPU weight repacking, e.g. q4_K_8x8)

    std::vector<const char *> paths = { o.model.c_str() };
    if (!o.no_ngram && !o.ngram.empty()) paths.push_back(o.ngram.c_str());
    rt.model = paths.size() == 1 ? llama_model_load_from_file(paths[0], mp)
                                  : llama_model_load_from_splits(paths.data(), paths.size(), mp);
    if (!rt.model) ofatal("failed to load the model");
    rt.vocab   = llama_model_get_vocab(rt.model);
    rt.n_vocab = llama_vocab_n_tokens(rt.vocab);
    if (o.vocab_only) return;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = o.n_ctx;
    cp.n_batch         = o.n_batch;
    cp.n_ubatch        = o.n_ubatch;
    cp.n_seq_max       = 1;
    cp.n_threads       = o.threads;
    cp.n_threads_batch = o.threads_b > 0 ? o.threads_b : o.threads;
    cp.offload_kqv     = false;
    cp.op_offload      = false;
    cp.no_perf         = false;
    cp.type_k          = o.type_k;
    cp.type_v          = o.type_v;
    if (o.flash_attn == 0) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else if (o.flash_attn == 1) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval           = cb;
    cp.cb_eval_user_data = cb_ud;
    rt.ctx = llama_init_from_model(rt.model, cp);
    if (!rt.ctx) ofatal("failed to create the context");
}

// Parses the option flags shared by all tools. Returns true when argv[i] was consumed (advancing i).
static inline bool parse_common_opt(Options & o, int argc, char ** argv, int & i) {
    auto need = [&](const char * name) -> const char * {
        if (i + 1 >= argc) ofatal("%s needs a value", name);
        return argv[++i];
    };
    std::string a = argv[i];
    if (a == "--model") o.model = need("--model");
    else if (a == "--ngram" || a == "--ple" || a == "--shard") o.ngram = need("--ngram");
    else if (a == "--no-ngram") o.no_ngram = true;
    else if (a == "--no-repack") o.no_repack = true;
    else if (a == "--threads" || a == "-t") o.threads = atoi(need("--threads"));
    else if (a == "--threads-batch") o.threads_b = atoi(need("--threads-batch"));
    else if (a == "--n-ctx" || a == "-c") o.n_ctx = atoi(need("--n-ctx"));
    else if (a == "--batch" || a == "-b") { o.n_batch = atoi(need("--batch")); o.n_ubatch = o.n_batch; }
    else if (a == "--load-mtp") o.load_mtp = true;
    else if (a == "--flash-attn") o.flash_attn = atoi(need("--flash-attn"));
    else if (a == "--cache-type-k") o.type_k = parse_cache_type(need("--cache-type-k"));
    else if (a == "--cache-type-v") o.type_v = parse_cache_type(need("--cache-type-v"));
    else if (a == "--quiet-llama") o.verbose_llama = false;
    else return false;
    return true;
}

static const char * COMMON_OPTS_HELP =
    "  --model F          weights GGUF (default $RUE_MODEL)\n"
    "  --ngram F          n-gram table GGUF, passed as the explicit 2nd path (default $RUE_NGRAM; aliases --ple, --shard)\n"
    "  --no-repack        load the weights without llama.cpp's CPU repacking (extra buffer types off)\n"
    "  --no-ngram         do not pass the table (pitfall test only: the model then fails to load or is wrong)\n"
    "  --threads N        CPU threads for single-token decode (default 16)\n"
    "  --threads-batch N  CPU threads for batched prompt feeding (default = --threads)\n"
    "  --n-ctx N          context cells (default 4096)\n"
    "  --batch N          logical = physical batch for prefix feeding (default 512)\n"
    "  --load-mtp         also load the MTP block (blk.40); the main logits must not change\n"
    "  --flash-attn 0|1   force flash attention off/on (default: llama.cpp auto)\n"
    "  --cache-type-k/-v  f16 (default), f32, bf16, q8_0\n"
    "  --quiet-llama      only warnings from llama.cpp on stderr\n";

// ---- decoding ----------------------------------------------------------------------------------------------------
// Feeds tokens[from, to) as ONE llama_process(DECODE) call (a batch). `output_mask(i)` says whether the logits of
// token i are wanted. Positions are explicit (= index in the sequence). Returns false on error.
template <class OutFn>
static inline bool decode_range(Runtime & rt, const std::vector<llama_token> & toks, int from, int to, OutFn want_output) {
    common_batch b(rt.ctx);
    for (int i = from; i < to; ++i) b.add(toks[i], i, 0, want_output(i));
    int rc = llama_process(rt.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    if (rc != 0) {
        fprintf(stderr, "oracle: llama_process failed rc=%d at positions [%d,%d)\n", rc, from, to);
        return false;
    }
    return true;
}

// ---- logits utilities --------------------------------------------------------------------------------------------
struct TopK {
    std::vector<int32_t> ids;
    std::vector<float>   val;
    double lse = 0.0;          // logsumexp over the whole vocabulary (double accumulation)
    int32_t argmax = -1;
};

// top-k by value, ties broken by the lower token id (deterministic); NaN sorts last
static inline TopK top_k(const float * logits, int n, int k) {
    TopK r;
    std::vector<int32_t> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    auto cmp = [&](int32_t a, int32_t b) {
        float va = logits[a], vb = logits[b];
        bool na = std::isnan(va), nb = std::isnan(vb);
        if (na != nb) return nb;           // non-NaN first
        if (va != vb) return va > vb;
        return a < b;
    };
    k = std::min(k, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
    r.ids.assign(idx.begin(), idx.begin() + k);
    for (int i = 0; i < k; ++i) r.val.push_back(logits[r.ids[i]]);
    r.argmax = r.ids.empty() ? -1 : r.ids[0];
    double mx = -INFINITY;
    for (int i = 0; i < n; ++i) if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += std::exp((double) logits[i] - mx);
    r.lse = mx + std::log(s);
    return r;
}

static inline std::string join_ids(const std::vector<int32_t> & v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += ','; s += std::to_string(v[i]); }
    return s;
}
static inline std::string join_vals(const std::vector<float> & v) {
    std::string s;
    char buf[48];
    for (size_t i = 0; i < v.size(); ++i) { if (i) s += ','; snprintf(buf, sizeof buf, "%.9g", (double) v[i]); s += buf; }
    return s;
}

// one line per position: pos, input token, argmax, logsumexp, top-k ids, top-k logits
struct Top64Writer {
    FILE * f = nullptr;
    int topk = 64;
    void open(const std::string & path) {
        f = fopen(path.c_str(), "w");
        if (!f) ofatal("cannot write %s", path.c_str());
        fprintf(f, "pos\ttoken\targmax\tlogsumexp\ttop%d_ids\ttop%d_logits\n", topk, topk);
    }
    void row(int pos, llama_token tok, const TopK & t) {
        fprintf(f, "%d\t%d\t%d\t%.9f\t%s\t%s\n", pos, tok, t.argmax, t.lse, join_ids(t.ids).c_str(), join_vals(t.val).c_str());
    }
    ~Top64Writer() { if (f) fclose(f); }
};

} // namespace oracle
