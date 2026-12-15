// oracle_acts: dump the activations (graph node outputs) of the single-token decode graph on the CPU.
//
//   oracle_acts --tokens IDS --out DIR [--full 0,1,2,7,23 | --full-last K | --all-full] [--filter REGEX]
//               [--prefix N] [--prefix-logits]
//
// Positions < --prefix are fed in batches (llama_process with up to --batch tokens, nothing recorded except, with
// --prefix-logits, their top-64). Every later position is fed as ONE token per llama_process call, with the
// evaluation callback (the mechanism of examples/eval-callback) looking at every graph node:
//   * a "full" position writes every node that matches --filter (default: all) as a raw little-endian file in
//     logical element order (dim 0 fastest, native dtype) and also gets its statistics in the index;
//   * any other position only gets statistics rows (sum, min, max) in the index.
// Files: DIR/index.tsv, DIR/data/pNNNNNN/ORD_name.bin, DIR/top64.tsv, DIR/logits/pNNNNNN.f32 (full positions: all
// n_vocab values), DIR/positions.tsv, DIR/meta.json.
#include "oracle_common.h"

#include <regex>
#include <set>
#include <sys/stat.h>

using namespace oracle;

static void usage() {
    fprintf(stderr,
        "usage: oracle_acts --tokens IDS --out DIR [options]\n"
        "  --tokens F         token ids (text ints, JSON array, or oracle_tok JSON)\n"
        "  --out DIR          output directory (created; existing files are overwritten)\n"
        "  --full LIST        positions dumped in full, e.g. 0,1,2,3,7,23 or 5-9 (others: statistics only)\n"
        "  --full-last K      the last K positions are dumped in full\n"
        "  --all-full         every single-fed position is dumped in full\n"
        "  --filter REGEX     only nodes whose name matches (regex_search) are written as files at full positions\n"
        "  --no-stats         do not write statistics rows for positions that are not full\n"
        "  --prefix N         feed positions 0..N-1 in batches of --batch tokens (fast), then single tokens\n"
        "  --prefix-logits    also record top-64 for the batch-fed prefix positions (logits of every prefix token)\n"
        "  --dump-prefix      also dump the nodes of the batched (prefill) graph: one full dump per prefix batch, its pos column is the\n"
        "                     first position of the batch and the shapes carry n_tokens (honours --filter and --view-max)\n"
        "  --view-max BYTES   views, reshapes, permutes, cache writes and state copies bigger than this are indexed but not written (default 65536)\n"
        "%s", COMMON_OPTS_HELP);
    exit(2);
}

struct Dumper {
    bool        active = false;     // inside a single-token decode that we record
    bool        full = false;       // this position is dumped in full
    bool        stats = true;       // write statistics rows when not full
    int         pos = 0;
    int         ord = 0;
    bool        has_filter = false;
    std::regex  filter;
    std::string dir;                // pNNNNNN directory for the data files of the current position
    FILE *      idx = nullptr;
    size_t      view_max = 65536;
    std::set<const ggml_tensor *> seen;     // input tensors already recorded at this position
    uint64_t    bytes_written = 0;
    uint64_t    files_written = 0;
    std::vector<uint8_t> tmp;
};

static std::string sanitize(const char * n) {
    std::string s = n && *n ? n : "unnamed";
    for (char & c : s) if (!(isalnum((unsigned char) c) || c == '.' || c == '-' || c == '_')) c = '_';
    if (s.size() > 80) s.resize(80);
    return s;
}

// Nodes that only alias or copy data that another node already holds (views of a producer, the whole-cache result of a
// cache write, the state copy into the recurrent cache). Big ones are indexed (with statistics) but not written.
static bool is_alias_op(const ggml_tensor * t) {
    return t->view_src != nullptr || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_DUP;
}

static bool is_plain_type(ggml_type ty) {
    switch (ty) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_I8:  case GGML_TYPE_I16: case GGML_TYPE_I32: case GGML_TYPE_I64: return true;
        default: return false;
    }
}

static inline double elem_value(const uint8_t * p, ggml_type ty) {
    switch (ty) {
        case GGML_TYPE_F32:  { float v;   memcpy(&v, p, 4); return v; }
        case GGML_TYPE_F16:  { ggml_fp16_t v; memcpy(&v, p, 2); return ggml_fp16_to_fp32(v); }
        case GGML_TYPE_BF16: { ggml_bf16_t v; memcpy(&v, p, 2); return ggml_bf16_to_fp32(v); }
        case GGML_TYPE_I8:   return *(const int8_t *) p;
        case GGML_TYPE_I16:  { int16_t v; memcpy(&v, p, 2); return v; }
        case GGML_TYPE_I32:  { int32_t v; memcpy(&v, p, 4); return v; }
        case GGML_TYPE_I64:  { int64_t v; memcpy(&v, p, 8); return (double) v; }
        default: return 0;
    }
}

struct Stat { double sum = 0, mn = INFINITY, mx = -INFINITY; int64_t nan = 0, inf = 0, n = 0; };

// statistics over the finite elements; NaN and Inf are counted separately
static Stat tensor_stat(const ggml_tensor * t) {
    Stat s;
    const uint8_t * base = (const uint8_t *) t->data;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        const uint8_t * row = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
            double v = elem_value(row + i0 * t->nb[0], t->type);
            s.n++;
            if (std::isnan(v)) { s.nan++; continue; }
            if (std::isinf(v)) { s.inf++; continue; }
            s.sum += v;
            if (v < s.mn) s.mn = v;
            if (v > s.mx) s.mx = v;
        }
    }
    return s;
}

// logical-order copy: dim 0 fastest, no padding, native element type
static void gather_logical(const ggml_tensor * t, std::vector<uint8_t> & out) {
    const size_t ts = ggml_type_size(t->type);
    const int64_t n = ggml_nelements(t);
    out.resize((size_t) n * ts);
    const uint8_t * base = (const uint8_t *) t->data;
    if (ggml_is_contiguous(t)) { memcpy(out.data(), base, out.size()); return; }
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        const uint8_t * row = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
        if (t->nb[0] == ts) { memcpy(out.data() + o, row, (size_t) t->ne[0] * ts); o += (size_t) t->ne[0] * ts; }
        else for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) { memcpy(out.data() + o, row + i0 * t->nb[0], ts); o += ts; }
    }
}

static std::string shape_str(const ggml_tensor * t) {
    char b[96];
    snprintf(b, sizeof b, "%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    return b;
}

static void record(Dumper * d, const ggml_tensor * t, bool is_input_row) {
    const bool plain = is_plain_type(t->type);
    const bool alias = is_alias_op(t);
    const int  ord   = d->ord++;
    const std::string name = t->name[0] ? t->name : "";
    std::string note;
    if (is_input_row) note += "graph_input;";
    if (t->view_src) {
        char b[160];
        snprintf(b, sizeof b, "view_of=%s+%zu;", t->view_src->name[0] ? t->view_src->name : "unnamed",
                 (size_t) ((const uint8_t *) t->data - (const uint8_t *) t->view_src->data));
        note += b;
    }
    if (!plain) note += std::string("not_dumped_type=") + ggml_type_name(t->type) + ";";
    if (!ggml_backend_buffer_is_host(t->buffer)) note += "non_host_buffer;";

    std::string srcs;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!t->src[i]) continue;
        if (!srcs.empty()) srcs += ';';
        srcs += t->src[i]->name[0] ? t->src[i]->name : "unnamed";
    }
    if (srcs.empty()) srcs = "-";

    std::string file = "-";
    Stat st;
    const bool have_data = plain && ggml_backend_buffer_is_host(t->buffer) && t->data && ggml_nbytes(t) > 0;
    const bool big_alias = alias && ggml_nbytes(t) > d->view_max;
    const bool want_file = d->full && have_data && (!d->has_filter || std::regex_search(name, d->filter)) && !big_alias;
    const bool want_stat = have_data && (d->full || d->stats);
    if (have_data && (want_stat || want_file)) st = tensor_stat(t);
    if (d->full && have_data && big_alias && (!d->has_filter || std::regex_search(name, d->filter)))
        note += "alias_over_view_max_not_written;";

    if (want_file) {
        char fn[512];
        snprintf(fn, sizeof fn, "%05d_%s.bin", ord, sanitize(t->name).c_str());
        std::string path = d->dir + "/" + fn;
        gather_logical(t, d->tmp);
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) ofatal("cannot write %s", path.c_str());
        fwrite(d->tmp.data(), 1, d->tmp.size(), f);
        fclose(f);
        d->bytes_written += d->tmp.size();
        d->files_written++;
        // path relative to the output dir: data/pNNNNNN/file
        char rel[64];
        snprintf(rel, sizeof rel, "data/p%06d/", d->pos);
        file = std::string(rel) + fn;
    }

    if (!(want_stat || want_file) && !d->full) return;     // stats-only position with --no-stats
    if (!want_stat && !want_file && d->full && !have_data) { /* index the row anyway, no numbers */ }

    char sum[40] = "-", mn[40] = "-", mx[40] = "-";
    if (have_data && st.n > 0) {
        snprintf(sum, sizeof sum, "%.9g", st.sum);
        if (st.mn <= st.mx) { snprintf(mn, sizeof mn, "%.9g", st.mn); snprintf(mx, sizeof mx, "%.9g", st.mx); }
    }
    fprintf(d->idx, "%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%d\t%" PRId64 "\t%" PRId64 "\t%s\t%s\n",
            d->pos, name.empty() ? "-" : name.c_str(), ggml_op_desc(t), shape_str(t).c_str(), ggml_type_name(t->type), file.c_str(),
            sum, mn, mx, ord, st.nan, st.inf, srcs.c_str(), note.empty() ? "-" : note.c_str());
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    Dumper * d = (Dumper *) ud;
    if (!d->active) return false;     // prefix: no data wanted, the scheduler computes in large chunks
    if (ask) return true;
    // graph inputs (token ids, positions, masks, cache indices, ...) are leaves, not nodes: pick them up here
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * s = t->src[i];
        if (s && (s->flags & GGML_TENSOR_FLAG_INPUT) && d->seen.insert(s).second) record(d, s, true);
    }
    record(d, t, false);
    return true;
}

static std::set<int> parse_list(const std::string & s) {
    std::set<int> r;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        size_t dash = item.find('-', 1);
        if (dash != std::string::npos) {
            int a = atoi(item.substr(0, dash).c_str()), b = atoi(item.substr(dash + 1).c_str());
            for (int i = a; i <= b; ++i) r.insert(i);
        } else r.insert(atoi(item.c_str()));
    }
    return r;
}

int main(int argc, char ** argv) {
    Options o;
    Dumper d;
    std::string tokens_path, out_dir, full_list, filter;
    int full_last = 0, prefix = 0;
    bool all_full = false, prefix_logits = false, dump_prefix = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--out") out_dir = need();
        else if (a == "--full") full_list = need();
        else if (a == "--full-last") full_last = atoi(need());
        else if (a == "--all-full") all_full = true;
        else if (a == "--filter") filter = need();
        else if (a == "--no-stats") d.stats = false;
        else if (a == "--prefix") prefix = atoi(need());
        else if (a == "--prefix-logits") prefix_logits = true;
        else if (a == "--dump-prefix") dump_prefix = true;
        else if (a == "--view-max") d.view_max = (size_t) atoll(need());
        else if (a == "-h" || a == "--help") usage();
        else if (!parse_common_opt(o, argc, argv, i)) { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); }
    }
    if (tokens_path.empty() || out_dir.empty()) usage();
    std::vector<llama_token> toks = read_ids(tokens_path);
    const int N = (int) toks.size();
    if (N == 0) ofatal("no tokens");
    if (prefix < 0 || prefix > N) ofatal("--prefix must be in [0, %d]", N);
    o.n_ctx = std::max(o.n_ctx, N + 8);

    std::set<int> full = parse_list(full_list);
    for (int k = 0; k < full_last; ++k) if (N - 1 - k >= 0) full.insert(N - 1 - k);
    if (all_full) for (int i = prefix; i < N; ++i) full.insert(i);
    for (int p : full) if (p < 0 || p >= N) ofatal("full position %d outside [0,%d)", p, N);
    for (int p : full) if (p < prefix) ofatal("full position %d is inside the batch-fed prefix [0,%d): it cannot be dumped", p, prefix);

    if (!filter.empty()) { d.has_filter = true; try { d.filter = std::regex(filter, std::regex::optimize); } catch (const std::exception & e) { ofatal("bad --filter: %s", e.what()); } }
    for (const char * sub : { "", "/data", "/logits" })
        if (system(("mkdir -p '" + out_dir + sub + "'").c_str()) != 0) ofatal("mkdir %s", out_dir.c_str());

    d.idx = fopen((out_dir + "/index.tsv").c_str(), "w");
    if (!d.idx) ofatal("cannot write index.tsv");
    fprintf(d.idx, "pos\tname\top\tshape\tdtype\tfile\tsum\tmin\tmax\tord\tnan\tinf\tsrcs\tnote\n");

    double t0 = now_s();
    Runtime rt;
    load_runtime(rt, o, eval_cb, &d);
    double t_load = now_s() - t0;
    for (llama_token t : toks) if (t < 0 || t >= rt.n_vocab) ofatal("token id %d outside the vocabulary (%d)", t, rt.n_vocab);

    Top64Writer w;
    w.open(out_dir + "/top64.tsv");
    FILE * pf = fopen((out_dir + "/positions.tsv").c_str(), "w");
    fprintf(pf, "pos\ttoken\tfed\tfull\tn_nodes_recorded\tseconds\targmax\n");

    // ---- prefix in batches ----
    double t1 = now_s();
    for (int from = 0; from < prefix; from += o.n_batch) {
        int to = std::min(from + o.n_batch, prefix);
        d.active = dump_prefix;
        if (dump_prefix) {
            d.pos = from; d.ord = 0; d.full = true; d.seen.clear();
            char pd[64];
            snprintf(pd, sizeof pd, "/data/p%06d", from);
            d.dir = out_dir + pd;
            if (system(("mkdir -p '" + d.dir + "'").c_str()) != 0) ofatal("mkdir %s", d.dir.c_str());
        }
        bool okb = decode_range(rt, toks, from, to, [&](int i) { return prefix_logits || i == prefix - 1; });
        d.active = false;
        if (!okb) return 1;
        if (prefix_logits) {
            for (int i = from; i < to; ++i) {
                const float * lg = llama_get_logits_ith(rt.ctx, i - from);
                TopK t = top_k(lg, rt.n_vocab, 64);
                w.row(i, toks[i], t);
                fprintf(pf, "%d\t%d\tbatch\t0\t0\t0\t%d\n", i, toks[i], t.argmax);
            }
        } else {
            for (int i = from; i < to; ++i) fprintf(pf, "%d\t%d\tbatch\t0\t0\t0\t-\n", i, toks[i]);
        }
        fprintf(stderr, "oracle_acts: prefix %d/%d tokens, %.1f s\n", to, prefix, now_s() - t1);
    }
    double t_prefix = now_s() - t1;

    // ---- single tokens ----
    double t2 = now_s();
    for (int p = prefix; p < N; ++p) {
        d.active = true;
        d.pos = p;
        d.ord = 0;
        d.full = full.count(p) > 0;
        d.seen.clear();
        char pd[64];
        snprintf(pd, sizeof pd, "/data/p%06d", p);
        d.dir = out_dir + pd;
        if (d.full && system(("mkdir -p '" + d.dir + "'").c_str()) != 0) ofatal("mkdir %s", d.dir.c_str());
        double tp = now_s();
        bool ok = decode_range(rt, toks, p, p + 1, [](int) { return true; });
        d.active = false;
        if (!ok) return 1;
        const float * lg = llama_get_logits_ith(rt.ctx, 0);
        if (!lg) ofatal("no logits at position %d", p);
        TopK t = top_k(lg, rt.n_vocab, 64);
        w.row(p, toks[p], t);
        if (d.full) {
            char lf[64];
            snprintf(lf, sizeof lf, "/logits/p%06d.f32", p);
            FILE * f = fopen((out_dir + lf).c_str(), "wb");
            if (!f) ofatal("cannot write logits file");
            fwrite(lg, sizeof(float), rt.n_vocab, f);
            fclose(f);
        }
        fprintf(pf, "%d\t%d\tsingle\t%d\t%d\t%.3f\t%d\n", p, toks[p], d.full ? 1 : 0, d.ord, now_s() - tp, t.argmax);
        fflush(pf); fflush(d.idx);
        fprintf(stderr, "oracle_acts: pos %d/%d (%s) nodes=%d, %.2f s\n", p + 1, N, d.full ? "full" : "stats", d.ord, now_s() - tp);
    }
    double t_single = now_s() - t2;
    fclose(pf);
    fclose(d.idx);

    MemInfo mi = mem_info();
    njson meta;
    meta["tool"] = "oracle_acts";
    meta["tokens_file"] = tokens_path;
    meta["n_tokens"] = N;
    meta["prefix"] = prefix;
    meta["prefix_logits"] = prefix_logits;
    meta["dump_prefix"] = dump_prefix;
    meta["full_positions"] = std::vector<int>(full.begin(), full.end());
    meta["filter"] = filter;
    meta["threads"] = o.threads;
    meta["threads_batch"] = o.threads_b > 0 ? o.threads_b : o.threads;
    meta["n_batch"] = o.n_batch;
    meta["load_mtp"] = o.load_mtp;
    meta["no_repack"] = o.no_repack;
    meta["model"] = o.model;
    meta["ngram"] = o.no_ngram ? "" : o.ngram;
    meta["flash_attn_arg"] = o.flash_attn;
    meta["cache_type_k"] = ggml_type_name(o.type_k);
    meta["cache_type_v"] = ggml_type_name(o.type_v);
    meta["load_seconds"] = t_load;
    meta["prefix_seconds"] = t_prefix;
    meta["single_seconds"] = t_single;
    meta["bytes_written"] = (uint64_t) d.bytes_written;
    meta["files_written"] = (uint64_t) d.files_written;
    meta["peak_rss_kb"] = mi.hwm_kb;
    meta["rss_anon_kb"] = mi.rss_anon_kb;
    meta["rss_file_kb"] = mi.rss_file_kb;
    meta["system_info"] = llama_print_system_info();
    std::ofstream(out_dir + "/meta.json") << meta.dump(1, ' ', false, njson::error_handler_t::replace) << "\n";
    fprintf(stderr, "oracle_acts: done: load %.1f s, prefix %.1f s, single %.1f s, wrote %.2f GB in %" PRIu64 " files, peak RSS %.1f GB\n",
            t_load, t_prefix, t_single, d.bytes_written / 1e9, d.files_written, mi.hwm_kb / 1048576.0);
    return 0;
}
