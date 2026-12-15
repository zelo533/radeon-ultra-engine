// oracle_mtp: reference activations of llama.cpp's MTP draft graph (block 40) on the CPU, in the oracle_acts dump format.
// Written for src/ref (rue-ref draft is checked against it); builds standalone like tools/oracle (see build_oracle_mtp.sh).
//
//   oracle_mtp --tokens IDS --out DIR [--full LIST]
//
// The target model decodes the tokens ONE AT A TIME (single-token decode graph) and exports its h_nextn row of every
// position (the trunk residual after layer 39, before the final mixer). The MTP context then decodes, for every position i,
// the token x_i with the state h_{i-1} (zeros for i = 0) = the pairing of common/speculative.cpp, and its graph nodes are
// dumped at the --full positions (index.tsv + data/, like oracle_acts) together with the top-64 of its logits.
#include "oracle_common.h"

#include <regex>
#include <set>
#include <sys/stat.h>

using namespace oracle;

namespace {
struct Dumper {
    bool active = false, full = false;
    int pos = 0, ord = 0;
    std::string dir;
    FILE * idx = nullptr;
    size_t view_max = 65536;
    std::set<const ggml_tensor *> seen;
    std::vector<uint8_t> tmp;
};

std::string sanitize(const char * n) {
    std::string s = n && *n ? n : "unnamed";
    for (char & c : s) if (!(isalnum((unsigned char) c) || c == '.' || c == '-' || c == '_')) c = '_';
    if (s.size() > 80) s.resize(80);
    return s;
}
bool is_alias_op(const ggml_tensor * t) {
    return t->view_src != nullptr || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_CPY || t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_DUP;
}
bool is_plain_type(ggml_type ty) {
    return ty == GGML_TYPE_F32 || ty == GGML_TYPE_I32 || ty == GGML_TYPE_I64 || ty == GGML_TYPE_F16 || ty == GGML_TYPE_BF16;
}
void gather_logical(const ggml_tensor * t, std::vector<uint8_t> & out) {
    const size_t ts = ggml_type_size(t->type);
    out.resize((size_t) ggml_nelements(t) * ts);
    const uint8_t * base = (const uint8_t *) t->data;
    size_t o = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        const uint8_t * row = base + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
        for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) { memcpy(out.data() + o, row + i0 * t->nb[0], ts); o += ts; }
    }
}
std::string shape_str(const ggml_tensor * t) {
    char b[96];
    snprintf(b, sizeof b, "%" PRId64 "x%" PRId64 "x%" PRId64 "x%" PRId64, t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
    return b;
}

void record(Dumper * d, const ggml_tensor * t, bool is_input_row) {
    const int ord = d->ord++;
    const bool plain = is_plain_type(t->type) && ggml_backend_buffer_is_host(t->buffer) && t->data && ggml_nbytes(t) > 0;
    const bool big_alias = is_alias_op(t) && ggml_nbytes(t) > d->view_max;
    std::string srcs;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!t->src[i]) continue;
        if (!srcs.empty()) srcs += ';';
        srcs += t->src[i]->name[0] ? t->src[i]->name : "unnamed";
    }
    if (srcs.empty()) srcs = "-";
    std::string file = "-";
    if (plain && !big_alias && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_I32)) {
        char fn[512];
        snprintf(fn, sizeof fn, "%05d_%s.bin", ord, sanitize(t->name).c_str());
        gather_logical(t, d->tmp);
        FILE * f = fopen((d->dir + "/" + fn).c_str(), "wb");
        if (!f) ofatal("cannot write %s", fn);
        fwrite(d->tmp.data(), 1, d->tmp.size(), f);
        fclose(f);
        char rel[64];
        snprintf(rel, sizeof rel, "data/p%06d/", d->pos);
        file = std::string(rel) + fn;
    }
    fprintf(d->idx, "%d\t%s\t%s\t%s\t%s\t%s\t-\t-\t-\t%d\t0\t0\t%s\t%s\n", d->pos, t->name[0] ? t->name : "-", ggml_op_desc(t), shape_str(t).c_str(),
            ggml_type_name(t->type), file.c_str(), ord, srcs.c_str(), is_input_row ? "graph_input;" : "-");
}

bool eval_cb(struct ggml_tensor * t, bool ask, void * ud) {
    Dumper * d = (Dumper *) ud;
    if (!d->active || !d->full) return false;
    if (ask) return true;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * s = t->src[i];
        if (s && (s->flags & GGML_TENSOR_FLAG_INPUT) && d->seen.insert(s).second) record(d, s, true);
    }
    record(d, t, false);
    return true;
}

std::set<int> parse_list(const std::string & s) {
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
}  // namespace

int main(int argc, char ** argv) {
    Options o;
    o.load_mtp = true;
    std::string tokens_path, out_dir, full_list = "0";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--out") out_dir = need();
        else if (a == "--full") full_list = need();
        else if (!parse_common_opt(o, argc, argv, i)) ofatal("unknown option %s", a.c_str());
    }
    if (tokens_path.empty() || out_dir.empty()) ofatal("usage: oracle_mtp --tokens IDS --out DIR [--full LIST]");
    std::vector<llama_token> toks = read_ids(tokens_path);
    const int N = (int) toks.size();
    o.n_ctx = std::max(o.n_ctx, N + 8);
    const std::set<int> full = parse_list(full_list);
    for (const char * sub : { "", "/data", "/logits" })
        if (system(("mkdir -p '" + out_dir + sub + "'").c_str()) != 0) ofatal("mkdir %s", out_dir.c_str());
    Dumper d;
    d.idx = fopen((out_dir + "/index.tsv").c_str(), "w");
    fprintf(d.idx, "pos\tname\top\tshape\tdtype\tfile\tsum\tmin\tmax\tord\tnan\tinf\tsrcs\tnote\n");

    Runtime rt;
    load_runtime(rt, o, nullptr, nullptr);      // target context (no callback)
    llama_set_embeddings_nextn(rt.ctx, true, false);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx; cp.n_batch = o.n_batch; cp.n_ubatch = o.n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = o.threads; cp.n_threads_batch = o.threads;
    cp.offload_kqv = false; cp.op_offload = false; cp.type_k = o.type_k; cp.type_v = o.type_v;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = rt.ctx;
    cp.n_rs_seq = 0;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &d;
    llama_context * mctx = llama_init_from_model(rt.model, cp);
    if (!mctx) ofatal("failed to create the MTP context (the model needs the MTP block: --load-mtp)");
    llama_set_embeddings_nextn(mctx, true, true);
    const int n_embd = llama_model_n_embd_out(rt.model);

    Top64Writer w;
    w.open(out_dir + "/top64.tsv");
    std::vector<float> h_prev(n_embd, 0.0f), h_cur(n_embd);
    FILE * hf = fopen((out_dir + "/h_nextn.f32").c_str(), "wb");     // the target's h_nextn of every position, N rows x n_embd floats
    for (int i = 0; i < N; ++i) {
        // target: one token
        {
            common_batch b(rt.ctx);
            b.add(toks[i], i, 0, true);
            if (llama_process(rt.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) ofatal("target decode failed at %d", i);
            const float * h = llama_get_embeddings_nextn_ith(rt.ctx, 0);
            if (!h) ofatal("no nextn embeddings at %d", i);
            memcpy(h_cur.data(), h, n_embd * sizeof(float));
            fwrite(h_cur.data(), sizeof(float), n_embd, hf);
        }
        // draft head: token x_i with h_{i-1}
        d.active = true; d.full = full.count(i) > 0; d.pos = i; d.ord = 0; d.seen.clear();
        char pd[64];
        snprintf(pd, sizeof pd, "/data/p%06d", i);
        d.dir = out_dir + pd;
        if (d.full && system(("mkdir -p '" + d.dir + "'").c_str()) != 0) ofatal("mkdir %s", d.dir.c_str());
        common_batch b(mctx);
        const int idx = b.add(toks[i], i, 0, true);
        b.set_embd_state(idx, { h_prev.data(), 1, (size_t) n_embd });
        const int rc = llama_process(mctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        d.active = false;
        if (rc != 0) ofatal("MTP decode failed at %d (rc=%d)", i, rc);
        const float * lg = llama_get_logits_ith(mctx, 0);
        if (!lg) ofatal("no MTP logits at %d", i);
        TopK t = top_k(lg, rt.n_vocab, 64);
        w.row(i, toks[i], t);
        if (d.full) {
            char lf[64];
            snprintf(lf, sizeof lf, "/logits/p%06d.f32", i);
            FILE * f = fopen((out_dir + lf).c_str(), "wb");
            fwrite(lg, sizeof(float), rt.n_vocab, f);
            fclose(f);
        }
        fflush(d.idx);
        h_prev = h_cur;
        fprintf(stderr, "oracle_mtp: pos %d/%d (%s) nodes=%d argmax %d\n", i + 1, N, d.full ? "full" : "-", d.ord, t.argmax);
    }
    fclose(d.idx);
    fclose(hf);
    llama_free(mctx);
    return 0;
}
