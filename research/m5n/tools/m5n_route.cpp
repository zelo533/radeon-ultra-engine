// m5n_route: record the routed expert ids of every MoE layer for every token of some text files.
// Output: binary file, records of {int32 layer, int32 n_tok, int32 n_used, int32 ids[n_used*n_tok]} in decode order,
// plus a text index (file, chunk, tokens) on stderr. Prompt processing only (no generation).
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>

struct Ctx { FILE * out; long records = 0; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    const char * n = t->name;
    const bool want = strncmp(n, "ffn_moe_topk-", 13) == 0;
    if (ask) return want;
    if (!want) return true;
    Ctx * c = (Ctx *) ud;
    int il = atoi(n + 13);
    int n_used = (int) t->ne[0];
    int n_tok = (int) t->ne[1];
    std::vector<int32_t> ids((size_t) n_used * n_tok);
    // the tensor may be a view; copy row by row
    for (int j = 0; j < n_tok; ++j) {
        ggml_backend_tensor_get(t, ids.data() + (size_t) j * n_used, (size_t) j * t->nb[1], (size_t) n_used * sizeof(int32_t));
    }
    int32_t hdr[3] = { il, n_tok, n_used };
    fwrite(hdr, sizeof hdr, 1, c->out);
    fwrite(ids.data(), sizeof(int32_t), ids.size(), c->out);
    c->records++;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: m5n_route MODEL OUT.bin FILE... [env N_CTX, N_BATCH, N_GPU_LAYERS, N_THREADS]\n"); return 2; }
    const int n_ctx = getenv("N_CTX") ? atoi(getenv("N_CTX")) : 4096;
    const int n_batch = getenv("N_BATCH") ? atoi(getenv("N_BATCH")) : 512;
    const int ngl = getenv("N_GPU_LAYERS") ? atoi(getenv("N_GPU_LAYERS")) : 0;
    const int nth = getenv("N_THREADS") ? atoi(getenv("N_THREADS")) : 16;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    static llama_model_tensor_buft_override ov[2];
    if (getenv("EXPS_CPU")) {   // keep routed experts in host memory (like -ot exps=CPU)
        ov[0].pattern = "exps"; ov[0].buft = ggml_backend_cpu_buffer_type();
        ov[1].pattern = nullptr; ov[1].buft = nullptr;
        mp.tensor_buft_overrides = ov;
    }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    Ctx c; c.out = fopen(argv[2], "wb");
    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.n_ubatch = n_batch;
    cp.n_threads = nth; cp.n_threads_batch = nth;
    cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    long total = 0;
    for (int f = 3; f < argc; ++f) {
        std::ifstream in(argv[f]); std::stringstream ss; ss << in.rdbuf(); std::string text = ss.str();
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, true);
        if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, true); }
        toks.resize(n);
        int chunk = 0;
        for (int s = 0; s < n; s += n_ctx, ++chunk) {
            llama_memory_clear(llama_get_memory(ctx), true);
            int e = std::min(n, s + n_ctx);
            for (int b = s; b < e; b += n_batch) {
                int m = std::min(n_batch, e - b);
                llama_batch batch = llama_batch_get_one(toks.data() + b, m);
                if (llama_decode(ctx, batch)) { fprintf(stderr, "decode failed\n"); return 1; }
            }
            fprintf(stderr, "INDEX\t%s\t%d\t%d\t%ld\n", argv[f], chunk, e - s, c.records);
            total += e - s;
        }
    }
    fclose(c.out);
    fprintf(stderr, "DONE tokens=%ld records=%ld\n", total, c.records);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
