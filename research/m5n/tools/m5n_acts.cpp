// m5n_acts: for each prompt (one per line of a text file, "\n" escaped as \\n), run the prompt and keep the residual streams
// after every block ("l_out-<il>") at the LAST prompt token. Output: float32 [n_prompts][n_layer][n_stream][n_embd] (raw, little endian)
// plus "OK n_prompts n_layer n_stream n_embd" on stderr. Optional env: N_GPU_LAYERS, EXPS_CPU, N_THREADS, PREFIX, SUFFIX (wrapped around
// every prompt; special tokens are parsed).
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

struct Cap { int n_layer = 0; int n_embd = 0; int n_stream = 3; std::vector<float> buf; int last = 0; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    const bool want = strncmp(t->name, "l_out-", 6) == 0;
    if (ask) return want;
    if (!want) return true;
    Cap * c = (Cap *) ud;
    int il = atoi(t->name + 6);
    if (il < 0 || il >= c->n_layer) return true;
    // streams: ne0 = n_stream, ne1 = n_embd*n_tokens, contiguous; take the last token's n_stream*n_embd values
    const size_t per_tok = (size_t) c->n_stream * c->n_embd;
    if (t->type != GGML_TYPE_F32 || (size_t) t->ne[0] * t->ne[1] < per_tok) return true;
    const size_t n_tok = ((size_t) t->ne[0] * t->ne[1]) / per_tok;
    std::vector<float> tmp(per_tok);
    ggml_backend_tensor_get(t, tmp.data(), (n_tok - 1) * per_tok * sizeof(float), per_tok * sizeof(float));
    // reorder to [stream][embd]
    float * dst = c->buf.data() + (size_t) il * per_tok;
    for (int e = 0; e < c->n_embd; ++e)
        for (int s = 0; s < c->n_stream; ++s) dst[(size_t) s * c->n_embd + e] = tmp[(size_t) e * c->n_stream + s];
    return true;
}

static std::string unescape(const std::string & s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') { o += '\n'; ++i; } else o += s[i];
    }
    return o;
}

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: m5n_acts MODEL PROMPTS.txt OUT.f32\n"); return 2; }
    const int ngl = getenv("N_GPU_LAYERS") ? atoi(getenv("N_GPU_LAYERS")) : 0;
    const int nth = getenv("N_THREADS") ? atoi(getenv("N_THREADS")) : 16;
    const std::string pre = getenv("PREFIX") ? unescape(getenv("PREFIX")) : "";
    const std::string suf = getenv("SUFFIX") ? unescape(getenv("SUFFIX")) : "";
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    static llama_model_tensor_buft_override ov[2];
    if (getenv("EXPS_CPU")) { ov[0].pattern = "exps"; ov[0].buft = ggml_backend_cpu_buffer_type(); ov[1] = {nullptr, nullptr}; mp.tensor_buft_overrides = ov; }
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    Cap cap; cap.n_layer = llama_model_n_layer(model); cap.n_embd = llama_model_n_embd(model);
    cap.buf.assign((size_t) cap.n_layer * cap.n_stream * cap.n_embd, 0.f);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_threads = nth; cp.n_threads_batch = nth;
    cp.cb_eval = cb; cp.cb_eval_user_data = &cap;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 1; }
    std::ifstream in(argv[2]); std::string line; int np = 0;
    FILE * out = fopen(argv[3], "wb");
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::string text = pre + unescape(line) + suf;
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), true, true);
        if (n <= 0 || n > 2000) { fprintf(stderr, "skip prompt %d (n=%d)\n", np, n); continue; }
        toks.resize(n);
        llama_memory_clear(llama_get_memory(ctx), true);
        std::fill(cap.buf.begin(), cap.buf.end(), 0.f);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), n))) { fprintf(stderr, "decode failed\n"); return 1; }
        fwrite(cap.buf.data(), sizeof(float), cap.buf.size(), out);
        ++np;
        if (np % 32 == 0) fprintf(stderr, "prompts %d\n", np);
    }
    fclose(out);
    fprintf(stderr, "OK %d %d %d %d\n", np, cap.n_layer, cap.n_stream, cap.n_embd);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
