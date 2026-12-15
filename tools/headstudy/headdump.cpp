// headdump: records result_norm (x_final, the 2048 floats the output head multiplies) at EVERY position of a token file.
//   headdump --tokens IDS --out FILE.f32 [--chunk N] [common oracle options]
// Tokens are fed in batches of --batch with an output requested for every token (llama.cpp prefill graph); the eval
// callback copies the node named "result_norm" ([2048, T]) of each batch. Output: float32 little-endian, N x 2048, row i =
// position i. Built by tools/headstudy/build.sh against the llama.cpp tree (like the oracle tools).
#include "oracle_common.h"

using namespace oracle;

struct Cap { std::vector<float> * out = nullptr; int64_t rows = 0; };

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    Cap * c = (Cap *) ud;
    const bool want = t->name[0] == 'r' && strcmp(t->name, "result_norm") == 0;
    if (ask) return want;
    if (!want) return true;
    if (t->type != GGML_TYPE_F32 || t->ne[0] != 2048) ofatal("result_norm has an unexpected type/shape");
    const int64_t T = t->ne[1];
    size_t o = c->out->size();
    c->out->resize(o + (size_t) T * 2048);
    for (int64_t i = 0; i < T; ++i)
        ggml_backend_tensor_get(t, c->out->data() + o + (size_t) i * 2048, i * t->nb[1], 2048 * sizeof(float));
    c->rows += T;
    return true;
}

int main(int argc, char ** argv) {
    Options o;
    std::string tokens_path, out_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--out") out_path = need();
        else if (!parse_common_opt(o, argc, argv, i)) ofatal("unknown option %s", a.c_str());
    }
    if (tokens_path.empty() || out_path.empty()) ofatal("usage: headdump --tokens IDS --out FILE.f32");
    std::vector<llama_token> toks = read_ids(tokens_path);
    o.n_ctx = std::max(o.n_ctx, (int) toks.size() + 8);
    std::vector<float> buf;
    Cap cap; cap.out = &buf;
    Runtime rt;
    load_runtime(rt, o, cb, &cap);
    FILE * f = fopen(out_path.c_str(), "wb");
    if (!f) ofatal("cannot write %s", out_path.c_str());
    double t0 = now_s();
    for (int from = 0; from < (int) toks.size(); from += o.n_batch) {
        int to = std::min<int>(from + o.n_batch, toks.size());
        buf.clear();
        if (!decode_range(rt, toks, from, to, [](int) { return true; })) return 1;
        if ((int) buf.size() != (to - from) * 2048) ofatal("got %zu floats for %d positions", buf.size(), to - from);
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fprintf(stderr, "headdump: %d/%zu positions, %.1f s\n", to, toks.size(), now_s() - t0);
    }
    fclose(f);
    return 0;
}
