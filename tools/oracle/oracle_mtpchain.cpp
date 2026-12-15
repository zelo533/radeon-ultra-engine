// oracle_mtpchain: llama.cpp's MTP DRAFT CHAIN as an oracle for the CPU reference (Reference::draft_step chained).
// Written for the policy study (validation of the chain semantics: which h and which position feed
// draft row 2, 3, ...). Builds like oracle_mtp (see tools/oracle/oracle_mtpchain.sh).
//
//   oracle_mtpchain --tokens IDS --out OUT.jsonl [--depth 4] [--from A] [--h-out H.f32] [--h-in H.f32]
//
// What it replays is common/speculative.cpp `common_speculative_impl_draft_mtp` for a single sequence, non-chained heads
// (n_mtp_layers == 1, our file), greedy, params.p_min = 0:
//   * the target decodes the tokens one at a time and exports h_nextn of every position (the trunk residual after layer 39,
//     before the final mixer);
//   * catch-up (process()): the MTP row of position i takes token x_i and h_{i-1} (zeros for i = 0) and writes the MTP cell i;
//   * draft (draft()): at an anchor i (the last emitted token) the first draft row is the same (x_i, h_{i-1}) at position i
//     (its cell is the catch-up cell); every further row k = 1..depth-1 takes the PREVIOUS draft token (the argmax of the
//     top-10 sampler = the argmax of the logits) at position i + k and the previous MTP row's OWN h_out
//     (`llama_get_embeddings_nextn_ith(ctx_dft, ...)` = node h_nextn-40, the residual after the block's FFN, before its head
//     mixer), and writes the provisional cells i + k;
//   * after the round the provisional cells (positions > i) are removed (the server does llama_memory_seq_rm on rejection;
//     the next catch-up rewrites them).
// Output: one JSON object per anchor i >= from: {"a":i,"tok":[d1..dD],"l1":[..],"l2":[..]} with the top-1 and top-2 logits
// of every draft row. --h-out writes the target's h_nextn rows (N x 8192 f32) so that `rue-mtp-trace --h-file` can run the
// reference on exactly the same trunk residuals; --h-in reads such a file instead of running the target (then only the MTP
// context is needed, which is ~10x faster, and the target h of another engine can be injected).
#include "oracle_common.h"

#include <set>

using namespace oracle;

int main(int argc, char ** argv) {
    Options o;
    o.load_mtp = true;
    std::string tokens_path, out_path, h_out, h_in;
    int depth = 4, from = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--out") out_path = need();
        else if (a == "--depth") depth = atoi(need());
        else if (a == "--from") from = atoi(need());
        else if (a == "--h-out") h_out = need();
        else if (a == "--h-in") h_in = need();
        else if (!parse_common_opt(o, argc, argv, i)) ofatal("unknown option %s", a.c_str());
    }
    if (tokens_path.empty() || out_path.empty()) ofatal("usage: oracle_mtpchain --tokens IDS --out OUT.jsonl [--depth 4] [--from A] [--h-out F] [--h-in F]");
    std::vector<llama_token> toks = read_ids(tokens_path);
    const int N = (int) toks.size();
    o.n_ctx = std::max(o.n_ctx, N + depth + 8);

    Runtime rt;
    load_runtime(rt, o, nullptr, nullptr);
    const bool run_target = h_in.empty();
    if (run_target) llama_set_embeddings_nextn(rt.ctx, true, false);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx; cp.n_batch = o.n_batch; cp.n_ubatch = o.n_ubatch; cp.n_seq_max = 1;
    cp.n_threads = o.threads; cp.n_threads_batch = o.threads;
    cp.offload_kqv = false; cp.op_offload = false; cp.type_k = o.type_k; cp.type_v = o.type_v;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cp.ctx_other = rt.ctx;
    cp.n_rs_seq = 0;
    llama_context * mctx = llama_init_from_model(rt.model, cp);
    if (!mctx) ofatal("failed to create the MTP context");
    llama_set_embeddings_nextn(mctx, true, true);
    const int n_embd = llama_model_n_embd_out(rt.model);

    std::vector<float> h_file;
    if (!run_target) {
        std::string b = read_file(h_in);
        h_file.resize(b.size() / 4);
        memcpy(h_file.data(), b.data(), b.size());
        if ((int) h_file.size() < N * n_embd) ofatal("%s holds fewer than %d rows", h_in.c_str(), N);
    }
    FILE * fo = fopen(out_path.c_str(), "w");
    if (!fo) ofatal("cannot write %s", out_path.c_str());
    FILE * fh = h_out.empty() ? nullptr : fopen(h_out.c_str(), "wb");
    std::vector<float> h_prev(n_embd, 0.0f), h_cur(n_embd), h_row(n_embd);

    auto run_row = [&](llama_token tok, int pos, const float * h, TopK & t, float * h_out_row) {
        common_batch b(mctx);
        const int idx = b.add(tok, pos, 0, true);
        b.set_embd_state(idx, { h, 1, (size_t) n_embd });
        const int rc = llama_process(mctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
        if (rc != 0) ofatal("MTP decode failed at pos %d (rc=%d)", pos, rc);
        const float * lg = llama_get_logits_ith(mctx, 0);
        if (!lg) ofatal("no MTP logits at %d", pos);
        t = top_k(lg, rt.n_vocab, 2);
        const float * ho = llama_get_embeddings_nextn_ith(mctx, 0);
        if (!ho) ofatal("no MTP nextn embeddings at %d", pos);
        memcpy(h_out_row, ho, n_embd * sizeof(float));
    };

    for (int i = 0; i < N; ++i) {
        if (run_target) {
            common_batch b(rt.ctx);
            b.add(toks[i], i, 0, true);
            if (llama_process(rt.ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) ofatal("target decode failed at %d", i);
            const float * h = llama_get_embeddings_nextn_ith(rt.ctx, 0);
            if (!h) ofatal("no nextn embeddings at %d", i);
            memcpy(h_cur.data(), h, n_embd * sizeof(float));
        } else {
            memcpy(h_cur.data(), h_file.data() + (size_t) i * n_embd, n_embd * sizeof(float));
        }
        if (fh) fwrite(h_cur.data(), sizeof(float), n_embd, fh);

        // row 0 = catch-up row of position i = first draft row of an anchor at i
        std::vector<int32_t> dt;
        std::vector<float> l1, l2;
        TopK t;
        run_row(toks[i], i, h_prev.data(), t, h_row.data());
        dt.push_back(t.argmax); l1.push_back(t.val[0]); l2.push_back(t.val.size() > 1 ? t.val[1] : t.val[0]);
        if (i >= from) {
            for (int k = 1; k < depth; ++k) {
                std::vector<float> h_next(n_embd);
                run_row(dt.back(), i + k, h_row.data(), t, h_next.data());
                h_row = h_next;
                dt.push_back(t.argmax); l1.push_back(t.val[0]); l2.push_back(t.val.size() > 1 ? t.val[1] : t.val[0]);
            }
            // drop the provisional cells (positions > i)
            llama_memory_seq_rm(llama_get_memory(mctx), 0, i + 1, -1);
            fprintf(fo, "{\"a\":%d,\"tok\":[%s],\"l1\":[%s],\"l2\":[%s]}\n", i, join_ids(dt).c_str(), join_vals(l1).c_str(), join_vals(l2).c_str());
            fflush(fo);
        }
        h_prev = h_cur;
        if ((i + 1) % 20 == 0) fprintf(stderr, "oracle_mtpchain: %d/%d\n", i + 1, N);
    }
    fclose(fo);
    if (fh) fclose(fh);
    llama_free(mctx);
    return 0;
}
