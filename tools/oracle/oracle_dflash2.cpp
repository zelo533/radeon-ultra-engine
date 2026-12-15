// oracle_dflash2: llama.cpp's own DFlash2 drafting on the CPU, recorded round by round (the oracle of src/draft/dflash2_*).
//
// What it does (greedy, one sequence):
//   1. loads the target (CPU) and the DFlash2 drafter (CPU, ctx_other = target context, as common_speculative does), asks the target
//      for the layer inputs of the drafter's target layers (llama_set_embeddings_layer_inp: llama.cpp's own tap, "B": the mean over the
//      4 hyper-connection streams of the residual entering blocks 20,24,28,32,36);
//   2. decodes the prompt and N greedy tokens with the target, one token per step, keeping the five tap rows of every processed token;
//   3. replays the speculative loop of examples/speculative-simple on that sequence: for every round it injects the committed rows into
//      the drafter exactly as common_speculative_impl_draft_dflash::process does (embedding batch of the five concatenated taps), decodes
//      the noise block [anchor, mask x 7] at positions P..P+7 (the code of ..._dflash2::draft), reads the selector lattice
//      (llama_get_embeddings_nextn), walks it like draft_dflash2, and compares the proposals with the target's greedy tokens (what a
//      verification window accepts is the longest matching prefix: commit accepted + 1 tokens, P += accepted + 1). The rejected rows of a
//      real verification window are not injected: an injected row depends only on its own taps, and they are removed again by seq_rm.
//   4. an eval callback on the drafter context records the block's result_output (the logits of all 8 rows) and result_norm, and
//      (first --dump-layers rounds) l_out of every layer.
//
// Output (DIR):
//   capture.d2cap   tokens, greedy next tokens, tap B rows (format of src/draft/dflash2_trace.hpp, flags = B only)
//   rounds.jsonl    one line per round: pos, anchor, truth, proposals, confidences, accepted, candidate ids and logits of rows 1..7, the lattice
//                   scores [row][a][b] (row r, candidate a of row r-1, candidate b of row r)
//   layers/rNNNN.f32   hn [8][2048] then l_out [5][8][2048] (float32) for the first rounds
//   meta.json
//
// Built out of tree: tools/oracle/oracle_dflash2.sh. Run: oracle_dflash2 --tokens IDS --gen 300 --drafter GGUF --out DIR
#include "oracle_common.h"

#include <cstring>
#include <map>

using namespace oracle;

namespace {

struct Grab {
    bool active = false;
    int n_layer = 5;
    bool nodes0 = false;   // also keep every F32 node of layer 0 (name ends in "-0") and the block input
    std::map<std::string, std::vector<float>> data;
};

bool grab_cb(struct ggml_tensor * t, bool ask, void * ud) {
    Grab * g = (Grab *) ud;
    if (!g->active) return false;
    const std::string n = t->name;
    bool want = n == "result_output" || n == "result_norm" || n.rfind("l_out-", 0) == 0;
    if (g->nodes0 && (n == "inp_g_embeddings" || n.rfind("Kcur_injected-", 0) == 0 || n.rfind("Vcur_injected-", 0) == 0)) want = true;
    if (g->nodes0 && (n == "inp_noise_embd" || (n.size() > 2 && n.compare(n.size() - 2, 2, "-0") == 0)) && ggml_nbytes(t) <= (size_t) 8 << 20) want = true;
    if (ask) return want;
    if (want && t->type == GGML_TYPE_F32) {
        std::vector<float> & v = g->data[n];
        v.resize(ggml_nbytes(t) / sizeof(float));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    }
    return true;
}

[[noreturn]] void usage() {
    fprintf(stderr,
            "usage: oracle_dflash2 --tokens IDS --gen N --drafter GGUF --out DIR [--dump-layers K] [--max-rounds R] [--drafter-threads T] [common options]\n%s",
            COMMON_OPTS_HELP);
    exit(2);
}

void write_u32(FILE * f, uint32_t v) { fwrite(&v, 4, 1, f); }

}  // namespace

int main(int argc, char ** argv) {
    Options o;
    std::string tokens_path, out_dir, drafter_path;
    int gen_n = 300, dump_layers = 3, max_rounds = 1 << 30, dthreads = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--gen") gen_n = atoi(need());
        else if (a == "--drafter") drafter_path = need();
        else if (a == "--out") out_dir = need();
        else if (a == "--dump-layers") dump_layers = atoi(need());
        else if (a == "--max-rounds") max_rounds = atoi(need());
        else if (a == "--drafter-threads") dthreads = atoi(need());
        else if (a == "-h" || a == "--help") usage();
        else if (!parse_common_opt(o, argc, argv, i)) { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); }
    }
    if (tokens_path.empty() || out_dir.empty() || drafter_path.empty()) usage();
    std::vector<llama_token> toks = read_ids(tokens_path);
    if (toks.size() < 2) ofatal("need at least 2 prompt tokens");
    const int np = (int) toks.size();
    o.n_ctx = std::max(o.n_ctx, np + gen_n + 64);
    if (system(("mkdir -p '" + out_dir + "/layers'").c_str()) != 0) ofatal("mkdir %s", out_dir.c_str());

    double t0 = now_s();
    Runtime rt;
    load_runtime(rt, o);
    const int n_embd_tgt = llama_model_n_embd(rt.model);

    // ---- the drafter ----
    static ggml_backend_dev_t no_devs[1] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = no_devs;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = !o.no_repack;
    llama_model * md = llama_model_load_from_file(drafter_path.c_str(), mp);
    if (!md) ofatal("cannot load the drafter %s", drafter_path.c_str());
    const int32_t * tl = llama_model_target_layer_ids(md);
    const int n_tl = (int) llama_model_target_layer_ids_n(md);
    std::vector<int> layer_ids(tl, tl + n_tl);
    const int n_embd_dec = llama_model_n_embd(md);
    const int n_embd_enc = n_tl * n_embd_tgt;
    char buf[64] = {};
    int block_size = 8;
    if (llama_model_meta_val_str(md, "dflash.block_size", buf, sizeof buf) >= 0) block_size = atoi(buf);
    bool causal = false;
    if (llama_model_meta_val_str(md, "dflash.attention.causal", buf, sizeof buf) >= 0) causal = strcmp(buf, "true") == 0;
    const int mask_id = (int) llama_vocab_mask(llama_model_get_vocab(md));
    const int top_k = llama_model_dflash_selector_top_k(md);
    if (llama_model_dflash_variant(md) != LLAMA_DFLASH_VARIANT_DFLASH2) ofatal("%s is not a DFlash2 drafter", drafter_path.c_str());
    fprintf(stderr, "oracle_dflash2: drafter layers [");
    for (int l : layer_ids) fprintf(stderr, " %d", l);
    fprintf(stderr, " ] block %d causal %d mask %d top_k %d n_embd %d\n", block_size, (int) causal, mask_id, top_k, n_embd_dec);

    // the target must hand out the layer inputs before its graph is built
    for (int l : layer_ids) llama_set_embeddings_layer_inp(rt.ctx, (uint32_t) l, true);

    Grab grab;
    grab.n_layer = 5;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = o.n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = dthreads > 0 ? dthreads : o.threads;
    cp.n_threads_batch = cp.n_threads;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = false;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.n_rs_seq = 0;
    cp.ctx_other = rt.ctx;
    cp.cb_eval = grab_cb;
    cp.cb_eval_user_data = &grab;
    llama_context * cd = llama_init_from_model(md, cp);
    if (!cd) ofatal("cannot create the drafter context");
    llama_set_embeddings_nextn(cd, true, false);
    llama_set_causal_attn(cd, causal);
    llama_memory_t mem_d = llama_get_memory(cd);
    fprintf(stderr, "oracle_dflash2: loaded in %.1f s\n", now_s() - t0);

    // ---- 1. the target, greedy, taps of every processed row ----
    std::vector<llama_token> all = toks;
    std::vector<int32_t> greedy;
    std::vector<float> margin;
    std::vector<float> tap_b;   // [row][n_tl][n_embd_tgt]
    auto grab_rows = [&](int row0, int n) {
        tap_b.resize((size_t) (row0 + n) * n_embd_enc);
        for (int k = 0; k < n_tl; ++k) {
            const float * src = llama_get_embeddings_layer_inp(rt.ctx, (uint32_t) layer_ids[k]);
            if (!src) ofatal("no layer input for layer %d", layer_ids[k]);
            for (int i = 0; i < n; ++i) memcpy(&tap_b[(size_t) (row0 + i) * n_embd_enc + (size_t) k * n_embd_tgt], src + (size_t) i * n_embd_tgt, n_embd_tgt * 4);
        }
    };
    const double t1 = now_s();
    for (int from = 0; from < np - 1; from += o.n_batch) {
        int to = std::min(from + o.n_batch, np - 1);
        if (!decode_range(rt, toks, from, to, [](int) { return false; })) return 1;
        grab_rows(from, to - from);
        greedy.resize(to, -1);
        margin.resize(to, 0.0f);
    }
    fprintf(stderr, "oracle_dflash2: prompt %d tokens in %.1f s\n", np - 1, now_s() - t1);
    {
        int pos = np - 1;
        for (int s = 0; s < gen_n; ++s) {
            if (!decode_range(rt, all, pos, pos + 1, [](int) { return true; })) return 1;
            grab_rows(pos, 1);
            const float * lg = llama_get_logits_ith(rt.ctx, 0);
            int b = 0;
            for (int i = 1; i < rt.n_vocab; ++i) if (lg[i] > lg[b]) b = i;
            float second = -INFINITY;
            for (int i = 0; i < rt.n_vocab; ++i) if (i != b && lg[i] > second) second = lg[i];
            greedy.push_back(b);
            margin.push_back(lg[b] - second);
            all.push_back(b);
            ++pos;
            if ((s + 1) % 20 == 0) fprintf(stderr, "oracle_dflash2: generated %d/%d, %.1f s\n", s + 1, gen_n, now_s() - t1);
            if (llama_vocab_is_eog(rt.vocab, b)) break;
        }
    }
    const int n_tok = (int) all.size(), n_rows = (int) greedy.size();
    {   // capture file
        FILE * f = fopen((out_dir + "/capture.d2cap").c_str(), "wb");
        if (!f) ofatal("cannot write capture");
        fwrite("D2CAP001", 1, 8, f);
        write_u32(f, n_tok); write_u32(f, np); write_u32(f, n_rows); write_u32(f, 2u); write_u32(f, n_tl); write_u32(f, n_embd_tgt); write_u32(f, 0); write_u32(f, 0);
        fwrite(all.data(), 4, all.size(), f);
        fwrite(greedy.data(), 4, greedy.size(), f);
        fwrite(margin.data(), 4, margin.size(), f);
        fwrite(tap_b.data(), 4, tap_b.size(), f);
        fclose(f);
    }

    // ---- 2. the drafter loop ----
    common_batch binj(cd), bdraft(cd);
    std::vector<float> feat;
    auto inject = [&](int from, int to) {   // rows [from, to) of tap_b at positions from..to-1
        for (int off = from; off < to; off += (int) cp.n_ubatch) {
            const int n = std::min<int>((int) cp.n_ubatch, to - off);
            binj.clear();
            feat.assign(tap_b.begin() + (size_t) off * n_embd_enc, tap_b.begin() + (size_t) (off + n) * n_embd_enc);
            for (int i = 0; i < n; ++i) {
                const llama_pos p = off + i;
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                binj.add_embd({ feat.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, 0, false);
            }
            int rc = llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, binj.get());
            if (rc != 0) ofatal("injection failed rc=%d at rows %d..%d", rc, off, off + n);
        }
    };
    const int n_props = block_size - 1;
    grab.active = true; grab.nodes0 = true;
    inject(0, np - 1);   // one call (the prompt fits one ubatch): its injected K/V are recorded
    grab.active = false; grab.nodes0 = false;
    {
        FILE * fn = fopen((out_dir + "/layers/inject_nodes.bin").c_str(), "wb");
        if (fn) {
            for (auto & kv : grab.data) {
                if (kv.first.rfind("Kcur_injected-", 0) != 0 && kv.first.rfind("Vcur_injected-", 0) != 0 && kv.first != "inp_g_embeddings") continue;
                uint32_t len = (uint32_t) kv.first.size(), cnt = (uint32_t) kv.second.size();
                fwrite(&len, 4, 1, fn); fwrite(kv.first.data(), 1, len, fn); fwrite(&cnt, 4, 1, fn); fwrite(kv.second.data(), 4, cnt, fn);
            }
            fclose(fn);
        }
        grab.data.clear();
    }
    FILE * fr = fopen((out_dir + "/rounds.jsonl").c_str(), "w");
    if (!fr) ofatal("cannot write rounds.jsonl");
    long tot_tok = 0, tot_prop = 0, tot_acc = 0;
    int round = 0;
    double t_draft = 0;
    for (int P = np - 1; P + n_props <= n_tok - 1 && round < max_rounds; ++round) {
        const llama_token anchor = all[P];
        bdraft.clear();
        for (int i = 0; i < block_size; ++i) bdraft.add(i == 0 ? anchor : mask_id, P + i, 0, false);
        grab.active = true;   // result_output of every round (candidate logits)
        grab.nodes0 = round == 0;
        grab.data.clear();
        const double td = now_s();
        int rc = llama_process(cd, LLAMA_PROCESS_TYPE_DECODE, bdraft.get());
        t_draft += now_s() - td;
        grab.active = false;
        if (rc != 0) ofatal("draft decode failed rc=%d at P=%d", rc, P);
        const float * lattice = llama_get_embeddings_nextn(cd);
        if (!lattice) ofatal("no selector lattice");
        // the walk of common_speculative_impl_draft_dflash2::draft (p_min = 0)
        std::vector<int> prop(n_props + 1), choice(n_props + 1);
        std::vector<float> conf(n_props + 1);
        int predecessor = 0;
        for (int i = 1; i < block_size; ++i) {
            const float * row = lattice + (size_t) i * n_embd_dec;
            const float * scores = row + top_k + (size_t) predecessor * top_k;
            predecessor = (int) std::distance(scores, std::max_element(scores, scores + top_k));
            float sum = 0.0f;
            for (int k = 0; k < top_k; ++k) sum += std::exp((scores[k] - scores[predecessor]) / 1.0f);
            conf[i] = 1.0f / sum;
            choice[i] = predecessor;
            prop[i] = (int) row[predecessor];
        }
        int match = 0;
        while (match < n_props && prop[match + 1] == all[P + 1 + match]) ++match;
        fprintf(fr, "{\"round\":%d,\"pos\":%d,\"anchor\":%d,\"accepted\":%d,\"prop\":[", round, P, anchor, match);
        for (int i = 1; i < block_size; ++i) fprintf(fr, "%s%d", i > 1 ? "," : "", prop[i]);
        fprintf(fr, "],\"truth\":[");
        for (int i = 1; i < block_size; ++i) fprintf(fr, "%s%d", i > 1 ? "," : "", (int) all[P + i]);
        fprintf(fr, "],\"conf\":[");
        for (int i = 1; i < block_size; ++i) fprintf(fr, "%s%.9g", i > 1 ? "," : "", conf[i]);
        fprintf(fr, "],\"choice\":[");
        for (int i = 1; i < block_size; ++i) fprintf(fr, "%s%d", i > 1 ? "," : "", choice[i]);
        fprintf(fr, "],\"cand\":[");
        for (int i = 1; i < block_size; ++i) {
            fprintf(fr, "%s[", i > 1 ? "," : "");
            for (int k = 0; k < top_k; ++k) fprintf(fr, "%s%d", k ? "," : "", (int) lattice[(size_t) i * n_embd_dec + k]);
            fprintf(fr, "]");
        }
        fprintf(fr, "],\"logit\":[");
        const std::vector<float> & lo = grab.data["result_output"];
        for (int i = 1; i < block_size; ++i) {
            fprintf(fr, "%s[", i > 1 ? "," : "");
            for (int k = 0; k < top_k; ++k) {
                const int id = (int) lattice[(size_t) i * n_embd_dec + k];
                fprintf(fr, "%s%.9g", k ? "," : "", lo.size() >= (size_t) block_size * rt.n_vocab ? lo[(size_t) i * rt.n_vocab + id] : NAN);
            }
            fprintf(fr, "]");
        }
        fprintf(fr, "],\"score\":[");
        for (int i = 1; i < block_size; ++i) {
            fprintf(fr, "%s[", i > 1 ? "," : "");
            for (int j = 0; j < top_k * top_k; ++j) fprintf(fr, "%s%.9g", j ? "," : "", lattice[(size_t) i * n_embd_dec + top_k + j]);
            fprintf(fr, "]");
        }
        fprintf(fr, "]}\n");
        if (round == 0) {   // every F32 node of layer 0: name, element count, values
            FILE * fn = fopen((out_dir + "/layers/nodes_r0.bin").c_str(), "wb");
            if (fn) {
                for (auto & kv : grab.data) {
                    if (kv.first == "result_output") continue;
                    uint32_t len = (uint32_t) kv.first.size(), cnt = (uint32_t) kv.second.size();
                    fwrite(&len, 4, 1, fn); fwrite(kv.first.data(), 1, len, fn); fwrite(&cnt, 4, 1, fn); fwrite(kv.second.data(), 4, cnt, fn);
                    fprintf(stderr, "oracle_dflash2: node %s (%u floats)\n", kv.first.c_str(), cnt);
                }
                fclose(fn);
            }
        }
        if (round < dump_layers) {
            FILE * fl = fopen((out_dir + "/layers/r" + std::to_string(round) + ".f32").c_str(), "wb");
            if (fl) {
                auto & hn = grab.data["result_norm"];
                fwrite(hn.data(), 4, hn.size(), fl);
                for (int l = 0; l < 5; ++l) { auto & lv = grab.data["l_out-" + std::to_string(l)]; fwrite(lv.data(), 4, lv.size(), fl); }
                fclose(fl);
            }
        }
        tot_tok += match + 1; tot_prop += n_props; tot_acc += match;
        // commit match + 1 tokens: drop the block rows, inject the committed rows P .. P+match
        llama_memory_seq_rm(mem_d, 0, P, -1);
        inject(P, P + match + 1);
        P += match + 1;
        if ((round + 1) % 10 == 0)
            fprintf(stderr, "oracle_dflash2: round %d, %.2f tokens/round, %.1f s\n", round + 1, (double) tot_tok / (round + 1), now_s() - t1);
    }
    fclose(fr);
    njson meta;
    meta["drafter"] = drafter_path;
    meta["layers"] = layer_ids;
    meta["n_prompt"] = np;
    meta["n_tok"] = n_tok;
    meta["rounds"] = round;
    meta["tokens_per_round"] = round ? (double) tot_tok / round : 0.0;
    meta["accepted_share_of_7"] = round ? (double) tot_acc / ((double) round * n_props) : 0.0;
    meta["draft_ms_per_round"] = round ? 1000.0 * t_draft / round : 0.0;
    meta["seconds"] = now_s() - t0;
    std::ofstream(out_dir + "/meta.json") << meta.dump(1) << "\n";
    fprintf(stderr, "oracle_dflash2: %d rounds, %.3f tokens/round, %.3f of 7 accepted (llama.cpp drafter, tap B, llama.cpp CPU target)\n", round,
            round ? (double) tot_tok / round : 0.0, round ? (double) tot_acc / ((double) round * n_props) : 0.0);
    llama_free(cd);
    llama_model_free(md);
    return 0;
}
