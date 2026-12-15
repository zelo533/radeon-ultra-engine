// oracle_logits: reference logits of the CPU path for a token id file.
//
//   oracle_logits --tokens IDS --out DIR [--mode single|batch] [--unfused]            top-64 at every position
//   oracle_logits --tokens PROMPT_IDS --out DIR --gen N [--prompt-mode batch|single]  greedy continuation
//
// Output (DIR):
//   top64.tsv   one line per fed (or generated) position: pos, input token, argmax, logsumexp (double), the 64 best
//               token ids (comma separated, best first, ties -> lower id), their 64 logits (%.9g)
//   gen.json    (--gen only) prompt ids, generated ids, stop reason
//   meta.json   arguments, timings, peak RAM, system info, llama.cpp tree
#include "oracle_common.h"

using namespace oracle;

static void usage() {
    fprintf(stderr,
        "usage: oracle_logits --tokens IDS --out DIR [options]\n"
        "  --tokens F         token ids (text ints, JSON array, or oracle_tok JSON)\n"
        "  --out DIR          output directory (created)\n"
        "  --mode single|batch  single (default): ONE token per llama_process call (the decode graph);\n"
        "                     batch: feed --batch tokens per call with logits at every position (prefill graph)\n"
        "  --unfused          force the per-node compute order of oracle_acts (callback that asks for every node),\n"
        "                     so logits are bit-identical to the oracle_acts logits; default = plain llama.cpp CPU path\n"
        "  --gen N            greedy generation of N tokens after the prompt (then --tokens is the prompt)\n"
        "  --prompt-mode batch|single   how the prompt is fed in --gen mode (default batch)\n"
        "  --topk K           how many top logits to record (default 64)\n"
        "%s", COMMON_OPTS_HELP);
    exit(2);
}

// ask for every node, ignore the data; the second call (ask == false) MUST return true or the scheduler stops the graph
static bool cb_unfused(struct ggml_tensor *, bool, void *) { return true; }

int main(int argc, char ** argv) {
    Options o;
    std::string tokens_path, out_dir, mode = "single", prompt_mode = "batch";
    bool unfused = false;
    int gen_n = 0, topk = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> const char * { if (i + 1 >= argc) ofatal("%s needs a value", a.c_str()); return argv[++i]; };
        if (a == "--tokens") tokens_path = need();
        else if (a == "--out") out_dir = need();
        else if (a == "--mode") mode = need();
        else if (a == "--prompt-mode") prompt_mode = need();
        else if (a == "--unfused") unfused = true;
        else if (a == "--gen") gen_n = atoi(need());
        else if (a == "--topk") topk = atoi(need());
        else if (a == "-h" || a == "--help") usage();
        else if (!parse_common_opt(o, argc, argv, i)) { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); }
    }
    if (tokens_path.empty() || out_dir.empty()) usage();
    if (mode != "single" && mode != "batch") ofatal("--mode single|batch");
    if (prompt_mode != "single" && prompt_mode != "batch") ofatal("--prompt-mode single|batch");

    std::vector<llama_token> toks = read_ids(tokens_path);
    if (toks.empty()) ofatal("no tokens in %s", tokens_path.c_str());
    o.n_ctx = std::max(o.n_ctx, (int) toks.size() + gen_n + 8);
    if (system(("mkdir -p '" + out_dir + "'").c_str()) != 0) ofatal("mkdir %s", out_dir.c_str());

    double t0 = now_s();
    Runtime rt;
    load_runtime(rt, o, unfused ? cb_unfused : nullptr, nullptr);
    double t_load = now_s() - t0;
    for (llama_token t : toks) if (t < 0 || t >= rt.n_vocab) ofatal("token id %d outside the vocabulary (%d)", t, rt.n_vocab);

    Top64Writer w;
    w.topk = topk;
    w.open(out_dir + "/top64.tsv");

    auto fetch = [&](int idx_in_batch, int pos, llama_token tok) {
        const float * lg = llama_get_logits_ith(rt.ctx, idx_in_batch);
        if (!lg) ofatal("no logits for batch index %d (pos %d)", idx_in_batch, pos);
        w.row(pos, tok, top_k(lg, rt.n_vocab, topk));
    };

    double t1 = now_s();
    njson gen_json;
    int n_decode_calls = 0;
    if (gen_n == 0) {
        if (mode == "single") {
            for (int i = 0; i < (int) toks.size(); ++i) {
                if (!decode_range(rt, toks, i, i + 1, [](int) { return true; })) return 1;
                n_decode_calls++;
                fetch(0, i, toks[i]);
                if ((i + 1) % 32 == 0 || i + 1 == (int) toks.size())
                    fprintf(stderr, "oracle_logits: %d/%zu tokens, %.1f s\n", i + 1, toks.size(), now_s() - t1);
            }
        } else {
            for (int from = 0; from < (int) toks.size(); from += o.n_batch) {
                int to = std::min<int>(from + o.n_batch, toks.size());
                if (!decode_range(rt, toks, from, to, [](int) { return true; })) return 1;
                n_decode_calls++;
                for (int i = from; i < to; ++i) fetch(i - from, i, toks[i]);
                fprintf(stderr, "oracle_logits: %d/%zu tokens, %.1f s\n", to, (size_t) toks.size(), now_s() - t1);
            }
        }
    } else {
        // prompt, only the last prompt position needs logits (its argmax is the first generated token)
        const int np = toks.size();
        int last = np - 1;
        if (prompt_mode == "single") {
            for (int i = 0; i < np; ++i) {
                if (!decode_range(rt, toks, i, i + 1, [](int) { return true; })) return 1;
                n_decode_calls++;
                if (i == last) fetch(-1, i, toks[i]);
                if ((i + 1) % 32 == 0) fprintf(stderr, "oracle_logits: prompt %d/%d, %.1f s\n", i + 1, np, now_s() - t1);
            }
        } else {
            for (int from = 0; from < np; from += o.n_batch) {
                int to = std::min(from + o.n_batch, np);
                if (!decode_range(rt, toks, from, to, [&](int i) { return i == last; })) return 1;
                n_decode_calls++;
                if (to == np) {
                    // the only output of the batch: -1 = last output row
                    fetch(-1, last, toks[last]);
                }
                fprintf(stderr, "oracle_logits: prompt %d/%d, %.1f s\n", to, np, now_s() - t1);
            }
        }
        double t_prompt = now_s() - t1;
        // generation: re-read the argmax of the last row, then single-token decode steps
        std::vector<llama_token> all = toks, gen;
        const float * lg = llama_get_logits_ith(rt.ctx, -1);
        TopK cur = top_k(lg, rt.n_vocab, topk);
        std::string stop = "length";
        double tg0 = now_s();
        for (int s = 0; s < gen_n; ++s) {
            llama_token nt = cur.argmax;
            gen.push_back(nt);
            all.push_back(nt);
            if (llama_vocab_is_eog(rt.vocab, nt)) { stop = "eog"; break; }
            if (s + 1 == gen_n) break;
            int pos = (int) all.size() - 1;
            if (!decode_range(rt, all, pos, pos + 1, [](int) { return true; })) return 1;
            n_decode_calls++;
            const float * l2 = llama_get_logits_ith(rt.ctx, 0);
            cur = top_k(l2, rt.n_vocab, topk);
            w.row(pos, nt, cur);
            if ((s + 1) % 16 == 0) fprintf(stderr, "oracle_logits: generated %d/%d, %.1f s\n", s + 1, gen_n, now_s() - tg0);
        }
        gen_json["prompt_ids"] = toks;
        gen_json["generated_ids"] = gen;
        gen_json["stop"] = stop;
        gen_json["n_generated"] = (int) gen.size();
        gen_json["prompt_seconds"] = t_prompt;
        gen_json["gen_seconds"] = now_s() - tg0;
        std::string text;
        for (llama_token t : gen) text += common_token_to_piece(rt.ctx, t, true);
        gen_json["generated_text"] = text;
        std::ofstream(out_dir + "/gen.json") << gen_json.dump(1, ' ', false, njson::error_handler_t::replace) << "\n";
    }
    double t_run = now_s() - t1;

    MemInfo mi = mem_info();
    njson meta;
    meta["tool"] = "oracle_logits";
    meta["tokens_file"] = tokens_path;
    meta["n_tokens"] = (int) toks.size();
    meta["mode"] = gen_n ? "gen" : mode;
    meta["unfused"] = unfused;
    meta["gen"] = gen_n;
    meta["threads"] = o.threads;
    meta["threads_batch"] = o.threads_b > 0 ? o.threads_b : o.threads;
    meta["n_batch"] = o.n_batch;
    meta["load_mtp"] = o.load_mtp;
    meta["no_repack"] = o.no_repack;
    meta["model"] = o.model;
    meta["ngram"] = o.no_ngram ? "" : o.ngram;
    meta["load_seconds"] = t_load;
    meta["run_seconds"] = t_run;
    meta["decode_calls"] = n_decode_calls;
    meta["peak_rss_kb"] = mi.hwm_kb;
    meta["rss_anon_kb"] = mi.rss_anon_kb;
    meta["rss_file_kb"] = mi.rss_file_kb;
    meta["system_info"] = llama_print_system_info();
    std::ofstream(out_dir + "/meta.json") << meta.dump(1, ' ', false, njson::error_handler_t::replace) << "\n";
    fprintf(stderr, "oracle_logits: done: load %.1f s, run %.1f s, peak RSS %.1f GB (anon %.1f GB, file %.1f GB)\n",
            t_load, t_run, mi.hwm_kb / 1048576.0, mi.rss_anon_kb / 1048576.0, mi.rss_file_kb / 1048576.0);
    return 0;
}
