// oracle_tok: tokenizer oracle (vocab-only load).
//
//   oracle_tok text FILE [--parse-special] [--add-special] [--pieces]
//       text file -> token ids with the model's tokenizer (common_tokenize, the call behind the server's /tokenize).
//       --parse-special   special / control tokens written in the text ("<|im_start|>") become their single token id
//       --add-special     add BOS/EOS as the vocabulary asks (this model: see add_bos in the output)
//   oracle_tok chat REQUEST.json [--effort off|low|high|xhigh|none|...] [--no-chat-input-special] [--pieces]
//                                [-- <extra llama-server flags>]
//       REQUEST.json is the body of a POST /v1/chat/completions request ({"messages":[...], "reasoning_effort":...,
//       "chat_template_kwargs":..., "tools":...}). It runs the server's own code: common_params_parse with the
//       server example, the server's chat_params construction, oaicompat_chat_params_parse() and
//       tokenize_chat_prompt() (libserver-context.a of the same tree), and prints the prompt text and the ids the
//       server would feed.
//   Both modes print one JSON object on stdout (logs go to stderr).
#include "oracle_common.h"

#include "arg.h"
#include "chat.h"
#include "server-common.h"

using namespace oracle;

static void usage() {
    fprintf(stderr,
        "usage: oracle_tok text FILE [--parse-special] [--add-special] [--pieces] [common options]\n"
        "       oracle_tok chat REQUEST.json [--effort E] [--no-chat-input-special] [--pieces] [common options] [-- server flags]\n"
        "common options:\n  --model F, --ngram F  (defaults $RUE_MODEL / $RUE_NGRAM), --quiet-llama\n");
    exit(2);
}

// pieces are raw byte strings (byte-level BPE: a piece can be half a UTF-8 character), so give them as hex too
static njson pieces_hex_of(const Runtime & rt, const std::vector<llama_token> & ids) {
    njson arr = njson::array();
    for (llama_token t : ids) {
        std::string p = common_token_to_piece(rt.vocab, t, true), h;
        char b[4];
        for (unsigned char c : p) { snprintf(b, sizeof b, "%02x", c); h += b; }
        arr.push_back(h);
    }
    return arr;
}
static njson pieces_of(const Runtime & rt, const std::vector<llama_token> & ids) {
    njson arr = njson::array();
    for (llama_token t : ids) arr.push_back(common_token_to_piece(rt.vocab, t, true));
    return arr;
}

int main(int argc, char ** argv) {
    if (argc < 3) usage();
    const std::string mode = argv[1];
    const std::string file = argv[2];
    Options o;
    o.vocab_only = true;
    bool parse_special = false, add_special = false, pieces = false, chat_input_special = true;
    std::string effort;
    std::vector<std::string> server_flags;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") { for (int j = i + 1; j < argc; ++j) server_flags.push_back(argv[j]); break; }
        if (a == "--parse-special") parse_special = true;
        else if (a == "--add-special") add_special = true;
        else if (a == "--pieces") pieces = true;
        else if (a == "--no-chat-input-special") chat_input_special = false;
        else if (a == "--effort") { if (i + 1 >= argc) ofatal("--effort needs a value"); effort = argv[++i]; }
        else if (a == "--model" || a == "--ngram" || a == "--ple" || a == "--shard" || a == "--quiet-llama") {
            if (!parse_common_opt(o, argc, argv, i)) usage();
        } else { fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); }
    }

    Runtime rt;
    load_runtime(rt, o);

    njson out;
    out["tool"] = "oracle_tok";
    out["mode"] = mode;
    out["n_vocab"] = rt.n_vocab;
    out["add_bos"] = llama_vocab_get_add_bos(rt.vocab);
    out["add_eos"] = llama_vocab_get_add_eos(rt.vocab);
    out["bos"] = llama_vocab_bos(rt.vocab);
    out["eos"] = llama_vocab_eos(rt.vocab);

    if (mode == "text") {
        std::string text = read_file(file);
        std::vector<llama_token> ids = common_tokenize(rt.vocab, text, add_special, parse_special);
        out["input_file"] = file;
        out["input_bytes"] = (int64_t) text.size();
        out["parse_special"] = parse_special;
        out["add_special"] = add_special;
        out["n_tokens"] = (int64_t) ids.size();
        out["ids"] = ids;
        if (pieces) { out["pieces"] = pieces_of(rt, ids); out["pieces_hex"] = pieces_hex_of(rt, ids); }
    } else if (mode == "chat") {
        // ---- the server's parameters: parse flags with the server example, exactly as llama-server does ----
        std::vector<std::string> args = { "oracle_tok", "-m", o.model };
        if (!o.no_ngram && !o.ngram.empty()) { args.push_back("--shard"); args.push_back(o.ngram); }
        for (auto & s : server_flags) args.push_back(s);
        std::vector<char *> av;
        for (auto & s : args) av.push_back((char *) s.c_str());
        common_params params;
        if (!common_params_parse((int) av.size(), av.data(), params, LLAMA_EXAMPLE_SERVER)) ofatal("server flags rejected");

        // ---- chat_params as server-context.cpp builds them (no multimodal projector: all media off) ----
        common_chat_templates_ptr tmpls = common_chat_templates_init(rt.model, params.chat_template);
        const bool template_supports_thinking = params.use_jinja && common_chat_templates_support_enable_thinking(tmpls.get());
        const bool enable_thinking = params.enable_reasoning != 0 && template_supports_thinking;

        server_chat_params cp;
        cp.use_jinja                = params.use_jinja;
        cp.prefill_assistant        = params.prefill_assistant;
        cp.reasoning_format         = params.reasoning_format;
        cp.chat_template_kwargs     = params.default_template_kwargs;
        cp.tmpls                    = std::move(tmpls);
        cp.allow_image = cp.allow_audio = cp.allow_video = false;
        cp.enable_thinking          = enable_thinking;
        cp.reasoning_budget         = params.sampling.reasoning_budget_tokens;
        cp.reasoning_budget_message = params.sampling.reasoning_budget_message;
        cp.media_path               = params.media_path;
        cp.media_allow_private_urls = params.media_allow_private_urls;
        cp.force_pure_content       = params.force_pure_content_parser;
        cp.json_schema              = params.sampling.json_schema;

        json body = json::parse(read_file(file));
        if (!effort.empty()) body["reasoning_effort"] = effort;

        std::vector<raw_buffer> files;
        common_chat_session session;
        json parsed = oaicompat_chat_params_parse(rt.vocab, body, cp, files, session);
        mtmd_helper_init_opt init_opt = {};
        server_tokens st = tokenize_chat_prompt(rt.vocab, nullptr, session, files, chat_input_special, init_opt);
        std::vector<llama_token> ids = st.get_tokens();

        const std::string prompt = session.prompt().str();
        out["input_file"] = file;
        out["request_reasoning_effort"] = body.contains("reasoning_effort") ? njson::parse(body["reasoning_effort"].dump()) : njson(nullptr);
        out["chat_input_special"] = chat_input_special;
        out["prompt"] = prompt;
        out["prompt_bytes"] = (int64_t) prompt.size();
        out["n_tokens"] = (int64_t) ids.size();
        out["ids"] = ids;
        out["enable_thinking_default"] = enable_thinking;
        out["generation_prompt"] = session.generation_prompt();
        out["thinking_start_tag"] = session.thinking_start_tag();
        out["thinking_end_tags"] = session.thinking_end_tags();
        out["chat_format"] = common_chat_format_name(session.format());
        out["template_caps"] = njson::parse(common_chat_templates_get_caps(cp.tmpls.get()).dump());
        njson kw = njson::object();
        out["chat_template_source_bytes"] = (int64_t) common_chat_templates_source(cp.tmpls.get()).size();
        // the server parameters that did not come from the request (the part of oaicompat_chat_params_parse's output
        // that matters for reproducing the request): stop strings and reasoning budget
        out["parsed_stop"] = njson::parse(parsed.value("stop", json::array()).dump());
        if (pieces) { out["pieces"] = pieces_of(rt, ids); out["pieces_hex"] = pieces_hex_of(rt, ids); }
    } else {
        usage();
    }
    printf("%s\n", out.dump(1, ' ', false, njson::error_handler_t::replace).c_str());
    return 0;
}
