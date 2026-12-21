// oracle_batch: batch versions of tools/oracle/oracle_tok for the tokenizer differential tests.
// It is built out of tree against the read-only llama.cpp tree (see CMakeLists.txt here) and runs llama.cpp's own code.
//
//   oracle_batch lines FILE [--parse-special] [--add-special] [--whole]
//       tokenizes every line of FILE (split at '\n', the '\n' not included) with common_tokenize(vocab, line, add_special,
//       parse_special) and prints one line per input line: the ids separated by commas (empty line -> empty line).
//       --whole: the whole file is one text (newlines included), one output line.
//   oracle_batch detok FILE [--no-special]
//       every line of FILE is a comma separated id list; prints one line per input line: the hex bytes of the
//       concatenated common_token_to_piece(vocab, id, special) pieces (special unless --no-special).
//   oracle_batch parse DIR
//       for every DIR/NAME.json = {"request": <chat request body>, "output": "<generated text>", "steps": bool}
//       writes DIR/NAME.oracle.json = {"ids": [...], "final": <message>, "steps": [<message after token i>...]}: what
//       llama.cpp's own output parser (common_chat_session feed per token, then finish) makes of the generated text
//       (tokenised with control tokens parsed, fed token by token the way the server does).
//   oracle_batch chat DIR [--no-chat-input-special] [-- <extra llama-server flags>]
//       for every DIR/NAME.json (the body of a POST /v1/chat/completions request) writes DIR/NAME.oracle.json:
//       {"prompt": "...", "ids": [...], "n_tokens": N, "error": "..."}  (error instead of prompt/ids when the server
//       code refuses the request). Same code path as `oracle_tok chat`.
#include "oracle_common.h"

#include "arg.h"
#include "chat.h"
#include "server-common.h"

#include <dirent.h>

using namespace oracle;

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: oracle_batch lines FILE [--parse-special] [--add-special] [--whole] | detok FILE [--no-special] | chat DIR [--no-chat-input-special] [-- flags]\n"); return 2; }
    const std::string mode = argv[1];
    const std::string arg = argv[2];
    Options o;
    o.vocab_only = true;
    o.verbose_llama = false;
    bool parse_special = false, add_special = false, chat_input_special = true, detok_special = true, whole = false;
    std::vector<std::string> server_flags;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") { for (int j = i + 1; j < argc; ++j) server_flags.push_back(argv[j]); break; }
        if (a == "--parse-special") parse_special = true;
        else if (a == "--add-special") add_special = true;
        else if (a == "--no-special") detok_special = false;
        else if (a == "--no-chat-input-special") chat_input_special = false;
        else if (a == "--whole") whole = true;
        else ofatal("unknown option %s", a.c_str());
    }
    Runtime rt;
    load_runtime(rt, o);

    if (mode == "lines") {
        std::string text = read_file(arg);
        size_t pos = 0;
        std::string out;
        while (pos < text.size()) {
            size_t e = whole ? std::string::npos : text.find('\n', pos);
            if (e == std::string::npos) e = text.size();
            std::vector<llama_token> ids = common_tokenize(rt.vocab, text.substr(pos, e - pos), add_special, parse_special);
            for (size_t k = 0; k < ids.size(); k++) { if (k) out += ','; out += std::to_string(ids[k]); }
            out += '\n';
            if (out.size() > (1 << 20)) { fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
            pos = e + 1;
        }
        fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }
    if (mode == "detok") {
        std::string text = read_file(arg);
        size_t pos = 0;
        std::string out;
        static const char * hx = "0123456789abcdef";
        while (pos < text.size()) {
            size_t e = text.find('\n', pos);
            if (e == std::string::npos) e = text.size();
            std::string line = text.substr(pos, e - pos), bytes;
            size_t q = 0;
            while (q < line.size()) {
                size_t c = line.find(',', q);
                if (c == std::string::npos) c = line.size();
                if (c > q) bytes += common_token_to_piece(rt.vocab, (llama_token) std::stol(line.substr(q, c - q)), detok_special);
                q = c + 1;
            }
            for (unsigned char ch : bytes) { out += hx[ch >> 4]; out += hx[ch & 15]; }
            out += '\n';
            if (out.size() > (1 << 20)) { fwrite(out.data(), 1, out.size(), stdout); out.clear(); }
            pos = e + 1;
        }
        fwrite(out.data(), 1, out.size(), stdout);
        return 0;
    }
    if (mode != "chat" && mode != "parse") ofatal("unknown mode %s", mode.c_str());

    std::vector<std::string> args = { "oracle_batch", "-m", o.model };
    if (!o.no_ngram && !o.ngram.empty()) { args.push_back("--shard"); args.push_back(o.ngram); }
    for (auto & s : server_flags) args.push_back(s);
    std::vector<char *> av;
    for (auto & s : args) av.push_back((char *) s.c_str());
    common_params params;
    if (!common_params_parse((int) av.size(), av.data(), params, LLAMA_EXAMPLE_SERVER)) ofatal("server flags rejected");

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

    std::vector<std::string> names;
    if (DIR * d = opendir(arg.c_str())) {
        while (dirent * e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 5 && n.substr(n.size() - 5) == ".json" && n.find(".oracle.") == std::string::npos && n.find(".mine.") == std::string::npos) names.push_back(n.substr(0, n.size() - 5));
        }
        closedir(d);
    } else ofatal("cannot open directory %s", arg.c_str());
    std::sort(names.begin(), names.end());

    int n_ok = 0, n_err = 0;
    for (const auto & name : names) {
        njson res;
        try {
            json body = json::parse(read_file(arg + "/" + name + ".json"));
            if (mode == "parse") {
                json request = body.at("request");
                const std::string output = body.at("output").get<std::string>();
                auto make_session = [&]() {
                    std::vector<raw_buffer> files;
                    common_chat_session session;
                    oaicompat_chat_params_parse(rt.vocab, request, cp, files, session);
                    return session;
                };
                // the server feeds the parser the generated tokens one by one: pieces carry their token ids
                std::vector<llama_token> toks = common_tokenize(rt.vocab, output, false, true);
                res["n_tokens"] = (int64_t) toks.size();
                res["ids"] = toks;
                {
                    common_chat_session session = make_session();
                    for (llama_token t : toks) {
                        common_chat_input chunk;
                        chunk.append(common_token_to_piece(rt.vocab, t, true), t);
                        session.feed(chunk);
                    }
                    session.finish();
                    res["final"] = njson::parse(session.msg().to_json_oaicompat().dump());
                }
                res["steps"] = njson::array();
                if (body.value("steps", false)) {
                    common_chat_session session = make_session();
                    for (llama_token t : toks) {
                        common_chat_input chunk;
                        chunk.append(common_token_to_piece(rt.vocab, t, true), t);
                        njson one;
                        try {
                            session.feed(chunk);
                            one = njson::parse(session.msg().to_json_oaicompat().dump());
                        } catch (const std::exception & e) {
                            one["error"] = e.what();
                        }
                        res["steps"].push_back(one);
                    }
                }
                n_ok++;
                std::ofstream f(arg + "/" + name + ".oracle.json", std::ios::binary);
                f << res.dump(1, ' ', false, njson::error_handler_t::replace) << "\n";
                continue;
            }
            std::vector<raw_buffer> files;
            common_chat_session session;
            json parsed = oaicompat_chat_params_parse(rt.vocab, body, cp, files, session);
            mtmd_helper_init_opt init_opt = {};
            server_tokens st = tokenize_chat_prompt(rt.vocab, nullptr, session, files, chat_input_special, init_opt);
            std::vector<llama_token> ids = st.get_tokens();
            res["prompt"] = session.prompt().str();
            res["n_tokens"] = (int64_t) ids.size();
            res["ids"] = ids;
            res["generation_prompt"] = session.generation_prompt();
            res["parsed_stop"] = njson::parse(parsed.value("stop", json::array()).dump());
            n_ok++;
        } catch (const std::exception & e) {
            res = njson::object();
            res["error"] = e.what();
            n_err++;
        }
        std::ofstream f(arg + "/" + name + ".oracle.json", std::ios::binary);
        f << res.dump(1, ' ', false, njson::error_handler_t::replace) << "\n";
    }
    fprintf(stderr, "oracle_batch chat: %d ok, %d refused\n", n_ok, n_err);
    return 0;
}
