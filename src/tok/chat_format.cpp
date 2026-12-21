// The chat formats behind tok::ChatFormat (chat_format.hpp) and the choice by architecture.
#include "tok/chat_format.hpp"

#include <string>

namespace rue::tok {

namespace {

// Qwen4 (qwen4exp): chat.cpp and chat_parse.cpp, unchanged.
class Qwen4Format final : public ChatFormat {
 public:
  const char* name() const override { return "qwen4"; }
  std::string render_text(const server::ChatRequest& req, const ChatOptions& opt, std::vector<PromptPart>* parts, bool* in_reasoning,
                          bool* prefill) const override {
    return render_chat_text(req, opt, parts, in_reasoning, prefill);
  }
  ChatPrompt build_prompt(const Tokenizer& tk, const server::ChatRequest& request, const ChatOptions& co) const override {
    if (co.special_in_messages || !co.effort_word_as_template) return build_chat_prompt(tk, request, co);

    // Plain-text mode of the chat backend: text that came from the request is tokenised without recognising control tokens,
    // template text with. That is build_chat_prompt(special_in_messages = false) with one difference: the effort word of the first
    // line ("low", "xhigh") comes from a closed set the client cannot extend, so it is template text here. (Tokenised as request text
    // it would be a separate piece and "set to low" would cost one token more than it does in llama-server's default mode and in
    // every other engine's count.)
    ChatPrompt p;
    std::vector<PromptPart> parts;
    p.text = render_chat_text(request, co, &parts, &p.in_reasoning, &p.prefill);
    if (parts.size() > 1 && parts[0].text == "<|im_start|>system\nReasoning effort is set to " && parts[1].from_request &&
        (parts[1].text == "low" || parts[1].text == "xhigh" || parts[1].text == "high"))
      parts[1].from_request = false;
    {
      server::Effort e = request.effort == server::Effort::Medium ? co.medium_is : request.effort;
      p.effort = e == server::Effort::Off ? "off" : e == server::Effort::Low ? "low" : e == server::Effort::XHigh ? "xhigh" : "high";
    }
    p.ids.reserve(p.text.size() / 3 + 16);
    std::string piece;
    for (size_t i = 0; i < parts.size(); ++i) {
      piece += parts[i].text;
      if (i + 1 == parts.size() || parts[i + 1].from_request != parts[i].from_request) {
        tk.encode(piece, /*parse_special=*/!parts[i].from_request, p.ids);
        piece.clear();
      }
    }
    return p;
  }
  std::unique_ptr<ChatReader> make_stream_parser(const Tokenizer& tk, const ChatPrompt& prompt, const server::ChatRequest& req) const override {
    return std::make_unique<ChatStreamParser>(tk, prompt.in_reasoning, req.tools, req.tool_choice != server::ToolChoiceMode::None);
  }
  bool thinking(const server::ChatRequest& req) const override { return req.effort != server::Effort::Off; }
};

// Mistral 5 Nano (nemochonk): chat_mistral.cpp, chat_mistral_parse.cpp.
class MistralFormat final : public ChatFormat {
 public:
  const char* name() const override { return "mistral"; }
  std::string render_text(const server::ChatRequest& req, const ChatOptions& opt, std::vector<PromptPart>* parts, bool* in_reasoning,
                          bool* prefill) const override {
    return render_mistral_text(req, opt, parts, in_reasoning, prefill);
  }
  ChatPrompt build_prompt(const Tokenizer& tk, const server::ChatRequest& req, const ChatOptions& opt) const override {
    return build_mistral_prompt(tk, req, opt);
  }
  std::unique_ptr<ChatReader> make_stream_parser(const Tokenizer& tk, const ChatPrompt& prompt, const server::ChatRequest& req) const override {
    // a continued answer text (prefill with content) goes on in the content
    const bool prefill_content = prompt.prefill && !prompt.in_reasoning && !req.messages.empty() && !req.messages.back().content.empty();
    return std::make_unique<MistralStreamParser>(tk, prompt.in_reasoning, prefill_content, req.tools,
                                                 req.tool_choice != server::ToolChoiceMode::None);
  }
  // The template has no "off": every request runs at low, high or max reasoning (mistral_effort), so always thinking.
  bool thinking(const server::ChatRequest&) const override { return true; }
};

}  // namespace

std::unique_ptr<ChatFormat> make_qwen4_chat_format() { return std::make_unique<Qwen4Format>(); }
std::unique_ptr<ChatFormat> make_mistral_chat_format() { return std::make_unique<MistralFormat>(); }

std::unique_ptr<ChatFormat> make_chat_format(std::string_view arch) {
  if (arch == "qwen4exp") return make_qwen4_chat_format();
  if (arch == "nemochonk") return make_mistral_chat_format();
  throw ChatError("no chat format for model architecture '" + std::string(arch) + "' (known: qwen4exp, nemochonk)");
}

}  // namespace rue::tok
