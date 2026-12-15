// Radeon Ultra Engine: OpenAI chat-completions request body -> server::ChatRequest, the way llama.cpp's server reads
// it. For tools, tests and rue-tok (the HTTP server has its own, richer mapping in src/server/api.cpp): content parts
// are concatenated without separator (what the model's template does with typed content), the reasoning comes from
// `reasoning_content`, and the effort from reasoning_effort / chat_template_kwargs (none, off, minimal, low, medium,
// high, xhigh, max; enable_thinking false = off; nothing = Medium, which is rendered as the template default).
#pragma once

#include "json/json.hpp"
#include "server/backend.hpp"

namespace rue::tok {

server::ChatRequest chat_request_from_json(const json::Value& body);   // throws rue::Error

}  // namespace rue::tok
