// Which model family a GGUF file holds. The engine hosts two families that share no forward-pass code:
//   Qwen4      GGUF architecture "qwen4exp"   (Qwen4-35B-A3B; src/ref, src/engine)
//   NemoChonk  GGUF architecture "nemochonk"  (Mistral 5 Nano; src/nc)
// This header only knows the names. The function that reads the architecture out of an open file is
// rue::gguf::detect_model_kind (gguf/model_kind.hpp): rue_common sits below rue_gguf and cannot name its types.
#pragma once

#include <string_view>

namespace rue {

enum class ModelKind { Qwen4, NemoChonk };

// "qwen4exp" -> Qwen4, "nemochonk" -> NemoChonk. Any other string throws rue::Error naming the string and the supported ones.
ModelKind model_kind_from_architecture(std::string_view architecture);

const char* model_kind_name(ModelKind k);          // "qwen4" / "nemochonk" (for logs)
const char* model_kind_architecture(ModelKind k);  // the GGUF general.architecture value

}  // namespace rue
