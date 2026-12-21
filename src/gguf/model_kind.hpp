// detect_model_kind: the model family of an open GGUF file, from its general.architecture (common/model_kind.hpp).
#pragma once

#include "common/model_kind.hpp"
#include "gguf/gguf.hpp"

namespace rue::gguf {

// Throws rue::Error when the key is missing, is not a string, or names an architecture the engine does not host.
inline ModelKind detect_model_kind(const File& f) {
  if (!f.has("general.architecture")) fail("%s: no general.architecture key, not a model file the engine knows", f.path().c_str());
  const std::string_view arch = f.get_string("general.architecture");
  try {
    return model_kind_from_architecture(arch);
  } catch (const Error& e) {
    fail("%s: %s", f.path().c_str(), e.what());
  }
}

}  // namespace rue::gguf
