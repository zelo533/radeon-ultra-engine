#include "common/model_kind.hpp"

#include <string>

#include "common/common.hpp"

namespace rue {

ModelKind model_kind_from_architecture(std::string_view architecture) {
  if (architecture == "qwen4exp") return ModelKind::Qwen4;
  if (architecture == "nemochonk") return ModelKind::NemoChonk;
  fail("unsupported model architecture '%s' (supported: qwen4exp, nemochonk)", std::string(architecture).c_str());
}

const char* model_kind_name(ModelKind k) { return k == ModelKind::NemoChonk ? "nemochonk" : "qwen4"; }

const char* model_kind_architecture(ModelKind k) { return k == ModelKind::NemoChonk ? "nemochonk" : "qwen4exp"; }

}  // namespace rue
