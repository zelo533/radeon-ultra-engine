// The two public engine factories (api.hpp). They read the model file's general.architecture and hand over to the
// implementation of that model family: qwen4exp -> src/engine (ref_engine.cpp, gpu_engine.cpp), nemochonk -> src/nc.
// For a qwen4 file the call is forwarded unchanged; an unknown architecture is an error before anything is loaded.
#include <string>

#include "common/common.hpp"
#include "common/model_kind.hpp"
#include "engine/api.hpp"
#include "engine/api_impl.hpp"
#include "gguf/gguf.hpp"
#include "gguf/model_kind.hpp"

#ifdef RUE_WITHOUT_NC   // configured with -DRUE_COMPONENTS that leaves out nc
#define RUE_NC_FACTORY(name, options) (fail("nemochonk support was not built into this binary (component nc is missing)"), std::unique_ptr<Engine>())
#else
#include "nc/nc.hpp"
#define RUE_NC_FACTORY(name, options) nc::name(options)
#endif

namespace rue::engine {
namespace {

// The kind of the weights file the options name (RUE_MODEL when empty). With no file named at all the qwen4 path is taken
// so that it reports the missing file in its own words, as it always did.
ModelKind kind_of(const EngineOptions& o) {
  const std::string path = o.model.empty() ? env_str("RUE_MODEL") : o.model;
  if (path.empty()) return ModelKind::Qwen4;
  return gguf::detect_model_kind(gguf::File::open(path));
}

}  // namespace

std::unique_ptr<Engine> make_ref_engine(const EngineOptions& options) {
  if (kind_of(options) == ModelKind::NemoChonk) return RUE_NC_FACTORY(make_ref_engine, options);
  return make_qwen4_ref_engine(options);
}

std::unique_ptr<Engine> make_gpu_engine(const EngineOptions& options) {
  if (kind_of(options) == ModelKind::NemoChonk) return RUE_NC_FACTORY(make_gpu_engine, options);
  return make_qwen4_gpu_engine(options);
}

}  // namespace rue::engine
