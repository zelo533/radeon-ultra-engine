// The qwen4 implementations behind the two factories of api.hpp. api.cpp picks them (or the nc ones) by the model file's
// architecture; nothing else should call these directly.
#pragma once

#include <memory>

#include "engine/api.hpp"

namespace rue::engine {

std::unique_ptr<Engine> make_qwen4_ref_engine(const EngineOptions& options);   // ref_engine.cpp
std::unique_ptr<Engine> make_qwen4_gpu_engine(const EngineOptions& options);   // gpu_engine.cpp

}  // namespace rue::engine
