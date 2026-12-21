// Component nc: the second model family, Mistral 5 Nano (GGUF architecture "nemochonk"). Namespace rue::nc.
// Nothing is implemented yet: both factories throw. They exist so that the dispatch in src/engine/api.cpp is complete
// and the later work packages (research/m5n/DESIGN.md, section 8) only fill this component in.
#pragma once

#include <memory>

#include "engine/api.hpp"

namespace rue::nc {

// Engine on the card / on the CPU reference for a nemochonk file. Throw rue::Error until implemented.
std::unique_ptr<engine::Engine> make_gpu_engine(const engine::EngineOptions& options);
std::unique_ptr<engine::Engine> make_ref_engine(const engine::EngineOptions& options);

}  // namespace rue::nc
