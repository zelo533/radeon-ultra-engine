#include "quant/ltl.hpp"

namespace rue::quant {

const LtlCodec* ltl_codec(gguf::Type t) {
  if (const LtlCodec* c = ltl_codec_k(t)) return c;
  return ltl_codec_iq(t);
}

}  // namespace rue::quant
