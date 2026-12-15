// The reader on the real files: $RUE_MODEL (weights shard) and $RUE_NGRAM (n-gram shard). Exit 77 = skipped.
// Expected numbers are those of the model file named in README.md (911 tensors in the weights shard, GGUF version 3).
#include <cstdio>
#include <map>

#include "gguf/gguf.hpp"

using namespace rue;
using namespace rue::gguf;

static int g_bad = 0, g_checks = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_bad;                                                               \
    }                                                                        \
  } while (0)

int main() {
  const std::string model = env_str("RUE_MODEL"), ngram = env_str("RUE_NGRAM");
  if (model.empty()) {
    std::printf("RUE_MODEL is not set: skipped\n");
    return 77;
  }
  try {
    const double t0 = now_s();
    File f = File::open(model);
    std::printf("opened the weights shard in %.1f ms\n", (now_s() - t0) * 1e3);
    CHECK(f.version() == 3 && f.alignment() == 32 && f.data_offset() == 11006816);
    CHECK(f.n_keys() == 69 && f.tensors().size() == 911);
    CHECK(f.get_string("general.architecture") == "qwen4exp");
    CHECK(f.get_u32("qwen4exp.block_count") == 41 && f.get_u32("qwen4exp.expert_count") == 256 &&
          f.get_u32("qwen4exp.expert_used_count") == 8 && f.get_u32("qwen4exp.embedding_length") == 2048);
    CHECK(f.get_f32("qwen4exp.rope.freq_base") == 10000000.0f);
    CHECK(f.get_int("qwen4exp.context_length") == 1048576);
    CHECK(f.get_float("general.sampling.top_p") > 0.9499 && f.get_float("general.sampling.top_p") < 0.9501);
    CHECK(!f.get_bool("tokenizer.ggml.add_bos_token"));
    CHECK((f.array_ints("qwen4exp.rope.dimension_sections") == std::vector<int64_t>{11, 11, 10, 0}));
    CHECK((f.array_uints("qwen4exp.ple.layer_multipliers") ==
           std::vector<uint64_t>{23703573157769ull, 20109073645365ull, 8052911324071ull}));
    CHECK(f.array_size("qwen4exp.ple.head_offsets") == 16 && f.array_size("qwen4exp.ple.head_vocab_sizes") == 16);
    CHECK(f.array_size("tokenizer.ggml.tokens") == 248320 && f.array_size("tokenizer.ggml.merges") == 247587);
    const double t1 = now_s();
    auto tokens = f.array_strings("tokenizer.ggml.tokens");
    std::printf("tokenizer array materialised in %.1f ms\n", (now_s() - t1) * 1e3);
    CHECK(tokens.size() == 248320 && tokens[0] == "!" && tokens[1] == "\"" && !tokens[248319].empty());
    CHECK(f.array_string_at("tokenizer.ggml.merges", 0) == "\xc4\xa0 \xc4\xa0");   // "Ġ Ġ"
    CHECK(f.array_size("tokenizer.ggml.token_type") == 248320 && f.array_ints("tokenizer.ggml.token_type")[0] == 1);
    CHECK(f.array_size("qwen4exp.attention.recurrent_layers") == 41);
    CHECK(f.get_string("tokenizer.chat_template").size() > 1000);

    // tensor table
    std::map<Type, int> by;
    uint64_t total = 0;
    for (const Tensor& t : f.tensors()) {
      by[t.type]++;
      total += t.nbytes;
      CHECK(t.data == f.map().data() + t.offset && t.offset + t.nbytes <= f.map().size() && t.offset % 32 == 0);
    }
    CHECK(by[Type::BF16] == 78 && by[Type::F32] == 335 && by[Type::IQ1_M] == 2 && by[Type::IQ2_S] == 5 &&
          by[Type::IQ2_XS] == 2 && by[Type::IQ2_XXS] == 4 && by[Type::IQ3_S] == 66 && by[Type::IQ3_XXS] == 15 &&
          by[Type::IQ4_XS] == 36 && by[Type::Q4_K] == 29 && by[Type::Q5_K] == 39 && by[Type::Q6_K] == 14 &&
          by[Type::Q8_0] == 286 && by.size() == 13);
    CHECK(total == 17324363264ull);
    const Tensor& out = f.get("output.weight");
    CHECK(out.type == Type::Q6_K && out.dims == (std::vector<uint64_t>{2048, 248320}) && out.nbytes == 417177600 &&
          out.offset == 11006816);
    const Tensor& ex = f.get("blk.5.ffn_gate_exps.weight");
    CHECK(ex.type == Type::IQ3_S && ex.dims == (std::vector<uint64_t>{2048, 512, 256}) && ex.n_rows() == 512 * 256 &&
          ex.row_bytes() == 880 && ex.nbytes == 880ull * 512 * 256);
    const Tensor& dn = f.get("blk.8.ffn_down_exps.weight");
    CHECK(dn.type == Type::IQ4_XS && dn.dims == (std::vector<uint64_t>{512, 2048, 256}) && dn.row_bytes() == 272);
    CHECK(f.get("token_embd.weight").type == Type::BF16 && f.get("blk.40.nextn.eh_proj.weight").type == Type::Q4_K);
    CHECK(f.find("blk.41.attn_q.weight") == nullptr);
  } catch (const Error& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  if (!ngram.empty()) {
    try {
      File n = File::open(ngram);
      CHECK(n.n_keys() == 3 && n.tensors().size() == 1 && n.data_offset() == 192);
      const Tensor& t = n.get("per_layer_token_embd.weight");
      CHECK(t.type == Type::Q8_0 && t.dims == (std::vector<uint64_t>{128, 160003584}) && t.nbytes == 21760487424ull &&
            t.offset == 192 && t.row_bytes() == 136 && t.n_rows() == 160003584);
      CHECK(n.map().size() == 21760487616ull);
    } catch (const Error& e) {
      std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }
  std::printf("gguf_model_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
