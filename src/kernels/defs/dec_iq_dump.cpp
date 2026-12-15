// dec_iq_dump: tests glsl/include/dec_iq.glsl, the integer-path decoders of IQ3_S, IQ4_XS, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS (LTL
// layout of src/quant/ltl_iq.cpp) and IQ1_M (GGUF layout). Every sub-block's scaled integer sum against an act32 block must equal,
// bit for bit, the value derived from the CPU decoder quant::dequantize (the reference of the whole project):
//     sum_i dequant_i * q_i  ==  isum * dscale        (both sides exact in double; |isum| < 2^24)
// and the float scale of every sub-block must equal half(d) * (the format's power-of-two factor). Real tensors of the model
// are tested through the shape key `layer` / `role` (only registered when RUE_MODEL is set).
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/dec_iq_host.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "quant/ltl.hpp"
#include "quant/quant.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t tiles, xq, xd, out_sum, out_fs;
  uint32_t ntiles, kblocks;
};

// role: 0 gate_exps, 1 up_exps, 2 down_exps, 3 attn_qkv_gate, 4 attn_q, 5 ssm_out, 6 attn_output
std::string role_tensor(int layer, int role) {
  static const char* names[] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "attn_qkv_gate", "attn_q", "ssm_out", "attn_output"};
  return strf("blk.%d.%s.weight", layer, names[role]);
}
int role_type(int layer, int role) {
  if (role <= 1) return iq::type_gate_up(layer);
  if (role == 2) return iq::type_down(layer);
  return 1;   // the dense roles listed in dense_layers() are all IQ4_XS
}
uint32_t role_k(int role) { return role == 2 ? 512 : role <= 4 ? 2048 : 4096; }
}  // namespace

namespace {
void define_dump(KernelDef& k, int ft) {   // ft < 0: synthetic shapes, every type; else the real tensors of type ft
  k.doc = "decoder test of the i-quant formats: scaled integer sums per 32-weight sub-block (exact) and sub-block scales";
  k.spec_axis("wg", 0, {64, 128, 256}, 128);
  k.shader = "dec_iq_dump";
  if (ft < 0) k.shader_axis("t", {0, 1, 2, 3, 4, 5, 6, 7}, 0);   // type id: IQ3_S IQ4_XS IQ3_XXS IQ2_S IQ2_XS IQ2_XXS IQ1_M
  else k.shader_axis("t", {ft}, ft);
  k.shader_axis("tbl", {0, 1, 2, 3, 4, 5}, 0);   // 0 constant data, 1 shared-memory codebook, 2 CONTROL: no look-ups, 3/4: sign mask table (const / LDS codebook), 5 CONTROL: no decoding                // codebook in constant data / in shared memory
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) {
    if ((v.get("tbl") == 2 || v.get("tbl") == 5) && env_str("RUE_IQ_CONTROL") != "1") return false;   // the no-look-up control computes wrong numbers: bench only
    if (!s.has("layer") || s.get("layer") < 0) return true;
    return role_type(static_cast<int>(s.get("layer")), static_cast<int>(s.get("role"))) == v.get("t");
  };
  if (ft < 0)
    k.parity_shapes = {Params{{"rows", 8}, {"k", 2048}, {"layer", -1}, {"role", 0}, {"row0", 0}},
                       Params{{"rows", 6}, {"k", 512}, {"layer", -1}, {"role", 0}, {"row0", 0}},
                       Params{{"rows", 2}, {"k", 4096}, {"layer", -1}, {"role", 0}, {"row0", 0}},
                       Params{{"rows", 4}, {"k", 1024}, {"layer", -1}, {"role", 0}, {"row0", 0}},
                       Params{{"rows", 130}, {"k", 2048}, {"layer", -1}, {"role", 0}, {"row0", 0}}};
  if (ft >= 0 && have_model()) {   // every layer's routed tensors of this type, and (IQ4_XS) the dense tensors
    for (int l = 0; l < 40; ++l)
      for (int role = 0; role <= 2; ++role)
        if (role_type(l, role) == ft)
          k.parity_shapes.push_back(Params{{"rows", role == 2 ? 256 : 128}, {"k", int64_t(role_k(role))}, {"layer", l}, {"role", role},
                                         {"row0", int64_t((l * 7919 + role * 104729) % 60000) & ~int64_t(1)}});
    if (ft == 1) {
      for (int l : {0, 1, 30, 32, 34, 37}) k.parity_shapes.push_back(Params{{"rows", 256}, {"k", 2048}, {"layer", l}, {"role", 3}, {"row0", 4000}});
      for (int l : {3, 7}) k.parity_shapes.push_back(Params{{"rows", 256}, {"k", 2048}, {"layer", l}, {"role", 4}, {"row0", 6000}});
      k.parity_shapes.push_back(Params{{"rows", 256}, {"k", 4096}, {"layer", 0}, {"role", 5}, {"row0", 1000}});
      k.parity_shapes.push_back(Params{{"rows", 256}, {"k", 4096}, {"layer", 27}, {"role", 6}, {"row0", 1000}});
    }
  }
  if (k.parity_shapes.empty()) k.parity_shapes = {Params{{"rows", 8}, {"k", 2048}, {"layer", -1}, {"role", 0}, {"row0", 0}}};
  k.bench_shapes = {Params{{"rows", 4096}, {"k", 2048}, {"layer", -1}, {"role", 0}, {"row0", 0}}};
  k.generate = [](const GenCtx& c) {
    const int tid = static_cast<int>(c.variant.get("t"));
    const iq::TypeInfo& ti = iq::info(tid);
    const uint32_t rows = c.shape.u32("rows"), K = c.shape.u32("k"), kblocks = K / 32;
    const int layer = static_cast<int>(c.shape.get("layer", -1)), role = static_cast<int>(c.shape.get("role", 0));
    const size_t nblocks = size_t(rows) * K / 256;
    if (nblocks % 4) fail("dec_iq_dump: %u rows of %u is not a whole number of tiles", rows, K);
    auto gguf = std::make_shared<std::vector<uint8_t>>(nblocks * ti.block_bytes);
    if (layer < 0) {
      iq::random_blocks(ti, c.rng, gguf->data(), nblocks, c.kind == "adversarial");
    } else {
      *gguf = iq::real_rows(role_tensor(layer, role), static_cast<uint64_t>(c.shape.get("row0")), rows);
      const gguf::Tensor& t = model_file().get(role_tensor(layer, role));
      if (t.type != ti.type || t.row_elems() != K) fail("dec_iq_dump: %s has type %s / K %llu, expected %s / %u", t.name.c_str(), gguf::type_name(t.type),
                                                       (unsigned long long)t.row_elems(), ti.name, K);
    }
    if (env_str("RUE_IQ_ROUNDTRIP") == "1") {   // LTL codec round trip: the whole real tensor, or the generated rows
      std::vector<uint8_t> whole, back;
      const uint8_t* src = gguf->data();
      size_t nb = nblocks;
      if (layer >= 0) {
        const gguf::Tensor& t = model_file().get(role_tensor(layer, role));
        src = t.data;
        nb = t.nbytes / ti.block_bytes;
      }
      whole = iq::to_gpu(ti, src, nb);
      back.resize(nb * ti.block_bytes);
      if (const quant::LtlCodec* cc = ti.ltl ? quant::ltl_codec(ti.type) : nullptr) cc->unrepack(whole.data(), back.data(), nb / 4);
      else back = whole;
      if (std::memcmp(back.data(), src, back.size()) != 0) fail("dec_iq_dump: LTL round trip failed for %s %s", ti.name, layer < 0 ? "synthetic" : role_tensor(layer, role).c_str());
    }
    std::vector<float> x(K);
    for (uint32_t i = 0; i < K; ++i) x[i] = static_cast<float>(c.rng.normal() * (c.kind == "adversarial" ? (i % 7 == 0 ? 50.0 : 0.01) : 1.0));
    if (c.kind == "adversarial") std::memset(&x[32], 0, 32 * 4);   // a zero block (d = 0, q = 0)
    Act32 a = act32_quantize(x.data(), K);

    Problem p;
    BufferSpec w;
    w.name = "tiles";
    w.role = Role::Weights;
    w.init = iq::to_gpu(ti, gguf->data(), nblocks);
    w.bytes = w.init.size();
    p.bufs.push_back(std::move(w));
    p.bufs.push_back(BufferSpec{"xq", Role::Input, K, iq::bytes_of(a.q)});
    p.bufs.push_back(BufferSpec{"xd", Role::Input, size_t(K / 32) * 4, iq::bytes_of(a.d)});
    const size_t nsb = size_t(rows) * kblocks;
    p.bufs.push_back(BufferSpec{"sums", Role::Output, nsb * 4, {}});
    p.bufs.push_back(BufferSpec{"fs", Role::Output, nsb * 4, {}});
    p.checks = {Check{4, Elem::F32, 0, 0}};
    p.weight_bytes = nblocks * ti.block_bytes;
    p.note = strf("%s %s %u x %u%s", ti.name, layer < 0 ? "synthetic" : role_tensor(layer, role).c_str(), rows, K, ti.ltl ? " LTL" : " GGUF layout");
    const uint32_t wg = c.variant.u32("wg");
    const uint32_t ntiles = static_cast<uint32_t>(nsb / 32);
    p.launches = [=](const std::vector<uint64_t>& ad, unsigned) {
      return std::vector<Launch>{Launch::make(PC{ad[0], ad[1], ad[2], ad[3], ad[4], ntiles, kblocks}, uint32_t((nsb + wg - 1) / wg))};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[4].resize(nsb * 4);
      float* fs = reinterpret_cast<float*>(out.expected[4].data());
      for (size_t g = 0; g < nsb; ++g) fs[g] = static_cast<float>(iq::block_dscale(ti, gguf->data() + (g / 8) * ti.block_bytes));
    };
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      std::vector<float> dq(size_t(rows) * K);
      quant::dequantize(ti.type, gguf->data(), dq.data(), dq.size());
      const int8_t* q = reinterpret_cast<const int8_t*>(host[1].data());
      const int32_t* sums = reinterpret_cast<const int32_t*>(got[3].data());
      size_t checked = 0;
      for (size_t g = 0; g < nsb; ++g) {
        const double ds = iq::block_dscale(ti, gguf->data() + (g / 8) * ti.block_bytes);
        if (ds == 0.0 || !std::isfinite(ds)) continue;
        double P = 0;
        const size_t kb = g % kblocks;
        for (int i = 0; i < 32; ++i) P += static_cast<double>(dq[g * 32 + i]) * static_cast<double>(q[kb * 32 + i]);
        const double e = P / ds;
        const long long want = std::llround(e);
        if (std::fabs(e - static_cast<double>(want)) > 1e-6 * (1.0 + std::fabs(e)))
          return strf("sub-block %zu: reference sum/scale = %.9g is not an integer (decoder or test bug)", g, e);
        if (sums[g] != want) return strf("sub-block %zu (row %zu, block %zu): isum %d, expected %lld", g, g / kblocks, kb, sums[g], want);
        ++checked;
      }
      if (checked == 0) return "no sub-block could be checked";
      return "";
    };
    return p;
  };
}
}  // namespace

RUE_KERNEL(dec_iq_dump) { define_dump(k, -1); }
template <int T>
void def_dump_real(KernelDef& k) { define_dump(k, T); }
static Registrar r_dump_0("dec_iq_dump_real_iq3s", def_dump_real<0>), r_dump_1("dec_iq_dump_real_iq4xs", def_dump_real<1>),
    r_dump_2("dec_iq_dump_real_iq3xxs", def_dump_real<2>), r_dump_3("dec_iq_dump_real_iq2s", def_dump_real<3>),
    r_dump_4("dec_iq_dump_real_iq2xs", def_dump_real<4>), r_dump_5("dec_iq_dump_real_iq2xxs", def_dump_real<5>),
    r_dump_6("dec_iq_dump_real_iq1m", def_dump_real<6>);
