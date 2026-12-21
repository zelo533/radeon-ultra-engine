#include "engine/manifest.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <set>

#include "common/common.hpp"

namespace rue::engine {

void split_tensor_name(const std::string& name, int* layer, std::string* role) {
  *layer = -1;
  *role = name;
  if (name.rfind("blk.", 0) != 0) return;
  size_t p = 4, n = 0;
  int v = 0;
  while (p + n < name.size() && name[p + n] >= '0' && name[p + n] <= '9') v = v * 10 + (name[p + n++] - '0');
  if (n == 0 || p + n >= name.size() || name[p + n] != '.') return;
  *layer = v;
  *role = name.substr(p + n + 1);
}

namespace {

bool is_expert_role(const std::string& r) { return r == "ffn_gate_exps.weight" || r == "ffn_up_exps.weight" || r == "ffn_down_exps.weight"; }

// Roles every trunk layer has, and the extra ones by layer kind (MODEL.md 2.2 - 2.5).
const char* const kLayerCommon[] = {"hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_norm.weight",
                                    "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "ffn_gate_inp.weight", "ffn_gate_exps.weight",
                                    "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
                                    "ffn_up_shexp.weight", "ffn_down_shexp.weight"};
const char* const kLayerGdn[] = {"attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_a",
                                 "ssm_norm.weight", "ssm_out.weight"};
const char* const kLayerAttn[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                  "indexer.q_proj.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"};
const char* const kLayerPle[] = {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight",
                                 "ple_conv1d.weight"};
const char* const kGlobals[] = {"output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "token_embd.weight"};
const char* const kMtpExtra[] = {"nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "nextn.hc_head_norm.weight",
                                 "nextn.hc_head_down.weight", "nextn.hc_head_up.weight"};

}  // namespace

Manifest build_manifest(const gguf::File& model, const ManifestOptions& opts) {
  Manifest m;
  std::set<std::string> required;
  auto need = [&](int layer, const char* role) { required.insert(layer < 0 ? std::string(role) : strf("blk.%d.%s", layer, role)); };
  for (const char* g : kGlobals) need(-1, g);
  for (int il = 0; il < kTrunkLayers + 1; ++il) {
    const bool mtp = il == kMtpLayer;
    if (mtp && !opts.include_mtp) continue;
    const bool gdn = model.find(strf("blk.%d.ssm_out.weight", il)) != nullptr;
    const bool attn = model.find(strf("blk.%d.attn_q.weight", il)) != nullptr;
    if (!mtp) (gdn ? m.gdn_layers : m.attn_layers) += (gdn || attn) ? 1 : 0;
    for (const char* r : kLayerCommon) need(il, r);
    if (!mtp) {
      if (!gdn && !attn) {
        m.missing.push_back(strf("blk.%d: neither ssm_out.weight nor attn_q.weight (layer kind unknown)", il));
        continue;
      }
      if (gdn) for (const char* r : kLayerGdn) need(il, r);
      if (attn) for (const char* r : kLayerAttn) need(il, r);
      if (il == 1) for (const char* r : kLayerPle) need(il, r);
    } else {
      for (const char* r : kLayerAttn) need(il, r);
      for (const char* r : kMtpExtra) need(il, r);
    }
  }
  std::set<std::string> have;
  for (const gguf::Tensor& t : model.tensors()) {
    ManifestEntry e;
    e.tensor = &t;
    split_tensor_name(t.name, &e.layer, &e.role);
    e.expert = is_expert_role(e.role);
    have.insert(t.name);
    if (t.name == "token_embd.weight") {
      e.where = Where::HostOnly;
      e.why = "one 4 KiB row per token is gathered on the host";
    } else if (opts.host_head && t.name == "output.weight") {
      e.where = Where::HostOnly;
      e.why = "the output head is stored as the split pre/low arrays of the head kernels (built by the engine)";
    } else if (e.layer == kMtpLayer && !opts.include_mtp) {
      e.where = Where::Skipped;
      e.why = "MTP block (optional)";
    } else if (!required.count(t.name)) {
      m.unexpected.push_back(t.name);
    }
    switch (e.where) {
      case Where::Device: m.device_bytes += t.nbytes; ++m.device_tensors; break;
      case Where::HostOnly: m.host_bytes += t.nbytes; break;
      case Where::Skipped: m.skipped_bytes += t.nbytes; break;
    }
    m.entries.push_back(std::move(e));
  }
  for (const std::string& r : required)
    if (!have.count(r)) m.missing.push_back(r);
  return m;
}

namespace {
struct Unit {
  int layer;                    // -1 = global
  std::vector<uint32_t> items;  // manifest entries (device only)
  uint64_t bytes = 0;           // with alignment padding
};
}  // namespace

ModelPlan plan_model(const gguf::File& model, const ManifestOptions& mo, const PlanOptions& po) {
  ModelPlan plan;
  plan.manifest = build_manifest(model, mo);
  const Manifest& m = plan.manifest;
  if (!m.missing.empty()) {
    std::string msg = strf("model file lacks %zu required tensor(s):", m.missing.size());
    for (size_t i = 0; i < m.missing.size() && i < 8; ++i) msg += "\n  " + m.missing[i];
    throw Error(msg);
  }
  plan.arena_of.assign(m.entries.size(), -1);
  plan.slot_of.assign(m.entries.size(), -1);
  std::map<int, Unit> units;
  std::map<int, Unit> host_units;
  std::vector<uint32_t> resident_items;
  for (uint32_t i = 0; i < m.entries.size(); ++i) {
    const ManifestEntry& e = m.entries[i];
    if (e.where != Where::Device) continue;
    if (po.resident && po.resident(e)) {
      resident_items.push_back(i);
      continue;
    }
    Unit& u = (po.host && po.host(e)) ? host_units[e.layer] : units[e.layer];
    u.layer = e.layer;
    u.items.push_back(i);
    u.bytes += align_up_u64(e.tensor->nbytes, kTensorAlign);
  }
  // best fit decreasing over units; `host` units go to arenas of their own (ArenaPlan::host)
  auto pack = [&](std::map<int, Unit>& units_in, bool host) {
    std::vector<Unit*> order;
    for (auto& kv : units_in) order.push_back(&kv.second);
    std::stable_sort(order.begin(), order.end(), [](const Unit* a, const Unit* b) { return a->bytes > b->bytes; });
    std::vector<std::vector<Unit*>> bins;
    std::vector<uint64_t> fill;
    for (Unit* u : order) {
      if (u->bytes > po.arena_bytes)
        throw Error(strf("layer unit %d needs %.1f MiB, more than one arena (%.1f MiB)", u->layer, u->bytes / 1048576.0, po.arena_bytes / 1048576.0));
      int best = -1;
      for (size_t b = 0; b < bins.size(); ++b)
        if (fill[b] + u->bytes <= po.arena_bytes && (best < 0 || po.arena_bytes - fill[b] < po.arena_bytes - fill[static_cast<size_t>(best)])) best = static_cast<int>(b);
      if (best < 0) {
        bins.emplace_back();
        fill.push_back(0);
        best = static_cast<int>(bins.size() - 1);
      }
      bins[static_cast<size_t>(best)].push_back(u);
      fill[static_cast<size_t>(best)] += u->bytes;
    }
    // inside an arena: units in layer order (global last), tensors in file order
    for (auto& b : bins) std::sort(b.begin(), b.end(), [](const Unit* x, const Unit* y) { return (x->layer < 0 ? 1000 : x->layer) < (y->layer < 0 ? 1000 : y->layer); });
    // arenas in order of their first layer, so the plan reads front to back
    std::vector<size_t> aorder(bins.size());
    for (size_t i = 0; i < aorder.size(); ++i) aorder[i] = i;
    std::sort(aorder.begin(), aorder.end(), [&](size_t x, size_t y) {
      auto key = [&](size_t i) { return bins[i].front()->layer < 0 ? 1000 : bins[i].front()->layer; };
      return key(x) < key(y);
    });
    for (size_t bi : aorder) {
      ArenaPlan ap;
      ap.host = host;
      uint64_t off = 0;
      for (Unit* u : bins[bi]) {
        ap.layers.push_back(u->layer);
        for (uint32_t ei : u->items) {
          const gguf::Tensor& t = *m.entries[ei].tensor;
          PlacedTensor pt;
          pt.entry = ei;
          pt.offset = off;
          pt.bytes = t.nbytes;
          if (po.use_codecs && (!po.use_codec || po.use_codec(m.entries[ei]))) {
            const quant::LtlCodec* c = quant::ltl_codec(t.type);
            if (c && c->tile_bytes && t.nbytes % c->tile_bytes == 0) pt.codec = c;
          }
          off += align_up_u64(t.nbytes, kTensorAlign);
          plan.arena_of[ei] = static_cast<int32_t>(plan.arenas.size());
          plan.slot_of[ei] = static_cast<int32_t>(ap.tensors.size());
          plan.payload_bytes += t.nbytes;
          if (pt.codec) plan.converted_bytes += t.nbytes;
          ap.tensors.push_back(pt);
        }
      }
      ap.used = off;
      (host ? plan.host_bytes : plan.total_bytes) += off;
      plan.arenas.push_back(std::move(ap));
    }
  };
  pack(units, false);
  pack(host_units, true);
  if (!resident_items.empty()) {
    ArenaPlan ap;
    ap.resident = true;
    ap.layers.push_back(-1);
    uint64_t off = 0;
    for (uint32_t ei : resident_items) {
      const gguf::Tensor& t = *m.entries[ei].tensor;
      PlacedTensor pt;
      pt.entry = ei;
      pt.offset = off;
      pt.bytes = t.nbytes;
      if (po.use_codecs && (!po.use_codec || po.use_codec(m.entries[ei]))) {
        const quant::LtlCodec* c = quant::ltl_codec(t.type);
        if (c && c->tile_bytes && t.nbytes % c->tile_bytes == 0) pt.codec = c;
      }
      off += align_up_u64(t.nbytes, kTensorAlign);
      plan.arena_of[ei] = static_cast<int32_t>(plan.arenas.size());
      plan.slot_of[ei] = static_cast<int32_t>(ap.tensors.size());
      plan.payload_bytes += t.nbytes;
      if (pt.codec) plan.converted_bytes += t.nbytes;
      ap.tensors.push_back(pt);
    }
    ap.used = off;
    plan.total_bytes += off;
    plan.arenas.push_back(std::move(ap));
  }
  return plan;
}

std::string describe_plan(const ModelPlan& plan) {
  const Manifest& m = plan.manifest;
  struct Row { std::string role, place, type; uint64_t n = 0, bytes = 0; };
  std::map<std::string, Row> rows;
  for (const ManifestEntry& e : m.entries) {
    Row r;
    r.role = (e.layer >= 0 ? "blk.N." : "") + e.role;
    r.place = e.where == Where::Device ? "device" : (e.where == Where::HostOnly ? "host" : "skipped");
    r.type = gguf::type_name(e.tensor->type);
    Row& x = rows[r.role + "|" + r.place + "|" + r.type];
    if (x.n == 0) x = r;
    x.n++;
    x.bytes += e.tensor->nbytes;
  }
  std::string s = strf("tensors: %zu in the weights file; device %d (%.3f GiB), host-only %.3f GiB, skipped %.3f GiB; layers: %d GDN + %d attention\n",
                       m.entries.size(), m.device_tensors, m.device_bytes / 1073741824.0, m.host_bytes / 1073741824.0, m.skipped_bytes / 1073741824.0, m.gdn_layers, m.attn_layers);
  s += strf("%-34s %-8s %-8s %6s %14s\n", "role", "place", "type", "count", "bytes");
  for (auto& kv : rows) s += strf("%-34s %-8s %-8s %6llu %14llu\n", kv.second.role.c_str(), kv.second.place.c_str(), kv.second.type.c_str(), (unsigned long long)kv.second.n, (unsigned long long)kv.second.bytes);
  if (!m.unexpected.empty()) s += strf("tensors outside every MODEL.md role (loaded anyway): %zu, first: %s\n", m.unexpected.size(), m.unexpected[0].c_str());
  s += strf("\narena plan: %zu arenas, %.3f GiB total (%.3f GiB payload, %.1f MiB alignment padding), %.3f GiB through a layout codec\n", plan.arenas.size(),
            plan.total_bytes / 1073741824.0, plan.payload_bytes / 1073741824.0, (plan.total_bytes - plan.payload_bytes) / 1048576.0,
            plan.converted_bytes / 1073741824.0);
  s += strf("%-6s %10s %7s %8s  %s\n", "arena", "MiB used", "fill", "tensors", "layer units (G = global)");
  for (size_t i = 0; i < plan.arenas.size(); ++i) {
    const ArenaPlan& a = plan.arenas[i];
    std::string ls;
    for (int l : a.layers) ls += (ls.empty() ? "" : " ") + (l < 0 ? std::string("G") : std::to_string(l));
    s += strf("%-6zu %10.1f %6.1f%% %8zu  %s\n", i, a.used / 1048576.0, 100.0 * a.used / double(kArenaBytes), a.tensors.size(), ls.c_str());
  }
  return s;
}

}  // namespace rue::engine
