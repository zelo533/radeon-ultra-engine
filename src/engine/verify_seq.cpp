#include "engine/verify_seq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common/common.hpp"

namespace rue::engine {

HeadChoice choose_head(const SamplingParams& sampling) {
  HeadChoice c;
  const bool greedy = !(sampling.temperature > 0.0f);
  const bool penalties = sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f || sampling.presence_penalty != 0.0f;
  c.path = HeadChoice::Path::Cpu;
  const bool rep_ok = std::isfinite(sampling.repetition_penalty) && sampling.repetition_penalty > 0.0f && std::isfinite(sampling.frequency_penalty) && std::isfinite(sampling.presence_penalty);
  if (greedy) {
    c.path = HeadChoice::Path::Greedy;
  } else if (!env_flag("RUE_CPU_SAMPLING") && rep_ok && std::isfinite(sampling.top_p)) {
    c.hs.temperature = sampling.temperature;
    c.hs.seed = sampling.seed;
    c.hs.top_p = sampling.top_p;
    if (sampling.top_k == 1 && !penalties) {
      c.path = HeadChoice::Path::Greedy;
    } else if (sampling.top_k <= 0 || sampling.top_k >= 248320) {
      if (penalties) c.path = HeadChoice::Path::Cpu;
      else if (sampling.top_p >= 1.0f) { c.path = HeadChoice::Path::GumbelFull; c.hs.noise = true; }
      else { c.path = HeadChoice::Path::GumbelTopP; c.hs.topp_whole = true; }
    } else if (sampling.top_k <= (penalties ? 25 : 32)) {
      c.path = HeadChoice::Path::GumbelK;
      c.hs.klist = true;
      c.hs.top_k = static_cast<uint32_t>(sampling.top_k);
      c.hs.rep = sampling.repetition_penalty;
      c.hs.freq = sampling.frequency_penalty;
      c.hs.pres = sampling.presence_penalty;
      c.penalties = penalties;
    }
  }
  switch (c.path) {
    case HeadChoice::Path::Greedy:
    case HeadChoice::Path::GumbelFull: c.mode = HeadMode::Greedy; break;
    case HeadChoice::Path::GumbelK: c.mode = HeadMode::KTop; break;
    default: c.mode = HeadMode::Logits; break;
  }
  if (c.path == HeadChoice::Path::Greedy || c.path == HeadChoice::Path::Cpu) c.hs = HeadSampling{};
  return c;
}

uint32_t plain_token(GpuCore& core, uint32_t token, const HeadChoice& choice, StepResult* out) {
  if (!choice.on_card()) fail("plain_token: this sampling form is decided on the CPU");
  const StepResult sr = core.step(token, choice.mode);
  if (out) *out = sr;
  uint32_t t = sr.token;
  if (choice.mode == HeadMode::KTop) {
    core.kstats().add(sr);
    if (sr.flags & 4u) t = core.slow_token(*core.last_exec()->ws, 0, choice.hs, core.pos());   // the exact slow path
    if (choice.penalties) core.pen_add(t);
  }
  return t;
}

SequentialVerifier::SequentialVerifier(GpuCore& core) : core_(core) {}

uint32_t SequentialVerifier::max_rows() const {
  const uint32_t cap = core_.capacity(), pos = core_.pos();
  const uint32_t left = cap > pos ? cap - pos : 0;
  return std::max(1u, std::min(left, kMaxWindowRows));
}

RowFeatures SequentialVerifier::features() const {
  RowFeatures f;
  if (core_.has_features()) {
    f.r_final = core_.feature_address(0);
    f.r_final_stride = GpuCore::kFeatureSlotBytes;
    f.taps = core_.tap_address(0);
    f.taps_stride = GpuCore::kTapSlotBytes;
  }
  return f;
}

VerifyResult SequentialVerifier::verify(std::span<const uint32_t> rows, const SamplingParams& sampling) {
  if (rows.empty() || rows.size() > max_rows()) fail("SequentialVerifier::verify: %zu rows (1..%u allowed here)", rows.size(), max_rows());
  const HeadChoice head = choose_head(sampling);
  if (!head.on_card()) fail("SequentialVerifier::verify: this sampling form (top-k above 32 / 25 with penalties, top-p without top-k, penalties without top-k) cannot be verified in rounds");
  core_.set_sampling(head.hs);
  VerifyResult out;
  timing_ = Timing{};
  const double t0 = now_s();
  const uint32_t p0 = core_.pos();
  for (size_t r = 0; r < rows.size(); ++r) {
    core_.set_feature_slot(static_cast<uint32_t>(r));
    StepResult sr;
    const uint32_t token = plain_token(core_, rows[r], head, &sr);
    timing_.wait_us += sr.wait_us;
    timing_.host_us += sr.host_write_us + sr.host_record_us + sr.host_submit_us;
    ++timing_.rows_run;
    out.tokens.push_back(token);
    out.gpu_us += sr.wait_us;
    if (r + 1 < rows.size() && token != rows[r + 1]) break;   // a draft that is not the model's token: nothing after it runs
  }
  out.committed = static_cast<uint32_t>(out.tokens.size());
  if (core_.pos() != p0 + out.committed) fail("SequentialVerifier: position %u after %u rows from %u", core_.pos(), out.committed, p0);
  out.wall_us = (now_s() - t0) * 1e6;
  return out;
}

}  // namespace rue::engine
