#include "engine/anatomy.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>

#include "common/common.hpp"
#include "engine/plan.hpp"
#include "vk/context.hpp"

namespace rue::engine {

double thread_cpu_s() {
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

Anatomy* Anatomy::get() {
  static Anatomy* a = [] {
    const std::string p = env_str("RUE_ANATOMY");
    if (p.empty()) return static_cast<Anatomy*>(nullptr);
    auto* x = new Anatomy();
    x->prefix_ = p;
    return x;
  }();
  return a;
}

bool Anatomy::shadow() {
  static const bool s = env_flag("RUE_ANATOMY_SHADOW");
  return s;
}

AnatRound& Anatomy::begin_round(uint64_t idx) {
  rounds_.emplace_back();
  rounds_.back().idx = idx;
  return rounds_.back();
}

void Anatomy::read_phase(AnatPhase& p) {
  if (!p.used || !p.sub || p.groups == 0 || p.c1 != 0) return;
  const std::vector<double> us = p.sub->stamp_us(p.set, p.groups);
  // first stamp of the first group, last stamp of the last group (the card clock in microseconds)
  const double a = us.front(), b = us.back();
  if (calib_ok_) {
    p.c0 = host_cal_ + (a - dev_cal_) * 1e-6;
    p.c1 = host_cal_ + (b - dev_cal_) * 1e-6;
  } else {
    p.c0 = a * 1e-6;   // card clock only (not comparable with the host times)
    p.c1 = b * 1e-6;
  }
}

void Anatomy::flush() {
  if (!ctx_) return;
  double dev = 0, host = 0, dv = 0;
  calib_ok_ = ctx_->calibrated_now(&host, &dev, &dv, 16);
  if (calib_ok_) {
    host_cal_ = host;
    dev_cal_ = dev;
    max_dev_us_ = std::max(max_dev_us_, dv);
  }
  for (size_t i = flushed_; i < rounds_.size(); ++i) {
    AnatRound& r = rounds_[i];
    read_phase(r.prop);
    read_phase(r.ver);
    for (auto& p : r.inj) read_phase(p);
  }
  flushed_ = rounds_.size();
}

static double rel(double t, double t0) { return t > 0 ? (t - t0) * 1e6 : -1.0; }

void Anatomy::end_request(const std::string& note) {
  if (rounds_.empty()) return;
  flush();
  const std::string fn = strf("%s.%llu.rounds.tsv", prefix_.c_str(), static_cast<unsigned long long>(req_));
  if (FILE* f = std::fopen(fn.c_str(), "w")) {
    char la[64] = "";
    if (FILE* lf = std::fopen("/proc/loadavg", "r")) {
      if (!std::fgets(la, sizeof la, lf)) la[0] = 0;
      std::fclose(lf);
      for (char* c = la; *c; ++c)
        if (*c == '\n') *c = 0;
    }
    std::fprintf(f, "# %s calibrated=%d max_deviation_us=%.2f loadavg=[%s]\n", note.c_str(), calib_ok_ ? 1 : 0, max_dev_us_, la);
    std::fprintf(f,
                 "idx\tpos\tregime\tcap_rows\trows\tk_dec\tn_off\tn_acc\tcommitted\tL\tn_known\tplain\thold\tt0_us\t"
                 "prop0\tprop_note\tprop_sub0\tprop_sub1\tprop_done\tprop_c0\tprop_c1\tprop1\t"
                 "dec0\tdec1\t"
                 "ver0\tver_write\tver_record\tver_sub0\tver_sub1\tver_done\tver_c0\tver_c1\tver_end\t"
                 "com0\tcom_note\tinj_sub0\tinj_sub1\tinj_done\tinj_c0\tinj_c1\tcom1\tinj_passes\t"
                 "obs0\tobs1\tcb0\tcb1\tt_end\t"
                 "cpu_prop1\tcpu_rec0\tcpu_rec1\tcpu_vend\tcpu_com1\tcpu_end\t"
                 "conf1\tconf2\tconf3\tconf4\tconf5\tconf6\tconf7\texp_tok\texp_ms\n");
    const double base = rounds_.front().t0;
    for (const AnatRound& r : rounds_) {
      const double t0 = r.t0;
      const AnatPhase& I = r.inj.empty() ? AnatPhase{} : r.inj.front();
      std::fprintf(f, "%llu\t%u\t%d\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%d\t%d\t%.1f\t", static_cast<unsigned long long>(r.idx), r.pos, r.regime, r.cap_rows, r.rows, r.k_dec, r.n_off, r.n_acc,
                   r.committed, r.L, r.n_known, r.plain ? 1 : 0, r.hold ? 1 : 0, (t0 - base) * 1e6);
      std::fprintf(f, "%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t", rel(r.h_prop0, t0), rel(r.h_note, t0), rel(r.prop.h_sub0, t0), rel(r.prop.h_sub1, t0), rel(r.prop.h_done, t0),
                   rel(r.prop.c0, t0), rel(r.prop.c1, t0), rel(r.h_prop1, t0));
      std::fprintf(f, "%.1f\t%.1f\t", rel(r.h_dec0, t0), rel(r.h_dec1, t0));
      std::fprintf(f, "%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t", rel(r.v_t0, t0), rel(r.v_write, t0), rel(r.v_record, t0), rel(r.ver.h_sub0, t0), rel(r.ver.h_sub1, t0),
                   rel(r.ver.h_done, t0), rel(r.ver.c0, t0), rel(r.ver.c1, t0), rel(r.v_end, t0));
      std::fprintf(f, "%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%zu\t", rel(r.h_commit0, t0), rel(r.h_note_commit, t0), rel(I.h_sub0, t0), rel(I.h_sub1, t0), rel(I.h_done, t0), rel(I.c0, t0),
                   rel(I.c1, t0), rel(r.h_commit1, t0), r.inj.size());
      std::fprintf(f, "%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t", rel(r.h_obs0, t0), rel(r.h_obs1, t0), rel(r.h_cb0, t0), rel(r.h_cb1, t0), rel(r.t_end, t0));
      std::fprintf(f, "%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t", (r.c_prop1 - r.c_t0) * 1e6, (r.c_rec0 - r.c_t0) * 1e6, (r.c_rec1 - r.c_t0) * 1e6, (r.c_vend - r.c_t0) * 1e6, (r.c_com1 - r.c_t0) * 1e6,
                   (r.c_end - r.c_t0) * 1e6);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "%.4f\t", r.conf[j]);
      std::fprintf(f, "%.4f\t%.4f\n", r.exp_tokens, r.exp_ms);
    }
    std::fclose(f);
    std::fprintf(stderr, "anatomy: %zu rounds -> %s\n", rounds_.size(), fn.c_str());
  }
  rounds_.clear();
  flushed_ = 0;
  ++req_;
}

void Anatomy::write_anchors(const std::vector<int32_t>& content, uint32_t prompt_len, int think_open, int think_close, const CopyProbe& copy_at) {
  if (anchors_.empty()) return;
  const std::string fn = strf("%s.%llu.anchors.tsv", prefix_.c_str(), static_cast<unsigned long long>(req_));
  if (FILE* f = std::fopen(fn.c_str(), "w")) {
    std::fprintf(f, "# prompt_len %u content_len %zu think_open %d think_close %d regime0 %d\n", prompt_len, content.size(), think_open, think_close, rounds_.empty() ? 1 : rounds_.front().regime);
    std::fprintf(f, "# text");
    for (size_t i = prompt_len > 0 ? prompt_len - 1 : 0; i < content.size(); ++i) std::fprintf(f, " %d", content[i]);
    std::fprintf(f, "\n");
    std::fprintf(f, "pos\tn\tt1\tt2\tt3\tt4\tt5\tt6\tt7\tc1\tc2\tc3\tc4\tc5\tc6\tc7\tm1\tm2\tm3\tm4\tm5\tm6\tm7\tr1\tr2\tr3\tr4\tr5\tr6\tr7\tcl\tcp1\tcp2\tcp3\tcp4\tcp5\tcp6\tcp7\n");
    // a cut feature (statistics): what the copy drafter proposes at each anchor
    for (const Anchor& a : anchors_) {
      std::fprintf(f, "%u\t%u", a.pos, a.n);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%d", j < static_cast<int>(a.n) ? a.tok[j] : -1);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%.6f", j < static_cast<int>(a.n) ? a.conf[j] : 0.0f);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%.4f", j < static_cast<int>(a.n) ? a.margin[j] : 0.0f);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%d", j < static_cast<int>(a.n) ? a.choice[j] : -1);
      int32_t cp[7] = {-1, -1, -1, -1, -1, -1, -1};
      const int cl = copy_at ? copy_at(a.pos, cp) : 0;
      std::fprintf(f, "\t%d", cl);
      for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%d", cp[j]);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
    std::fprintf(stderr, "anatomy: %zu anchors -> %s\n", anchors_.size(), fn.c_str());
  }
  anchors_.clear();
}

}  // namespace rue::engine
