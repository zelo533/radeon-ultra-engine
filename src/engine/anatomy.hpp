// Radeon Ultra Engine, engine: the anatomy of a drafting round (measuring only; nothing here changes what the engine computes).
//
// With RUE_ANATOMY=PREFIX the round loop records, for every round, the host times of its parts (proposal, cut, verification pass with its rows / record / submit / wait,
// commit of the drafter, delivery, policy update) and, when the card's timestamp clock can be tied to the host clock (RUE_CALIB_TS=1, VK_EXT_calibrated_timestamps), the
// start and end of the card's work for every submit (a GPU timestamp before and after the submit's command buffers), so that the idle gaps of the card can be read in ONE clock.
// At the end of a request PREFIX.<n>.rounds.tsv (one line per round) is written. RUE_ANATOMY_SHADOW=1 additionally runs the DFlash2 forecast for EVERY anchor position of the
// generated text (the anchors a round skips as well) and writes PREFIX.<n>.anchors.tsv; its extra card work makes that run unfit for timing.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace rue::vk {
class Context;
}

namespace rue::engine {

class StepSubmitter;

// CPU time of the calling thread in seconds (CLOCK_THREAD_CPUTIME_ID): what a host segment costs without the time the scheduler took away from the thread
double thread_cpu_s();

// One submit as the host and the card saw it. Times are CLOCK_MONOTONIC seconds (now_s()); c0 / c1 are 0 until the stamps were read.
struct AnatPhase {
  double h_prep = 0;              // the host starts the work that precedes this submit
  double h_sub0 = 0, h_sub1 = 0;  // around the submit call
  double h_done = 0;              // the fence was seen
  double c0 = 0, c1 = 0;          // card: first / last stamp of the submit, mapped to the host clock
  StepSubmitter* sub = nullptr;
  uint32_t set = 0, groups = 0;   // the stamp set of the submit and its number of stamp pairs (0 = no stamps)
  bool used = false;
};

struct AnatRound {
  uint64_t idx = 0;
  uint32_t pos = 0;               // position of the anchor
  int regime = 0;
  double t0 = 0, t_end = 0;       // round start / end (after the policy update and the callback)
  double c_t0 = 0, c_prop1 = 0, c_rec0 = 0, c_rec1 = 0, c_vend = 0, c_com1 = 0, c_end = 0;   // thread CPU time at: start, end of the forecast call, start / end of the re-record of the window, end of verify(), end of the commit, end
  AnatPhase prop;                 // DFlash2 forecast of this round's proposals (own submit)
  double h_prop0 = 0, h_prop1 = 0;   // the propose() call (host work before the submit, the submit, the wait, the read of the output)
  double h_note = 0;              // inside propose: note_token + set_anchor (host, before the submit)
  double h_dec0 = 0, h_dec1 = 0;  // the cut (policy decide + the checks after it)
  AnatPhase ver;                  // verification pass
  double v_t0 = 0, v_write = 0, v_record = 0;   // inside verify(): start, end of write_rows(+profile), end of patch (re-record)
  double v_end = 0;               // verify() returns
  std::vector<AnatPhase> inj;     // commit: one inject per pass of up to 8 rows
  double h_commit0 = 0, h_commit1 = 0;   // commit_rows() call
  double h_note_commit = 0;       // inside commit: note_token loop
  double h_obs0 = 0, h_obs1 = 0;  // bookkeeping + policy.observe (statistics, trace file) before the callback
  double h_cb0 = 0, h_cb1 = 0;    // the delivery callback (server: JSON, SSE write)
  // flow
  uint32_t cap_rows = 0, room = 0, rows = 0, n_off = 0, k_dec = 0, k = 0, n_acc = 0, committed = 0, emitted = 0;
  uint32_t L = 0;                 // proposals (of those offered) equal to the model's tokens, counted from the first (known only up to what the round verified: see n_known)
  uint32_t n_known = 0;           // offered proposals whose outcome the emitted tokens decide
  float conf[8] = {};
  bool plain = false, hold = false, stopped = false;
  double exp_tokens = 0, exp_ms = 0;   // the policy's own estimate of the chosen cut
  uint32_t wait_set_valid = 0;
};

class Anatomy {
 public:
  static Anatomy* get();           // null unless RUE_ANATOMY is set
  static bool shadow();            // RUE_ANATOMY_SHADOW=1

  void bind(vk::Context* ctx) { ctx_ = ctx; }
  AnatRound& begin_round(uint64_t idx);
  AnatRound& cur() { return rounds_.back(); }
  bool empty() const { return rounds_.empty(); }
  bool live() const { return live_; }   // inside a round of the round loop: drafters and the verifier may fill cur()
  void set_live(bool b) { live_ = b; }
  // reads the stamps of the phases not yet read (call when no phase is still in flight); maps them to the host clock
  void flush();
  // writes PREFIX.<n>.rounds.tsv and starts a new request
  void end_request(const std::string& note);
  const std::string& prefix() const { return prefix_; }
  uint64_t request_no() const { return req_; }

  // the shadow table: forecast of every anchor (position -> 7 tokens + confidences)
  struct Anchor {
    uint32_t pos = 0;
    int32_t tok[7] = {};
    float conf[7] = {};
    float margin[7] = {};      // top-1 minus top-2 head logit of the row (before the selector walk)
    int32_t choice[7] = {};    // rank (by head logit) of the candidate the selector walk chose
    uint32_t n = 0;
  };
  void add_anchor(const Anchor& a) { anchors_.push_back(a); }
  // `copy_at(pos, out7)`: what the copy drafter would propose at the anchor at `pos` (called with ascending positions): the length of its match (0 = no proposal) and its first 7 tokens (-1 = none).
  using CopyProbe = std::function<int(uint32_t pos, int32_t* out7)>;
  void write_anchors(const std::vector<int32_t>& content, uint32_t prompt_len, int think_open, int think_close, const CopyProbe& copy_at = nullptr);

 private:
  Anatomy() = default;
  void read_phase(AnatPhase& p);
  vk::Context* ctx_ = nullptr;
  std::string prefix_;
  uint64_t req_ = 0;
  std::vector<AnatRound> rounds_;
  std::vector<Anchor> anchors_;
  size_t flushed_ = 0;
  bool live_ = false;
  bool calib_ok_ = false;
  double dev_cal_ = 0, host_cal_ = 0;   // one calibration pair (card clock us, host seconds), refreshed at every flush
  double max_dev_us_ = 0;
};

}  // namespace rue::engine
