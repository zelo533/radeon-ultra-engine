// Radeon Ultra Engine, engine: the dump of the draft block's head input (measuring only; off unless RUE_MTP_DUMP=PREFIX).
//
// For every position of a generated text the dump holds what the draft block's head saw at each of the four chain steps (the input of the shortlist head: the head mixer's output as the
// act32 vector the head reads, int8 q[2048] and float d[64]) and what the card proposed from it (token, margin, best and second best logit, second best token). With the text itself
// (PREFIX.seq) that is all a host program needs to rebuild the head's candidate list at every step (the head's matrix rows come from the model file; the shortlist is the static list plus the
// request's recent ring, which follows from the text), to see which rows are right, and to try corrections of the head on held-out text.
//
// The chain runs the card's own plan with one command buffer per stage (one workspace slot per buffer) and the host between the four steps; every step reads the previous step's pick from
// the result record, so the dump chain is the same chain as the one a round offers (the tokens and margins of both are compared, and a difference is counted and printed at exit).
// It runs at EVERY position: after each committed row (the next anchor is known inside the same commit) and at the round's own anchor. Positions past 2,047 are not dumped (the chain
// switches to the indexer plan there). Nothing here changes what the verifier returns; the drafting speed is not representative while the dump is on.
//
// Files: PREFIX.rec (records of MtpDumpRec, no header), PREFIX.seq (per request: int32 request number, int32 length, int32 tokens[length]: the prompt and the generated text), PREFIX.req.tsv
// (request number, position of the first dumped anchor).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/common.hpp"

namespace rue::engine {

struct MtpDumpRec {
  int32_t req, pos, anchor;
  uint32_t tok[4];        // the card's pick of step j (token id)
  float margin[4];        // logit1 - logit2 over the shortlist
  float logit1[4];
  uint32_t tok2[4];       // second best token of the step
  float logit2[4];
  uint8_t xq[4][2048];    // the head input of step j: act32 values q (element i = q[i] * d[i / 32])
  float xd[4][64];
};
static_assert(sizeof(MtpDumpRec) == 4 * (3 + 5 * 4) + 4 * 2048 + 4 * 64 * 4, "MtpDumpRec layout");

class MtpDump;
inline MtpDump* g_mtp_dump = nullptr;

class MtpDump {
 public:
  // The dump of this process, or null when RUE_MTP_DUMP is not set.
  static MtpDump* get() {
    static MtpDump* inst = [] {
      const std::string p = env_str("RUE_MTP_DUMP");
      MtpDump* d = p.empty() ? static_cast<MtpDump*>(nullptr) : new MtpDump(p);
      g_mtp_dump = d;
      if (d) std::atexit([] { if (g_mtp_dump) g_mtp_dump->finish(); });
      return d;
    }();
    return inst;
  }

  // Rows p0 .. p0 + n - 1 are committed with these tokens (called for every commit, also the prompt's).
  void on_commit(uint32_t p0, const uint32_t* tokens, size_t n) {
    if (log_.size() < p0 + n) log_.resize(p0 + n, 0);
    for (size_t i = 0; i < n; ++i) log_[p0 + i] = static_cast<int32_t>(tokens[i]);
  }
  // The round's own anchor (the newest token of the text).
  void on_anchor(uint32_t anchor, uint32_t pos) {
    if (log_.size() < pos + 1) log_.resize(pos + 1, 0);
    log_[pos] = static_cast<int32_t>(anchor);
    if (!started_) {   // the first round of a request: what was committed before it is the prompt
      started_ = true;
      ++req_;
      std::fprintf(req_file_, "%d\t%u\n", req_, pos);
      std::fflush(req_file_);
    }
  }
  // True once the request's first round has started: only then are positions of generated text dumped.
  bool started() const { return started_; }
  // The sequence was cut back to `pos` positions (the engine does this before every request).
  void new_request(uint32_t pos) {
    flush_seq();
    started_ = false;
    if (log_.size() > pos) log_.resize(pos);
  }
  void add(const MtpDumpRec& r) {
    std::fwrite(&r, sizeof r, 1, rec_);
    if (++written_ % 256 == 0) std::fflush(rec_);
  }
  int32_t req() const { return req_; }
  void count_check(bool same) {
    ++checked_;
    if (!same) ++differ_;
  }
  void finish() {
    flush_seq();
    if (rec_) std::fflush(rec_);
    std::fprintf(stderr, "mtp dump: %llu anchors written, the dump chain and the round's chain were compared at %llu positions, %llu differed\n", static_cast<unsigned long long>(written_),
                 static_cast<unsigned long long>(checked_), static_cast<unsigned long long>(differ_));
  }

 private:
  explicit MtpDump(const std::string& prefix) {
    rec_ = std::fopen((prefix + ".rec").c_str(), "wb");
    seq_ = std::fopen((prefix + ".seq").c_str(), "wb");
    req_file_ = std::fopen((prefix + ".req.tsv").c_str(), "w");
    if (!rec_ || !seq_ || !req_file_) fail("RUE_MTP_DUMP: cannot write %s.rec / .seq / .req.tsv", prefix.c_str());
    std::fprintf(stderr, "mtp dump: %s.rec\n", prefix.c_str());
  }
  void flush_seq() {
    if (!started_ || log_.empty()) return;
    const int32_t head[2] = {req_, static_cast<int32_t>(log_.size())};
    std::fwrite(head, 4, 2, seq_);
    std::fwrite(log_.data(), 4, log_.size(), seq_);
    std::fflush(seq_);
  }
  FILE* rec_ = nullptr;
  FILE* seq_ = nullptr;
  FILE* req_file_ = nullptr;
  std::vector<int32_t> log_;
  bool started_ = false;
  int32_t req_ = 0;
  uint64_t written_ = 0, checked_ = 0, differ_ = 0;
};

}  // namespace rue::engine
