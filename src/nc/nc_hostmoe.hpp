// nc_hostmoe: the host CPU path for routed experts that miss the VRAM slot pool (research/m5n/DESIGN.md 3.3, 3.4).
//
// 1. KERNELS. For one expert and the layer's act32 latent (q [768], d [24]) they compute the UNWEIGHTED partial
//        y[r] = D_e . act32( relu(16 tanh((U_e . lat) / 16))^2 ),   r < 768
//    bit for bit as nc_moe_up + nc_moe_down compute it for a hit slot (twin: src/kernels/defs/nc_host.hpp, up_rows_card,
//    ref::a32::quantize, down_row_card). The weights are read from the HOST COPY in the card's tile layout
//    (defs/nc_moe_common.hpp: expert = [up tensor 4096 x 768][down tensor 768 x 4096 at down_off], MXFP4 "MX tiles" of
//    544 B, IQ3_S / IQ2_S / IQ2_XXS LTL tiles of 440 / 328 / 264 B), so one repack serves the card and the host.
//    Float order (both ISAs, identical bits): per 32-weight block an exact integer sum isum and the block scale
//    f = ldexp(act_d, e - 128) (MXFP4) or dscale * act_d (IQ), denormal results flushed; up row: acc = fma(isum_kb, f_kb, acc)
//    for kb = 0..23 from 0, h = nc_relu2(acc); hidden = act32(h) per 32 rows; down row: lane l (0..31) of tile t (0..3)
//    v_l = fma(isum, f, v_l) in t order, then the xor butterfly 16, 8, 4, 2, 1. No step depends on the thread split.
//    ISA: AVX-512 (F/BW/VL/DQ + VNNI: vpdpbusd on magnitudes x sign-applied activations, vpshufb nibble table for MXFP4,
//    gathers from the ggml grids for the IQ types) or a scalar fallback; chosen at run time (RUE_M5N_HOST_ISA=scalar|avx512).
//    The scalar path calls std::fma: it is slow on a CPU without FMA instructions but gives the same bits.
//    REQUIREMENT: the calling thread's MXCSR must have FTZ and DAZ off (the default); the workers set it themselves.
//
// 2. WORKERS (HostExpertWorkers). N pinned threads (default 6, split over the L3 domains / CCDs; RUE_M5N_HOST_THREADS,
//    RUE_M5N_HOST_CPUS) take jobs in posting order. Per job:
//      wait   every thread busy-spins on the job's serial word (*seq == seq_value, written last by the card's mail
//             dispatch) and on the job state; the first thread that sees it moves the job to RUNNING. If the word is not
//             seen within wait_us (RUE_M5N_WAIT_US, default 2000) of the moment the workers started waiting for this job,
//             thread 0 moves it to TIMEOUT: hstat = 0 is written and done() is called with kTimeout (the card then
//             computes the misses itself, nc_moe_up mode 2 + nc_moe_down over PCIe). A late mail is ignored.
//      up     the missed slots (mail word 30 & job.allow, ids < n_experts), m of them, in slot order; their 4096 up rows in
//             units of 32 rows (one act32 block of the hidden vector), m * 128 units split into N contiguous ranges;
//      barrier (spin, yields after a long wait);
//      down   m * 48 units of 16 down rows split the same way; rows go to hp[j][r] (slot j, f32 [10][768]);
//      finish the last thread to arrive stores hstat = the answered slot bits (release, after every hp row) and calls
//             done(ctx, job, result) with kOk. Rows of slots that are not answered are never written.
//    No allocation after construction (ring of 64 jobs, hidden scratch for 10 experts in two
//    sets by job parity, so jobs may be posted back to back); idle workers spin idle_spin_us after
//    the last job, then sleep on a futex (post() wakes them: post a token's jobs BEFORE submitting its command buffer so
//    the workers are spinning when the first mail arrives). Destruction cancels pending jobs (done() with kCancelled,
//    hstat = 0) and joins the threads.
//    No Vulkan here: done() is the hook in which the engine calls vkSetEvent (or hands that to its event thread).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace rue::nc::hostmoe {

constexpr int kLatent = 768, kHidden = 4096, kUsed = 10;
constexpr uint32_t kMiss = 0xFFFFFFFFu;
constexpr int kMailMissMask = 30;   // mail word: bit j = slot j missed (nc_router.comp)

// Weight type = shader variant t of nc_moe_up / nc_moe_down: 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS.
uint32_t tile_bytes(int t);                     // 544, 440, 328, 264 (32 blocks of 32 weights)
inline uint32_t tensor_bytes(int t) { return 3072u * tile_bytes(t); }   // one expert tensor (up or down): 3,072 tiles
const char* type_name(int t);
int type_from_name(const std::string& s);       // mxfp4 | iq3_s | iq2_s | iq2_xxs (also iq3s, iq2s, iq2xxs, 0..3); -1 if unknown

enum class Isa { Scalar, Avx512 };
bool avx512_available();
Isa best_isa();                                 // RUE_M5N_HOST_ISA=scalar|avx512, else AVX-512 when the CPU has it
const char* isa_name(Isa isa);

// Hidden act32 vector of one expert (the input of the down rows): q [4096] (every q is in 0..127: relu^2 >= 0), d [128].
struct alignas(64) Hidden {
  int8_t q[kHidden];
  float d[kHidden / 32];
};

// The latent in the arrangement the up tiles read (made once per job and thread, 3.5 KB): the up tensor's 32-block tiles
// start at block columns 0, 8, 16 (tile % 3), so tile phase p, block l reads latent block (8 p + l) % 24.
struct alignas(64) LatentPrep {
  int8_t q[3][1024];
  float d[3][32];
};
void prep_latent(const int8_t* aq /*[768]*/, const float* ad /*[24]*/, LatentPrep& lp);

// Up rows [r0, r1) of one expert (r0, r1 multiples of 32): hid.q[r0, r1) and hid.d[r0 / 32, r1 / 32).
void up_rows(Isa isa, int t, const uint8_t* up_tiles, const LatentPrep& lp, uint32_t r0, uint32_t r1, Hidden& hid);
// Down rows [r0, r1) of one expert: y[r - r0] for r in [r0, r1).
void down_rows(Isa isa, int t, const uint8_t* down_tiles, const Hidden& hid, uint32_t r0, uint32_t r1, float* y);
// Whole expert on the calling thread: y [768]; `hid` is scratch (and holds the hidden vector afterwards).
void expert_partial(Isa isa, int t, const uint8_t* expert, uint32_t down_off, const int8_t* aq, const float* ad, float* y, Hidden& hid);

// ---- workers ---------------------------------------------------------------------------------------------------------------

struct HostMoeConfig {
  int threads = 6;
  std::vector<int> cpus;          // explicit CPU list (one per thread); empty = automatic placement
  bool pin = true;
  uint32_t wait_us = 2000;        // mail deadline per job
  uint32_t idle_spin_us = 300;    // spin this long on an empty queue before sleeping
  Isa isa = Isa::Scalar;
  // defaults + RUE_M5N_HOST_THREADS, RUE_M5N_HOST_CPUS ("3,4,5,11-13"), RUE_M5N_WAIT_US, RUE_M5N_HOST_ISA
  static HostMoeConfig from_env();
};

enum : uint32_t { kOk = 0, kTimeout = 1, kCancelled = 2 };

struct HostMoeResult {
  uint32_t status = kOk;
  uint32_t hstat = 0;             // slots answered (what was stored to *hstat)
  uint32_t misses = 0;            // m
  double wait_us = 0;             // from the start of waiting for this job to seeing the serial word
  double compute_us = 0;          // from seeing the serial word to done() (hp + hstat written)
};

struct HostMoeJob {
  const uint32_t* mail = nullptr;       // u32 [64] as nc_router writes it (words 0..9 ids, 30 miss mask)
  const uint32_t* seq = nullptr;        // serial word, written last; the job starts when *seq == seq_value
  uint32_t seq_value = 0;
  const int8_t* aq = nullptr;           // latent act32 q [768] (what nc_moe_up reads at pc.aq)
  const float* ad = nullptr;            // latent act32 d [24]
  const uint8_t* host = nullptr;        // host copy: expert e at host + e * host_stride, up tiles then down tiles at down_off
  uint64_t host_stride = 0;
  uint32_t down_off = 0;
  uint32_t n_experts = 512;             // ids >= n_experts are not answered
  int type = 0;
  uint32_t allow = 0x3FFu;              // slots the host may answer
  float* hp = nullptr;                  // f32 [10][768] unweighted partials (nc_moe_down pc.hp)
  uint32_t* hstat = nullptr;            // u32 (nc_moe_down / nc_moe_up pc.hstat)
  void (*done)(void* ctx, const HostMoeJob& job, const HostMoeResult& r) = nullptr;   // called once per job, on a worker
  void* ctx = nullptr;
  uint64_t tag = 0;                     // free for the caller
};

struct HostMoeStats {
  uint64_t jobs = 0, ok = 0, timeouts = 0, cancelled = 0, experts = 0;
  double compute_us_sum = 0, wait_us_sum = 0;
};

class HostExpertWorkers {
 public:
  explicit HostExpertWorkers(const HostMoeConfig& cfg);
  ~HostExpertWorkers();   // cancels pending jobs, joins
  HostExpertWorkers(const HostExpertWorkers&) = delete;
  HostExpertWorkers& operator=(const HostExpertWorkers&) = delete;

  // Single producer. Copies the job into the ring; false when 64 jobs are in flight (nothing posted). Returns the job's index.
  bool post(const HostMoeJob& job, uint64_t* index = nullptr);
  uint64_t posted() const;
  uint64_t completed() const;           // jobs whose done() has returned
  // Wait (sleeping in steps of ~50 us) until completed() >= n or timeout_ms passes; true when reached.
  bool wait_completed(uint64_t n, uint32_t timeout_ms);
  HostMoeStats stats() const;
  int threads() const;
  const std::vector<int>& cpus() const;   // the CPU of each worker (-1 = not pinned)
  Isa isa() const;

  struct Impl;
 private:
  std::unique_ptr<Impl> impl_;
};

// CPU list for n workers: physical cores (first SMT sibling), split evenly over the L3 domains, the highest-numbered cores
// of each domain first (the low cores keep the engine's own threads). Falls back to 0..n-1 when sysfs is not readable.
std::vector<int> auto_cpus(int n);
std::vector<int> parse_cpu_list(const std::string& s);   // "3,4,5,11-13"; throws rue::Error on bad syntax

}  // namespace rue::nc::hostmoe
