# hetero: what can the host cores, the integrated GPU and the PCIe link add to a decode token?

Stand-alone probes, no engine and no model (except `hostdot`, which reads the model file read-only). C17 plus three tiny GLSL compute shaders and two host programs. The card is picked by PCI id `0x744c` (`HET_DEVICE_ID=<hex>` picks another AMD device, for example the processor's integrated GPU).
Nothing was measured on another card. Build: `make` (needs `gcc`, `glslc`, the Vulkan headers and loader, `pthread`; `MARCH=native` by default because the host programs use AVX-512 and, for `hostdot`, VNNI: a host without them does not build or run them).

## Programs

```
build/het devs                           list the Vulkan devices, heaps and memory types (no GPU work)
build/het pcie [--type N] [--dev-mib N] [--host-mib N]
                                         read rate of the device from device memory, from host memory (type N) and from both in one dispatch;
                                         then dependent dispatches of 4.2 MB and 16.7 MB with 0 to 3 of 64 tiles read from host memory
build/het hand [--mail N] [--in N] [--mode 0|1|2] [--iters N] [--pad N] [--hold US] [--marker 0|1] [--noevent 1]
                                         card -> host -> card hand-over inside one command buffer: a shader publishes a serial number, the host sees it
                                         and sets a VkEvent that the command buffer waits for; GPU timestamps around the wait
build/het offload [--stage-kb N] [--cpu-kb N] [--k64 N] [--n N] [--warm N] [--marker 0|1] [--real 0|1] [--cons 0|1]
                                         a chain of n dependent stages in which the host does a slice of every stage (reads cpu-kb of DRAM), against the same chain without the host
build/het mail [--layers N] [--iters N] [--hold US] [--deadline US] [--data sh|pat|patb|copy|direct] [--serial sh|xchg|upd|fill] [--after LIST]
              [--mt cached|wc|du|ducached|bar|bardu|N] [--queue gfx|comp] [--marks K] [--mix-mb N] [--mix-n N] [--route-kb N] [--post-kb N] [--tsw 0|1] [--cpu N]
                                         the Mistral 5 Nano mail in the shape of a token (research/m5n/DESIGN.md 3.4): one submit of 28 layers, each a router stage,
                                         a 4 KB mail to host memory in the chosen form, mixer stages of --mix-mb MB, a wait for a host-set event, an answer read and
                                         a post stage; a pinned host thread spins on the serial word, checks the 4 KB, holds --hold us and sets the event. Latency is
                                         measured from the card's timestamp at the router's end in calibrated host time; every iteration also runs the chain without waits
./m5mail.sh                              the variants behind "Mistral 5 Nano: the mail inside a token" below (SET=2 the second batch, SMALL=1 for a small GPU)
build/hostbw THREADS SECONDS [MIB] [CPUBASE] [CPUSTEP]
                                         DRAM read rate of the host with AVX-512 loads (at most 12 seconds)
build/hostdot MODEL TENSOR [THREADS] [SECONDS]
                                         an exact AVX-512 form of the engine's dense Q8_0 mat-vec (`mv_k`, 16 lanes per row) on a real tensor; compares every row bit for bit with a scalar copy of the card kernel's arithmetic
                                         (`emul_row` in `src/kernels/defs/mv_host.hpp`), then times it (at most 6 seconds). TENSOR is a Q8_0 tensor name, for example `blk.3.attn_output.weight`.
```

Every wait is bounded. `hand`, `offload` and `mail` make the card wait for a host-set event inside the command buffer; the host answers within 20 ms (`hand`), 10 ms (`offload`) or --deadline (`mail`, at most 20 ms) of the mail even when it did not see it, and every event is also set when the program stops on an error, `die()`, SIGINT or SIGTERM.
**Stop these programs with SIGINT or SIGTERM only.** A process that is killed with SIGKILL or stopped with SIGSTOP while the card waits for its event leaves the card waiting until the kernel driver's job timeout (see `docs/STATUS.md`, 9). A command buffer holds at most 40 such waits. Fence waits give up after 2 to 5 seconds.
Arguments are limited in the code so that no dispatch or wait can run long: `--pad` 0 to 5,000, `--iters` 1 to 100,000, `--hold` 0 to 10,000 us, `--warm` 0 to 2,000, `--n` 1 to 40; `mail` takes `--layers` 1 to 36, `--iters` 1 to 2,000, `--hold` 0 to 2,000 us; `hostbw` takes 1 to 64 threads and at least 64 MiB, `hostdot` 1 to 32 threads (these limits were added after the measurements and the programs were not re-run).
`hostbw` and `hostdot` pin threads with `sched_setaffinity`; run them with `nice -n 19` and a few threads on a machine that does other work.
`het pcie` and `het offload` stream up to 2 GiB of device memory and 1 GiB of host memory.

## Result on the tested card and host

Radeon RX 7900 XT on PCIe 4.0 x16, Ryzen 9 9950X3D (two core complexes), Mesa RADV 26.3.1, stock settings, 2026-12-14. Host load at the time between 3 and 14 for the card probes (other jobs ran on the machine). All numbers are one run per configuration unless a range is given.

* Host DRAM read rate (`hostbw`, quiet host): 52.2 GB/s with one thread, 52.9 with six threads on one core complex, 62.7 to 63.0 with six threads spread over both complexes (6.6 to 8.0 % of the card's 791 GB/s). One run with 16 threads on a loaded host (load 40 to 45) gave 54.6 GB/s, so a floor; the rate of 16 threads on a quiet host is not known.
* Exact CPU form of the dense Q8_0 kernel (`hostdot`): 0 of 13,320 rows differ from the scalar copy of the card kernel's arithmetic, on six real tensors of the tested file; 103 to 120 GB/s of weights per core and 629 to 793 GB/s with 6 threads when the matrix is cache-resident (compute rate, not DRAM; the 256 x 8,192 shape runs at 53 GB/s per core).
  The shape of the order tested is `mv_k` at 16 lanes per row; the engine's `hc_read` kernel has its own order and was not reproduced. The card kernel itself was not run on these tensors by this program.
* PCIe read of host memory by the card (`het pcie`): 24.4 to 27.9 GB/s, additive to the VRAM stream (763.8 GB/s from device memory alone; with 2 of 64 tiles on the host 763.7 + 24.6 = 788.3 GB/s, +3.2 %, in a 67 MB dispatch). In stage-sized dependent dispatches the gain is gone:
  16.7 MB stage 22.27 us device only against 22.42 / 21.98 us with 1 of 64 tiles on the host and 22.49 / 22.24 us with 2 of 64 (memory types 2 / 5; inside the 1 % noise); 4.2 MB stage 6.24 us against 6.39 (1/64), 6.59 (2/64) and 8.55 us (3/64): a loss.
* The processor's integrated GPU (Vulkan device `0x13c0`, 2 CUs): 43.4 GB/s from its own heap, 39 to 41 GB/s from host memory types, 44 to 49 GB/s in mixed dispatches: the same DDR5 as the CPU's reads, so no bandwidth beyond the CPU's.
* Hand-over inside a command buffer (`het hand`): a one-lane store from a tiny dispatch, a compute barrier, a timestamp, then a wait for a host-set event: the card's idle gap until the host's answer is 1.3 to 1.7 us at the median (p99 2.7 to 2.9 us in most variants, 7.7 us with a memory barrier in the shader) on top of the host's own time, 250 to 300 iterations per configuration; stage A with its barrier costs 5.4 us and stage B 1.2 to 1.9 us.
  The host saw the store before the fence in 2,000 of 2,000 rounds (three store forms, three memory types). That is not general: in a chain of stages without timestamps, mails of 4.2 MB stages were not seen within 10 ms in 83 to 98 % of the layers; and a `vkCmdWriteBufferMarker2AMD` write was never seen before the fence in 250 of 250 rounds.
  `vkSetEvent` to the fence being seen by the host: 7.0 to 7.7 us.
* Host slice of every stage (`het offload`, one host thread reading cold DRAM with AVX-512 loads): a 16.7 MB stage with 2 of 64 tiles on the host: 22.27 us per layer against 21.92 (+0.35 us, +1.6 %); a 67 MB stage with 4 of 64: 87.37 against 82.41 us (+5.7 %); with a 1.4 ms streaming preamble in the same command buffer (`--warm 400`) every configuration lost a nearly constant 7.6 us per layer (16.7 MB: 22.3 us against 29.8 to 30.5 us; 67 MB: 87.2 us against 94.8 to 98.5 us; 163 MB: 211.7 us against 220.0 to 223.2 us);
  4.2 MB stages: mails not seen in 10 ms in 83 to 98 % of the layers. The cause of the 7.6 us was not found. Taken together at most +0.8 % of a plain token [computed from the chain gains], with CPU kernels for most of the thirteen weight types of the file still to write.

The arithmetic behind these numbers and what they mean for decode: `docs/FINDINGS.md` section 6.9.

## Mistral 5 Nano: the mail inside a token (`het mail`, 2026-12-18)

Same card, host and Mesa as above (raw output: `results/mail-1.log` to `mail-3.log`, from `./m5mail.sh` with SET=1, 2, 3); host load 2 to 15 (other jobs on the machine); host thread pinned to core 2; one run per variant.
Shape: one submit = 28 layers; per layer a 4.2 MB router stage, the 4 KB mail, 4 mixer stages of 15 MB (60 MB) each followed by a compute barrier, a timestamp,
`vkCmdWaitEvents2` (HOST/HOST_WRITE -> COMPUTE/SHADER_READ), a timestamp, a 1-lane answer read and a 2 MB post stage. About 2.9 ms per submit without waits (8.2 ms with 200 MB mixers).
The host holds 50 us after seeing a mail unless noted, deadline 2 ms. 400 iterations (11,200 waits) per variant, 1,000 (28,000) where the table says so.
"Latency" = host saw the serial word minus the card's timestamp at the router's end, calibrated (`VK_KHR_calibrated_timestamps`, deviation 2.3 us).
"Idle" = the card's timestamps right before and after the wait (they add their own cache flushes: see below). "Cost" = (GPU span with waits - span without) / 28.
Mail forms: `sh` = a 1-workgroup mail dispatch after a compute barrier copies the router's device-local 4 KB to host memory and stores the serial word last (DESIGN 3.4);
`direct` = the router's workgroup 0 writes the 4 KB and the serial itself (`memoryBarrierBuffer()` in between); `copy` = `vkCmdCopyBuffer` + serial by `vkCmdUpdateBuffer`/`vkCmdFillBuffer`.
"then" = what follows the mail before the first mixer dispatch. Memory: `cached` type 5 (HOST_VISIBLE|COHERENT|CACHED), `ducached` type 10 (same + DEVICE_COHERENT|DEVICE_UNCACHED_AMD),
`du` type 8, `wc` type 2, `bar` type 3 (VRAM through the BAR), `bardu` type 9.

| variant | mail form | memory | seen < 2 ms | seen <= 50 us | latency p50 / p99 / max (us) | idle per wait p50 / mean (us) | cost per layer (us) |
|---|---|---|---:|---:|---:|---:|---:|
| bar (28,000) | sh, then compute barrier | cached | 100 % | 100 % | 2.85 / 9.90 / 11.4 | 8.76 / 8.99 | 6.85 |
| bar-again (28,000, end of job) | same | cached | 100 % | 99.993 % | 3.12 / 10.34 / 79.8 | 8.36 / 8.75 | 6.48 |
| bar-ts / bar-tiny / bar-ev / hbar | sh, then barrier + timestamp / + 1-lane dispatch / + device event / barrier to HOST_READ | cached | 100 % | 99.99-100 % | 2.80-2.85 / 9.9-10.1 | 8.2-8.8 / 8.8-9.0 | 6.5-6.8 |
| xchg-bar, sh-upd-bar | sh with `atomicExchange` serial / serial by `vkCmdUpdateBuffer` | cached | 100 % | 100 % | 2.86 / 9.97; 3.68 / 10.33 | 8.8 / 8.9 | 6.6-6.7 |
| copy-upd-bar, copy-fill-bar | copy, then barrier | cached | 100 % | 99.99 % | 3.53-3.57 / 10.1-10.2 | 7.7-8.1 / 8.6-8.8 | 6.4-6.7 |
| wc-bar, du-bar | sh, then barrier | wc; du | 100 % | 99.99 %; 100 % | 2.85 / 9.89; 3.00 / 10.26 | 8.9; 8.3 | 6.7; 6.5 |
| vram-bar | sh, then barrier | bar (VRAM) | 100 % | 100 % | 3.29 / 3.84 (4 KB read by the host: 48 us) | 11.6 / 12.1 | 9.81 |
| none, ts | sh, nothing (or only a timestamp) before the mixer | cached | 100 % | 99.98-99.99 % | 24.4 / 25.1 / 199 | 9.3-9.4 | 6.9-7.0 |
| du-none, duc-none (28,000) | sh, nothing | du; ducached | 100 % | 100 % | 21.2-21.5 / 24.1-24.2 | 8.5-8.7 / 8.9 | 6.6-6.7 |
| vramdu-none | sh, nothing | bardu | 100 % | 99.99 % | 22.5 / 24.9 | 29.2 / 28.5 | 25.9 |
| copy-upd-none | copy, nothing | cached | 100 % | 99.98 % | 8.36 / 12.78 | 7.9 / 8.7 | 6.35 |
| direct-none, direct-bar | direct, nothing / barrier | cached | 100 % | 100 % | 3.54 / 9.31; 1.86 / 10.10 | 7.4-7.9 / 8.5-8.7 | 6.1-6.4 |
| direct-du (28,000) | direct, nothing | ducached | 100 % | 100 % | 1.00 / 1.61 / 47.9 (25 negative) | 7.36 / 8.56 | 6.13 |
| ctl-none-1 (2,800) | sh, nothing; one 60 MB mixer stage, no timestamps around the wait | cached | 100 % | 77.3 % | 40.8 / 62.0 / 70.3 | - | 9.58 |
| duc-none-1 | the same | ducached | 100 % | 79.2 % | 42.9 / 60.7 | - | 9.41 |
| ctl-bar-1, bar-notsw | sh, then barrier; no timestamps around the wait | cached | 100 % | 99.99 % | 2.85 / 10.4 | - | -2.4 (the chain with waits was faster) |
| comp-bar, comp-none | sh, then barrier / nothing; compute-only queue | cached | 100 % | 100 % | 2.05 / 9.07; 23.0 / 26.1 (3 and 691 negative) | 1.88 / 2.27 | 3.6-3.8 |
| bar-marks8 | sh, then barrier; device-only event set every 8 layers | cached | 100 % | 100 % | 2.87 / 9.84 | 8.28 / 8.71 | 6.43 |
| long-bar, long-bar-m3 | sh, then barrier; 200 MB mixers (8.2 ms submit), without / with event marks every 3 layers | cached | 100 % | 100 %; 99.98 % | 3.00 / 9.98; 2.97 / 10.20 | 8.4 / 8.9 | 6.5-6.8 |
| long-duc, long-duc-m3 | sh, nothing; 200 MB mixers | ducached | 100 % | 82.4 %; 87.1 % | 40.8 / 60.8 / 570; 38.8 / 60.8 | 8.2-8.3 / 8.8 | 6.5-6.7 |
| bar-h0, bar-h100, bar-h200 | sh, then barrier; host holds 0 / 100 / 200 us | cached | 100 % | 100 % | 2.86-2.89 / 9.8-10.3 | 8.56 / 8.83; 10.08 / 11.08; 110.4 / 111.5 | 6.69; 8.58; 109.0 |
| duc-h100 | sh, nothing; hold 100 us | ducached | 100 % | 99.99 % | 21.0 / 23.5 / 962 | 31.5 / 30.9 | 28.4 |

In the first batch (39 variants, 546,000 waits) no mail missed the 2 ms deadline and the card never read a wrong answer word.

Second batch (25 variants, 330,400 waits, no deadline missed, no wrong answer word). `r64` = a 64 KiB router (one workgroup: the mail is written at the router's end);
`pat` = a 1-workgroup mail dispatch that writes the data itself (it does not read the router's output, so nothing orders it after the router); `patb` = the same after a compute barrier.

| variant | mail form | memory | seen <= 50 us | latency p50 / p99 / max (us) | data not yet valid at the first read | cost per layer (us) |
|---|---|---|---:|---:|---:|---:|
| d-du-r64 (28,000), d-du-r64-2 (28,000) | direct at the router's end, nothing after | ducached | 99.996 %; 100 % | 1.37 / 1.80 / 87.7; 1.38 / 1.81 / 3.9 | 0 | 3.3; 6.4 |
| d-du-r64-ctl (28,000) | the same, one 60 MB mixer stage, no barrier anywhere before the wait | ducached | 99.996 % | 0.94 / 1.60 / 258 | 0 | 12.6 |
| d-du8-r64, d-du-r64-xchg, d-du-h100 | direct; type 8 (not cached on the host) / `atomicExchange` serial / hold 100 us | du; ducached | 99.99-100 % | 1.38 / 1.80-1.86 | 0 (4 KB read 6.4 us from type 8) | 6.2-6.4; h100: 23.0 |
| d-du-long, d-du-long-m3 | direct, 200 MB mixers, without / with event marks | ducached | 100 %; 99.991 % | 0.97 / 1.65 / 4.5; 185 | 0 | 6.4-6.5 |
| d-ca-r64, d-ca-r64-ctl, d-wc-r64 | direct, nothing after | cached; cached (no barrier at all); wc | 100 %; 100 %; 99.98 % | 3.73 / 9.06; 7.15 / 11.8; 3.73 / 8.85 | 13 %; 3 %; 9 % | 6.4; 14.3; 6.4 |
| sh-du-r64 | sh, nothing | ducached | 99.991 % | 21.4 / 23.9 / 759 | 0 | 6.4 |
| pat-du, pat-ca | pat, nothing | ducached; cached | 99.991 %; 100 % | -1.30 / 9.38; 4.70 / 10.7 (the mail ran beside the router: 6,745 and 521 negative) | 0; 4 % | 6.5 |
| patb-du, patb-du-ctl | patb, nothing (ctl: one 60 MB mixer stage) | ducached | 100 %; 99.991 % | 18.1 / 23.5; 31.5 / 39.6 | 0 | 6.7; 0.2 |
| ts-2 / patb-du-ts / bar-ts-2 | sh / patb / sh + barrier, then a timestamp | cached; ducached; cached | 100 %; 99.991 %; 100 % | 24.7 / 25.7; 17.6 / 22.7; 2.78 / 9.38 | 32 %; 0; 6 % | 6.5-6.6 |
| bar-3 (28,000), bar-r64 | sh, then barrier (64 KiB router in bar-r64) | cached | 99.996 %; 100 % | 2.82 / 9.85 / 83.6; 2.87 / 9.62 | 7 %; 5 % | 6.5-6.6 |
| d-du-comp | direct, compute-only queue | ducached | 100 % | -6.29 / -0.04 (11,099 of 11,200 negative: see below) | 0 | 3.6 |

The timestamp right after the mail dispatch (ts-2, patb-du-ts, bar-ts-2) says when the mail dispatch had finished: 19.5 us (ts-2) and 16.3 us (patb-du-ts) after the router's end
when nothing separates the mail from the first mixer dispatch, 1.64 us with a compute barrier after the mail. With `ducached` the host saw the serial 1.31 us after that timestamp
(p1 0.59 us); with `cached` 5.0 us after it (at the next barrier's L2 write-back).

Third batch (17 variants, 308,000 waits, no deadline missed, no wrong answer word): the same latency measured from the layer's start (the card's timestamp right after
the previous layer's wait), which the router-end latency hides when the router itself finishes late.

| variant | mail form | memory | router end from layer start p50 (us) | mail seen from layer start p50 / p90 / p99 / max (us) | seen <= 50 us of router end | data not yet valid at the first read | idle per wait p50 (us), cost per layer (us) |
|---|---|---|---:|---:|---:|---:|---:|
| bar (28,000), bar-again (28,000) | sh, then barrier | cached | 9.5 | 12.3-12.4 / 16.8-17.0 / 19.5 / 24.8-92.6 | 100 %; 99.996 % | 2.5 %; 1.7 % | 8.7-8.8, 6.7-6.8 |
| du-bar | sh, then barrier | ducached | 9.5 | 12.5 / 17.0 / 19.5 / 96.2 | 99.991 % | 0 | 8.9, 6.7 |
| d-du-bar (28,000), d-du-bar-again (28,000) | direct, then barrier | ducached | 9.8-9.9 | 11.4 / 16.7 / 18.7 / 87.7-350 | 99.993 %; 99.989 % | 0 | 7.9, 6.4-6.5 |
| d-du-r64-bar (28,000) | direct at the end of a 1-workgroup router, then barrier | ducached | 5.0 | 6.5 / 13.6 / 14.1 / 96.6 | 99.996 % | 0 | 8.4, 6.5 |
| d-ca-bar | direct, then barrier | cached | 9.6 | 11.5 / 17.0 / 19.5 / 24.9 | 100 % | 7.8 % | 8.0, 6.5 |
| d-du (28,000), d-du-r64 (28,000) | direct, nothing after | ducached | 32.0; 26.6 | 32.9 / 34.0 / 34.4; 27.7 / 29.9 / 30.2 | 100 %; 99.993 % | 0 | 7.4-8.3, 6.2-6.4 |
| patb-du | patb, nothing | ducached | 9.5 | 27.2 / 30.5 / 32.7 | 100 % | 0 | 8.8, 6.7 |
| none | sh, nothing | cached | 9.6 | 34.8 / 35.2 / 35.4 / 180 | 99.991 % | 26 % | 8.3, 6.3 |
| bar-h100, d-du-bar-h100 | as bar / d-du-bar, host holds 100 us | cached; ducached | 9.6; 9.8 | 12.4 / 17.5 / 19.7; 11.4 / 16.9 / 18.7 | 100 % | 1.4 %; 0 | 12.8, 11.4; 8.8, 6.6 |
| d-du-h100, d-du-r64-h100 | as d-du / d-du-r64, hold 100 us | ducached | 32.1; 26.6 | 33.0 / 34.1 / 34.6; 27.8 / 30.0 / 30.5 | 100 %; 99.991 % | 0 | 26.4, 22.0; 26.1, 22.8 |
| bar-long, d-du-bar-long | 200 MB mixers (8.4 to 8.8 ms submit) | cached; ducached | 9.5; 9.8 | 12.4 / 17.0 / 19.5 / 485; 11.4 / 16.7 / 18.7 / 67 | 99.991 % | 2.6 %; 0 | 8.3, 6.7; 8.0, 6.5 |

### What this says

* In all three batches 1,184,400 mails were seen before the 2 ms deadline (no fallback), and the card never read a wrong answer. "Seen" is therefore not the question on this card; *when* is.
* A mail is seen within a few microseconds only when **a compute barrier follows the dispatch that writes it, before the next large dispatch**. Without one, two things delay it:
  1. a small dispatch that overlaps a streaming dispatch finishes late: the 1-workgroup mail dispatch ended 16 to 20 us after the router (the timestamp after it), and a router that is
     followed directly by the mixer ended at 26.6 to 32 us from the layer's start instead of 5 to 9.8 us. The router-end latency of 1 us in `d-du` was real but measured from a late router;
  2. in host-cached memory (`cached`, `wc`) the store stays in the card's L2 until the next barrier's write-back (the first mixer stage's barrier: 24 us; with one 60 MB stage 41 us p50, 77 % within 50 us).
     `DEVICE_UNCACHED_AMD` memory removes this delay (the host saw the serial 1.3 us after the mail dispatch's own timestamp) but not delay 1.
  RADV records a barrier's cache flush lazily and emits it before the *next* dispatch or timestamp, and `vkCmdWaitEvents2` emits its wait before any pending flush. A barrier that is the last
  command before the wait is therefore flushed only after the wait: this is why the earlier chain (`het offload`, 4.2 MB stages, mail then wait) missed 83 to 98 % of its mails, and why a timestamp
  after the barrier (`het hand`) fixed it. Here every mail is followed by mixer dispatches, so the flush is always emitted before the wait.
* With the barrier, every form gives 99.989 to 100 % within 50 us of the router's end on runs of 28,000 waits, p99 8.8 to 10.4 us (14 to 20 us from the layer's start); the rare outliers (max 24 to 485 us) are
  a few per run and look like host scheduling (the host thread is pinned, but the machine ran other jobs: load 2 to 15). Serial word by shader store, `atomicExchange`, `vkCmdUpdateBuffer` or
  `vkCmdFillBuffer`, a copy instead of a shader, a timestamp, a device-only event, a tiny dispatch or a barrier to HOST_READ after the barrier move the p50 by at most 0.8 us.
* **Data before the serial word is not guaranteed in host-cached memory**: when one shader stores the data and then the serial word (with `memoryBarrierBuffer()` and a workgroup barrier
  between them) into `cached` memory, the host saw the serial before all 4 KB were readable in 1.4 to 32 % of the mails; `wc` 0.03 % (mail dispatch) and 9 % (direct); copy or
  update/fill forms 0 to 0.07 %. A re-read fixed every one (the host compares against the known pattern; the engine has no pattern and needs a check of its own,
  for example the serial in every 64-byte line). With `ducached` (type 10) or `du` (type 8) it was 0 in every run; type 8 is uncached for the host too (4 KB read 6.4 us instead of 0.18 us).
  VRAM through the BAR (`bar`) was seen as fast but the host's 4 KB read took 48 us.
* The wait itself costs nothing measurable when the host's answer is already there (no timestamps around the wait: -2.4 us per layer against the chain without waits). The 8 to 9 us of "idle"
  and the 6.5 to 6.9 us per layer in every other row come from the two timestamps around each wait (each emits the pending cache flushes); the engine should not time its waits this way.
  The host has the mixer's time minus the mail latency: with 60 MB of mixer (about 80 us) a 100 us hold cost 0 to 4.6 us per layer with the barrier forms and 16 to 22 us with the late forms;
  200 us made the card wait 110 us per layer.
* One token as one 8.4 to 8.8 ms submit (200 MB of mixer per layer) changed nothing; device-only event marks every 3 or 8 layers changed nothing for the mail.
* The compute-only queue: its timestamps are not usable for this (bottom-of-pipe timestamps landed after later dispatches: 3 to 11,099 negative latencies of 11,200), and the same chain
  without waits ran 3.26 ms there against 2.85 ms on the graphics queue (+14 %). Not pursued.

Recommended form for DESIGN 3.4: the router's last workgroup writes the 4 KB mail and then the serial word (after `memoryBarrierBuffer()`) straight into a host-visible
`DEVICE_COHERENT | DEVICE_UNCACHED_AMD | HOST_CACHED` buffer (type 10 here), followed by a compute barrier before the mixer. No separate mail dispatch, no device-local copy.
Measured: 11.4 us from the layer's start to the host seeing it (p99 18.7 us), 1.4 us after the router's end (p99 8.8 us), 99.989 to 99.993 % within 50 us on 2 x 28,000 waits,
data valid at the first read in every case. If the router keeps a device-local mail, the separate mail dispatch with a barrier after it is 1 us later (12.3 us p50) and needs the same memory type
or a per-line check.

Not measured here: the engine's real router and mixer kernels and their workgroup counts (the streams are synthetic reads), a real host compute load (the host "computes" by spinning),
other Mesa versions or cards, the quiet-host tail (all runs shared the machine), and whether the barrier after the router costs anything when the real mixer could have overlapped it.
