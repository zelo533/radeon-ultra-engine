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
build/hostbw THREADS SECONDS [MIB] [CPUBASE] [CPUSTEP]
                                         DRAM read rate of the host with AVX-512 loads (at most 12 seconds)
build/hostdot MODEL TENSOR [THREADS] [SECONDS]
                                         an exact AVX-512 form of the engine's dense Q8_0 mat-vec (`mv_k`, 16 lanes per row) on a real tensor; compares every row bit for bit with a scalar copy of the card kernel's arithmetic
                                         (`emul_row` in `src/kernels/defs/mv_host.hpp`), then times it (at most 6 seconds). TENSOR is a Q8_0 tensor name, for example `blk.3.attn_output.weight`.
```

Every wait is bounded. `hand` and `offload` make the card wait for a host-set event inside the command buffer; the host answers within 20 ms (`hand`) or 10 ms (`offload`) of the mail even when it did not see it, and every event is also set when the program stops on an error, `die()`, SIGINT or SIGTERM.
**Stop these programs with SIGINT or SIGTERM only.** A process that is killed with SIGKILL or stopped with SIGSTOP while the card waits for its event leaves the card waiting until the kernel driver's job timeout (see `docs/STATUS.md`, 9). A command buffer holds at most 40 such waits. Fence waits give up after 2 to 5 seconds.
Arguments are limited in the code so that no dispatch or wait can run long: `--pad` 0 to 5,000, `--iters` 1 to 100,000, `--hold` 0 to 10,000 us, `--warm` 0 to 2,000, `--n` 1 to 40; `hostbw` takes 1 to 64 threads and at least 64 MiB, `hostdot` 1 to 32 threads (these limits were added after the measurements and the programs were not re-run).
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
