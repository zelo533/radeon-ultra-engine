# xstage: can the 347 dependent stages of a token overlap their weight loads with the previous stage's tail?

A synthetic token with the real stage list of one plain decode token (347 stages, 2,211 MB including the recurrent state, the real byte count of every stage type), run on the card in four forms.
No model file, no engine. C17 plus two GLSL compute shaders, Vulkan loader only. The device is picked by PCI id `0x744c` in `xstage.c`; on another card the id has to be changed (nothing was measured on another card).

Each stage is 16 KB of weights per workgroup, four 16-byte loads per lane, a reduction, and a chain of dependent loads that stands for the non-streaming part of a real stage (norm, hand-over, epilogue, reading the router's result). The chain lengths per stage type are calibrated so
that the barrier chain reproduces the in-place stage times of the engine's profile.

* `chain`: one dispatch per stage with a compute barrier between stages, as the engine does today.
* `xd` ("counter edges"): no barriers. Every workgroup of every stage adds 1 to one monotonic counter when its output is written; a workgroup of stage n waits (bounded poll) until the counter has reached the number of workgroups of all earlier stages.
* `xdp`: the same, with the stage's weight loads issued before the wait (the weights do not depend on the previous result). `down_early=1` additionally lets the routed-expert down stage wait only for the router.
* `mega`: one persistent dispatch of W workgroups that walk the stage table with a grid barrier through the same counter; `pre=1` issues the loads of the next stage before the wait. W has to be small enough for all workgroups to be resident at once.

Every wait is bounded: at most `cap` polls (default 20,000, limited to 200,000 in the code; a poll is a few tenths of a microsecond), then the wait sets bit 31 of the counter, which lets every later wait pass, so a broken schedule ends within about one cap and shows up as `gave_up_rounds` and a changed checksum.
The longest dispatch is one token (about 4 ms); a command buffer holds R = 8 tokens (limited to 60). Fence waits give up after 5 s and end the program.
Memory: 4.1 GB of device memory (a weight pool of 2.5 GiB and a 1.5 GiB buffer that is written between runs to empty the caches).

## Build and run

```
make                     # needs gcc, glslc, the Vulkan headers and loader; builds ./xstage and shaders/*.spv
./xstage --shaders shaders --rounds 5 \
  --set out:0:5 --set aout:0:5 --set router:0:4 --set rest:0:24 --set apart:0:12 --set proj:0:5 --set aproj:0:6 --set gu:6:12 \
  chain:mode=chain  xd:mode=xd  xdp:mode=xdp  xdpe:mode=xdp,down_early=1  megap336:mode=mega,pre=1,W=336  floor:mode=xdp,cap=0
```

`--set type:phops:ehops` replaces the dependent-load counts of a stage type (types: `hc proj aproj delta out aout apart router gu down head rest`); the line above holds the counts that reproduced the engine's in-place stage times (barrier chain 3,929 us against the engine's 3,969 us).
Without `--set` the program uses its built-in counts; with those the barrier chain took 4,342 us in the first run (413 us above the engine's own time; not re-run), which is why the calibrated counts are given. The `--set` values and the `floor` configuration (`cap=0`: every wait gives up at once, so nothing waits; the result is wrong by design and the program says so) are taken from the printed output of the original runs and were not re-run when this file was written.
Configurations are `name:key=value,...`; keys: `mode` (`chain`, `xd`, `xdp`, `mega`), `mix` (`full`, or a stage type for a chain of `n` stages of that type), `n`, `R`, `W`, `pre`, `cap`, `hs` (scale of every dependent-load count), `down_early`, `dbg` (count the polls), `atom` (poll with `atomicAdd(0)` instead of a volatile load).
All configurations of one call are run alternately, `--rounds` times, after one warm-up round; the first configuration with the same `mix` is the reference for the checksum.

Output: one JSON line per configuration on stdout (median, minimum, per-round times, `gave_up_rounds`, `counter_ok`, `chk_match`, `maxpolls`) and a summary line on stderr. A result counts only with `gave_up_rounds` 0, `counter_ok` true and `chk_match` true.
Polls must be `volatile coherent`: with plain `coherent` loads the compiler hoists the load and every wait gives up (the shaders show the form that works).

## Result on the tested card

Radeon RX 7900 XT, Mesa RADV 26.3.1, stock settings, 2026-12-14, median of the rounds, time of one token (R = 8 tokens per command buffer); repeat runs of the same configuration differed by 0.2 to 1 us.

| form | token | against barrier chain | checksum and counter |
|---|---:|---:|---|
| barrier chain (`chain`) | 3,929.2 us | | reference |
| counter edges (`xd`) | 3,662.6 us | -6.8 % | same, no wait gave up, at most 169 polls |
| counter edges, weights before the wait (`xdp`) | 3,500.9 us | -10.9 % | same |
| the same, down weights waiting only for the router (`xdp`, `down_early=1`) | 3,427.8 us | -12.7 % (-501 us) | same |
| no waits at all (`floor`, wrong by design) | 2,832.3 us (781 GB/s) | | differs, as intended |
| one persistent dispatch, W = 168, no preload | 4,232.8 us | +7.7 % | same |
| one persistent dispatch, W = 168 / 252 / 336, with preload | 3,856.9 / 3,881.6 / 3,691.2 us | -1.8 / -1.2 / -6.1 % | same |
| one persistent dispatch, W = 420 and 504 | not valid | | not all workgroups are resident: waits give up, checksum differs |

Sensitivity to the dependent-load counts (`hs` 0, 0.5, 1, 1.5, 2; the chain / counter edges with weights before the wait): 3,218 / 3,055 us, 3,533 / 3,216, 3,929 / 3,501, 4,362 / 3,644, 4,784 / 3,886 us. With no dependent tail at all the barrier chain is still 386 us (1.11 us per stage boundary) above the no-wait floor;
the robust part of the gain (`hs` 0: 163 us, 4 %) does not depend on the dependent-load model, the rest does.
Per stage type (chains of 40 equal stages): gain per stage of counter edges, with the weights loaded before the wait where they do not depend on the previous stage, in us: `hc` 2.15, `moe_gu` 2.5 (its weights depend on the router, so no preload), `gdn_delta` 2.12, `router` 1.32, `gdn_out` 1.40, `gdn_proj` 1.34, head 0.7.

What this does not say: the synthetic stage has no decode arithmetic, one pipeline, no multi-column loops, and only one pattern of activation reads. It is a bound for a form, not a prediction for the engine. Dropping the compute barrier also drops its cache invalidations; with them gone a consumer must read every activation coherently or after an acquire (see `docs/FINDINGS.md` section 3.4 and section 9).
The ordering relies on workgroups of a later dispatch starting after those of an earlier one, which is how RADV 26.3.1 behaved in every run (about 700 token runs) and is not a guarantee of the Vulkan specification. A wait that gives up returns a stale activation, so a real use needs an abort flag checked by the host at every token.
