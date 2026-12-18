# src/draft: policy part (suffix drafter, MTP chain trace, adaptive policy, replay)

The policy part of src/draft: the copy drafter, the MTP chain trace and the adaptive policy (the DFlash2 files `dflash2_*` are described in README-dflash2.md).
Design: docs/DESIGN-windows.md 7.1, 7.3, 8, 10; what was built: docs/ARCHITECTURE.md.

```
suffix.hpp/.cpp          SuffixAutomaton: online suffix automaton over prompt + emitted tokens, match(), propose(min_len, max_len, out, cyclic)
suffix_test.cpp          unit: brute force on random texts (length and most recent end), proposals, loops, 200,000 tokens
suffix_measure_main.cpp  rue-suffix-measure: coverage / acceptance by match-length bin / tokens per round by window cap on a recorded answer
mtp_shortlist.hpp/.cpp   Shortlist (static 40,960 ids + 8,192-slot recent ring), head_top_full(): CPU model of the MTP shortlist head
mtp_shortlist_test.cpp   unit
mtp_trace_main.cpp       rue-mtp-trace: the MTP chain (depth D) for every anchor of a recorded greedy sequence, full head and shortlist head
policy.hpp/.cpp          CostTable / CostModelParams, AcceptStats, Policy (decide / observe / next_drafter), width buckets, bands
policy_json.hpp          small JSON reader (traces, gen.json, cost tables)
policy_test.cpp          unit: cost model reproduces DESIGN-windows 10 (535 tok/s for scenario b), statistics, decisions, fallback, copy ramp, hybrid
policy_gen_main.cpp      rue-policy-gen: greedy generation on the CPU reference that records routing, logits top-8 and h_nextn (W0 / W5 / W6 input)
policy_replay_main.cpp   rue-policy-replay: replay of policy variants on traces with an editable cost model; sweep of plain step x per-column cost
policy_sweep_main.cpp    rue-policy-sweep: the policy replayed with DFlash2 proposals on many recorded texts and many settings in one process (cut rule, lambda scale, calibration tables, leave-one-text-out,
                         cut features, price of a round); --convert makes a table from a capture and its study
anchor_table.hpp         the table of the drafter's proposals at every anchor of a text (the engine writes it with RUE_ANATOMY_SHADOW=1): the input of rue-policy-sweep and rue-anatomy-sim
policy_version.*         anchor translation unit
tools/replay/            w0_union.py (expert-union growth), mtp_summary.py (MTP acceptance), mtp_chain_compare.py (reference chain vs llama.cpp)
tools/oracle/oracle_mtpchain.{cpp,cmake,sh}   llama.cpp's MTP draft chain as an oracle
```

## Recorded run (rue-policy-gen)

`rue-policy-gen --tokens IDS --n N --out DIR [--threads T] [--mode ggml] [--hdump] [--keep-eos]` writes into DIR

| file | content |
|---|---|
| `gen.json` | `prompt_ids`, `generated_ids`, `stop` (`length` / `eos`), timings. **The sequence S = prompt_ids + generated_ids is the common coordinate system of every trace** |
| `top8.u8` | step-major rows of 40 layers x 8 uint8: routed experts (tap `L<l>.ffn.top8`) of the FED token of step s = position `n_prompt - 1 + s` |
| `steps.tsv` | step, position, fed token, argmax, top-8 ids, top-8 logits, logsumexp of that step's head |
| `h_nextn.f32` | (with `--hdump`) trunk residual after layer 39 before the final mixer, 8192 f32, one row per position 0 .. n_prompt - 2 + n_generated |

The runs of the policy study were made with the code and think campaign prompts and two edit prompts (edit8k and a 2K variant).

## Proposal traces (common format for the replay)

JSON lines, one object per ANCHOR index `a` of S (the position of the last emitted token; its trunk row is not processed yet), at every anchor
`a = n_prompt - 1 .. len(S) - 2`:

```
{"a": 120, "t": [tok, ...], "p": [conf, ...], "m": [margin, ...]}
```

* `t`: proposed tokens for positions a+1, a+2, ... (DFlash2: the 7 tokens of the block walk; MTP: the chain)
* `p` (optional): confidence in [0,1] of each proposal (DFlash2: the walk's max-softmax confidence; MTP: top-1 probability) - the policy bins it in 8 bins
* `m` (optional): top-1 minus top-2 logit of the step (MTP margin gate)
* a file may nest several variants under keys instead (`rue-mtp-trace` writes `{"a":..,"F":{"t":..,"m":..,"p":..},"S":{..}}`: `F` full head, `S` shortlist head); `--mtp-key` / `--dflash2-key` select one.
* A trace is valid for every policy because a drafter's proposals at anchor a depend only on S[0..a] and the true trunk rows, not on what the policy did before (all state of a drafter is rebuilt from committed rows; docs/DESIGN-windows.md 2).
  The DFlash2 tap definition (A: hc_attn.x; B: stream mean) is the producer's choice: write one file per tap.

```
rue-policy-replay --seq data/code/gen.json --name code --regime code --mtp traces/code_mtp.jsonl --mtp-key F \
                  --dflash2 traces/code_dflash2_tapA.jsonl --scenario b [--cost-json measured.json] [--sweep 500]
```
Without `--dflash2` the replay uses a SYNTHETIC DFlash2 (per-position conditional acceptance `--dflash2-c`, default the design's 0.893 code / 0.60 think) and says so in the header.

## Cost table (JSON)

`{"name": "...", "host_ms": 0.03, "verify_ms": [[w1..w32] x 4 bands], "draft_fixed_ms": [mtp, dflash2, copy], "draft_step_ms": [mtp, dflash2, copy]}`:
`verify_ms[band][W-1]` = measured GPU time of a verify window of W rows (W = 1..32; widths between buckets are priced as the next bucket: 1..8, 12, 16, 24, 32)
in context bands (< 2K, 2-16K, 16-64K, > 64K tokens); MTP draft = `draft_fixed_ms[0]` (catch-up) + steps x `draft_step_ms[0]`; DFlash2 = `draft_fixed_ms[1]` (inject + forecast).
`CostTable::from_model(CostModelParams)` builds it from the design's formula (plain step, per-column cost, expert-union fit or a measured table, rates, fallback
probability); `rue-policy-replay --scenario a|b|c` and the individual `--plain-ms --m-fix ...` options edit it; `--u-json` takes the measured union growth of
`tools/replay/w0_union.py --json`.

## Policy interface (policy.hpp)

```
Policy pol(PolicyConfig, CostTable);
offers = { MTP/DFlash2 proposals of the previous submit (tokens + conf), copy proposals (tokens + match length) }
Decision d = pol.decide(offers, ctx_len, regime);          // d.drafter == -1: plain step; else verify d.tokens (k rows after the anchor)
... run the window; n_acc = accepted proposals ...
pol.observe(offers, d, n_acc, emitted /* n_acc + 1 tokens */, ctx_len, regime, measured_round_ms);
int next = pol.next_drafter(regime, ctx_len);                // kMtp / kDflash2 / -1: which drafter runs in the next submit
```
