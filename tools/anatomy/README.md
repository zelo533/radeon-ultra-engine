# tools/anatomy: reading the anatomy of a drafting round

Measuring only. The engine writes the tables (`RUE_ANATOMY=PREFIX`, see `src/engine/anatomy.hpp`); these scripts and `rue-anatomy-sim` (`src/draft/anatomy_sim_main.cpp`) read them.

```
# one server per run; the client is tools/bench/rue_speed.py
RUE_ANATOMY=/path/prefix RUE_CALIB_TS=1 rue serve --backend gpu --ctx 16384 --draft dflash2 ...          # PREFIX.N.rounds.tsv per request (timing run)
RUE_ANATOMY=/path/prefix RUE_CALIB_TS=1 RUE_ANATOMY_SHADOW=1 rue serve ...                                # also PREFIX.N.anchors.tsv: the proposals at EVERY anchor (not for timing)
rue-dflash2-gpu accept --text code,think,edit,prose,codellama --captures DIR --dump PREFIX                 # the same table for the recorded captures

python3 rounds.py PREFIX.0.rounds.tsv        # card time and idle gaps per part of a round, host parts, by rows verified
python3 cpu.py    PREFIX.0.rounds.tsv        # wall time against thread CPU time of the host segments
python3 flow.py   PREFIX.0.rounds.tsv PREFIX.0.anchors.tsv    # distributions, calibration, cut against hindsight, rejected tail
rue-anatomy-sim --anchors PREFIX.0.anchors.tsv --verify-us v1,..,v8 --fixed-us F --rules policy,cal,myopic,opt,fixed:5,tail:3   # the engine's cut for DFlash2 offers is the ratio E / ms; --old-cut = E - lambda ms
rue-policy-sweep --list TEXTS --cfg 'name:rule=ratio,price=anatomy' ...      # many texts and many policy settings in one process (src/draft/policy_sweep_main.cpp)
python3 levers.py                            # the lever table (edit the file list at the top)
python3 cut_features.py 'DIR/capm.*.anchors.tsv'   # does a richer confidence help the cut?
```

`RUE_CALIB_TS=1` ties the card's timestamp clock to the host clock (VK_EXT_calibrated_timestamps), so card and host appear on one time line.
`RUE_D2_PROFILE=1` prints the stage groups of the drafter in place (stage timestamps drain the card: for a table, not for a speed).
The replay (`rue-anatomy-sim --rules policy`) reproduces the engine's rounds exactly (same position, cut and accepted prefix in every round of the code, think and seed-only
requests), which is its check; the time model of a round is the caller's (`--verify-us`, `--fixed-us`).
