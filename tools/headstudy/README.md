# tools/headstudy: the bound table of the two-stage output head

The engine's greedy head does not read the whole 248,320-row output matrix at full precision. A preselector over the two high bits of the
Q6_K quants picks 32 candidate rows per workgroup of 1,024 rows, the candidates are rescored exactly, and a guard accepts the result only when no
other row can beat the best candidate. The guard needs, for each of the 243 workgroups, a bound kappa_g on the error of the preselector:
kappa_g = max |E - A| / ||x'||, with E the exact logit, A the preselector's approximation and x' the 8-bit activation the card multiplies. The engine
uses 1.5 x kappa_g. The bound is measured, not proved (docs/ARCHITECTURE.md, "The output head"), and it belongs to ONE output matrix: the
table in `src/engine/head_kappa.hpp` was measured on the model file named in README.md.

The engine therefore checks, at load, a fingerprint of the output matrix it is given against the one stored next to the table
(`kHeadKappaFingerprint`, computed while the head arrays are built; see `src/engine/head_fingerprint.hpp`). If they differ it prints one warning
line and uses the exact full head, which is correct but slower. This directory is how to make a table for a different file.

## Check a file

```
rue-headtable --model FILE.gguf          # prints the fingerprint of output.weight; exit code 0 if it matches the compiled-in table
```

## Make a table for another file

1. Build the tools. `rue-headtable` is built with the rest of the tree. `headdump` (records the final hidden state `x_final` of every position of a
   token file with llama.cpp) is built by `build.sh` against a built llama.cpp tree (`RUE_LLAMACPP`); `headstudy` is built by `build_study.sh`
   against the `common`, `gguf` and `quant` libraries of this tree.
2. Make text sets and record `x_final` for them: `mkcorpus.sh` (code, prose and a long document), `mkthink.sh` (the model's own reasoning text), then
   `dump_all.sh code prose long think`. The published table used 97,002 positions of these four kinds; `mkhold.sh` makes a held-out set of other files,
   which is only for checking.
3. Run the study on the file: `headstudy --x code=code.f32 --x prose=prose.f32 --x long=long.f32 --x think=think.f32 --out DIR`
   (CPU, about five minutes on a 16-core machine). It writes `DIR/kappa_g_hi2.f32`: 243 float32 values, not yet multiplied by 1.5.
4. Make the header: `rue-headtable --model FILE.gguf --kappa DIR/kappa_g_hi2.f32 > src/engine/head_kappa.hpp`. It writes the table and the file's fingerprint.
   Rebuild.
5. Check the table end to end on the card and on text that was not used for the calibration: `build_e2e.sh` builds `head_e2e`, which runs the
   two-stage head on the held-out `x_final` and counts positions where it disagrees with the exact head (the published table: 0 of 26,590 positions;
   `jobs/` holds the commands that were used).

The scripts were written for the developers' build machine (`tools/box`): they read `RUE_SRC`, `RUE_DEV`, `RUE_LLAMACPP`, `RUE_ORACLE` and
`RUE_MODEL` from the environment that `tools/box` sets up, and `mkcorpus.sh` draws its text from files of the llama.cpp source tree. Step 4 was
run and checked (the table it prints for the published file equals the committed one digit for digit); steps 1 to 3 and 5 were not re-run when this
page was written.
