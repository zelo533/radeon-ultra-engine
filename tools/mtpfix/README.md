# tools/mtpfix: can a cheap correction make the draft block right more often?

Pilot tools for the model's own draft block (MTP). A drafter never changes the text (the verifier decides), so any correction of its head is exact by
construction; the question is only how much acceptance it buys on thinking text.

| file | what |
|---|---|
| `gen_prompts.py` | prompts that make the model think (code reasoning, mathematics, planning, analysis, multi-turn); split by topic hash into fit / held-out |
| `drive.py`, `job_dump.sh` | one card job: `rue serve --draft mtp` with `RUE_MTP_DUMP=PREFIX`, the prompts one after the other (greedy, no prompt cache) |
| `q6k.py` | NumPy reader of the weights file's output matrix (Q6_K) |
| `mkdata.py` | dump -> table: the head's top-16 candidates rebuilt on the host for every dumped step whose earlier steps were right |
| `fit.py` | corrections: per-token bias, linear correction of the head input (diagonal + low rank), re-ranker over the candidates with text features |
| `replay.py` | projected speed of a correction by the engine's policy replay (`rue-policy-replay`) on the held-out requests |
