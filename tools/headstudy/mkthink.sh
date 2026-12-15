#!/bin/bash
# on the box: thinking-style text = the model's own greedy continuation (oracle_logits --gen) of six chat prompts with
# reasoning on; the head study teacher-forces prompt + continuation (this is the distribution decode actually sees).
set -euo pipefail
D="$RUE_DEV/khead/corpus"; mkdir -p "$D/think"; cd "$D/think"
python3 - <<'PY'
import json
P=["A train leaves city A at 9:00 going 80 km/h; another leaves city B, 300 km away, at 9:30 going 100 km/h toward A. When and where do they meet? Think it through carefully and check your answer.",
"I have a Python function that merges overlapping intervals but fails on [[1,4],[4,5]] and on an empty list. Reason about what the bug could be, write the corrected function, and explain the edge cases.",
"Plan a three-day trip to Lisbon for two people who like food and architecture but hate crowds. Think about the trade-offs between neighbourhoods before giving the plan.",
"Explain why the sky is blue but sunsets are red, then reason about what the sky would look like on a planet with a thicker nitrogen atmosphere and a red dwarf star.",
"Design a rate limiter for an HTTP API that must allow bursts of 20 requests but average 5 per second per user, across 8 servers. Reason about token bucket versus sliding window and the failure modes.",
"Is 2^61 - 1 prime? Reason about how you would verify it by hand with the Lucas-Lehmer test and walk through the first few steps."]
for i,p in enumerate(P):
    json.dump({"model":"x","messages":[{"role":"user","content":p}],"reasoning_effort":"high"},open(f"req{i}.json","w"))
PY
for i in 0 1 2 3 4 5; do
  $RUE_ORACLE/bin/oracle_tok chat req$i.json > tok$i.json 2>/dev/null
  $RUE_ORACLE/bin/oracle_logits --tokens tok$i.json --out gen$i --gen 2200 --quiet-llama > gen$i.log 2>&1
  python3 - $i <<'PY'
import json,sys
i=sys.argv[1]; t=json.load(open(f"tok{i}.json")); g=json.load(open(f"gen{i}/gen.json"))
json.dump(t["ids"]+g["generated_ids"],open(f"seq{i}.json","w")); print(i,len(t["ids"]),len(g["generated_ids"]),g["stop"],flush=True)
PY
done
python3 - <<'PY'
import json
ids=[]
for i in range(6): ids+=json.load(open(f"seq{i}.json"))
json.dump(ids,open("../think.ids.json","w")); print("think tokens",len(ids))
PY
