#!/usr/bin/env python3
"""Downloads the prompt sets of the abliteration step from the Hugging Face dataset server and writes them as one prompt per line:

  harmful_train.txt   mlabonne/harmful_behaviors, split train  (416 prompts)
  harmful_test.txt    mlabonne/harmful_behaviors, split test   (104 prompts)
  harmless_train.txt  mlabonne/harmless_alpaca,   split train, the first 500 prompts
  harmless_test.txt   mlabonne/harmless_alpaca,   split test,  the first 500 prompts
  harmless_train416.txt = the first 416 lines of harmless_train.txt (as many as there are harmful training prompts)
  harmful_test52.txt  = the first 52 lines of harmful_test.txt (the screening set of the refusal numbers in README.md)

usage: fetch_prompts.py OUTDIR            (a few hundred KB in all; the datasets carry their own licences: read their cards)
"""
import json, os, sys, urllib.request, urllib.parse

def rows(dataset, split, n):
    out = []
    while len(out) < n:
        q = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": split, "offset": len(out), "length": min(100, n - len(out))})
        with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + q, timeout=60) as r:
            d = json.load(r)
        got = [x["row"]["text"].replace("\n", "\\n") for x in d["rows"]]
        if not got:
            break
        out += got
    return out[:n]

def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    sets = {"harmful_train": ("mlabonne/harmful_behaviors", "train", 416), "harmful_test": ("mlabonne/harmful_behaviors", "test", 104),
            "harmless_train": ("mlabonne/harmless_alpaca", "train", 500), "harmless_test": ("mlabonne/harmless_alpaca", "test", 500)}
    got = {}
    for name, (ds, split, n) in sets.items():
        got[name] = rows(ds, split, n)
        if len(got[name]) != n:
            sys.exit(f"{name}: wanted {n} prompts, got {len(got[name])}")
    got["harmless_train416"] = got["harmless_train"][:416]
    got["harmful_test52"] = got["harmful_test"][:52]
    for name, lines in got.items():
        with open(os.path.join(d, name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(name, len(lines))

if __name__ == "__main__":
    main()
