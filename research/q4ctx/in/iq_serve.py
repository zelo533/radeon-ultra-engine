#!/usr/bin/env python3
"""iq_serve.py --port P --questions Q1.jsonl,Q2.jsonl --out OUT.jsonl: the multiple-choice test through `rue serve` (chat completions, reasoning off, temperature 0, one token): the letter the server answers.
rue serve has no log-probabilities, so the record has only the pick and whether it is right (compare with rue-iq's pick at the same question: iqcmp.py needs p, so it is filled with 0.97 / 0.01).
The prompt is the one of rue-iq (system message, six example turns, the question)."""
import argparse, json, sys, time, urllib.request

SYSTEM = "You answer multiple-choice questions. Reply with exactly one capital letter, A, B, C or D, and nothing else: no working, no words, no punctuation."
SHOTS = [("Which number is the largest?", ["12", "70", "45", "9"], "B"),
         ("What day of the week is it 10 days after a Monday?", ["Wednesday", "Friday", "Sunday", "Thursday"], "D"),
         ("Which word is a colour?", ["green", "quickly", "seven", "table"], "A"),
         ("What is the second smallest number in this list: 40, 12, 95, 33?", ["40", "12", "33", "95"], "C"),
         ("What is 19 x 21?", ["389", "399", "409", "379"], "B"),
         ("Which of these is a planet?", ["Sirius", "The Moon", "Andromeda", "Saturn"], "D")]


def show(text, opts):
    return text.strip() + "\n\n" + "\n".join(f"{l}. {o}" for l, o in zip("ABCD", opts)) + "\n\nAnswer:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qs = [json.loads(l) for f in a.questions.split(",") for l in open(f) if l.strip()]
    if a.limit:
        qs = qs[: a.limit]
    ok = 0
    t0 = time.time()
    with open(a.out, "w") as fo:
        for i, q in enumerate(qs):
            msgs = [{"role": "system", "content": SYSTEM}]
            for t, o, ans in SHOTS:
                msgs += [{"role": "user", "content": show(t, o)}, {"role": "assistant", "content": ans}]
            msgs.append({"role": "user", "content": show(q["q"], q["options"])})
            body = {"model": "x", "max_tokens": 1, "temperature": 0, "reasoning_effort": "none", "messages": msgs}
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            txt = (r["choices"][0]["message"].get("content") or "").strip().strip("*(). :\n")
            pick = txt[:1] if txt[:1] in "ABCD" and txt else "?"
            right = pick == q["answer"]
            ok += right
            fo.write(json.dumps({"id": q["id"], "p": 0.97 if right else 0.01, "pick": pick, "ok": right, "mass": 1.0}) + "\n")
            if (i + 1) % 200 == 0:
                print(f"  {i + 1} / {len(qs)} correct {ok} ({time.time() - t0:.0f} s)", flush=True)
    print(f"RESULT serve: n {len(qs)} correct {ok} ({100 * ok / len(qs):.2f} %)")


main()
