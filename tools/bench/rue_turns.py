#!/usr/bin/env python3
"""rue_turns.py: what a drafter that missed commits in one turn costs in the next turn of the same conversation (interleaved A/B inside one server).

Turn 1 is an answer without reasoning (the code request of rue_speed.py), run under setting A or B; turn 2 continues the same conversation with a request that reasons, so that the model's own draft
block (MTP) proposes. Under setting B the server leaves the draft block's cache without the rows of turn 1 (RoundOptions::skip_idle_commit, set through the RUE_ROUND_OVERRIDE file as rue_ab.py does);
under A it keeps it current. The prompt cache keeps the conversation, so turn 2 reads only its new tokens and the draft block meets turn 1 as it was left. The text of turn 2 must be the same under both
settings (drafting never changes it); the speed and the accepted / verified drafts of turn 2 are what differs.

  RUE_ROUND_OVERRIDE=/tmp/ov.txt rue serve --backend gpu --ctx 16384 --draft auto --port 8080 &
  python3 tools/bench/rue_turns.py --port 8080 --override /tmp/ov.txt --rounds 4 --setting 'keep=skip_idle_commit 0' --setting 'skip=skip_idle_commit 1'
"""
import argparse, http.client, json, os, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rue_speed as rs  # noqa: E402

FOLLOW = ("Now think it through and explain, step by step, which parts of that module are the hardest to get right under concurrent use and how you would test each of them.\n")


def post(a, body):
    conn = http.client.HTTPConnection(a.host, a.port, timeout=a.timeout)
    conn.request("POST", a.path, json.dumps(body), {"content-type": "application/json"})
    r = conn.getresponse()
    data = json.loads(r.read())
    conn.close()
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--path", default="/v1/chat/completions")
    p.add_argument("--model", default="x")
    p.add_argument("--override", required=True)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--setting", action="append", required=True)
    p.add_argument("--turn1-tokens", type=int, default=500)
    p.add_argument("--turn2-tokens", type=int, default=500)
    p.add_argument("--timeout", type=float, default=300)
    a = p.parse_args()
    a.key, a.no_stream, a.extra_json, a.effort_style = None, False, None, "strata"
    settings = [(s.partition("=")[0], s.partition("=")[2]) for s in a.setting]
    res = {n: [] for n, _ in settings}
    for rnd in range(a.rounds + 1):   # round 0 is a warm-up
        for name, lines in settings:
            with open(a.override + ".tmp", "w") as f:
                f.write(lines.replace(";", "\n") + "\n")
            os.replace(a.override + ".tmp", a.override)
            body1 = {"model": a.model, "max_tokens": a.turn1_tokens, "temperature": 0, "reasoning_effort": "off",
                     "messages": [{"role": "user", "content": rs.CODE}]}
            d1 = post(a, body1)
            ans = d1["choices"][0]["message"]["content"]
            body2 = rs.body_for(a, a.turn2_tokens, "high", FOLLOW)
            body2["messages"] = [{"role": "user", "content": rs.CODE}, {"role": "assistant", "content": ans}, {"role": "user", "content": FOLLOW}]
            r = rs.ask(a, body2)
            tm = r.get("timings") or {}
            row = {"tps": r.get("decode_tps"), "sha": r["sha"], "read": tm.get("prompt_n"), "acc": tm.get("draft_n_accepted"), "ver": tm.get("draft_n"), "n": r["completion_tokens"]}
            if rnd > 0:
                res[name].append(row)
            print(f"round {rnd} {name:<8} turn 2: {row}")
    base = None
    for name, _ in settings:
        t = [r["tps"] for r in res[name] if r["tps"]]
        m = statistics.mean(t)
        base = base or m
        print(f"{name:<8} turn 2 decode mean {m:.1f} ({(m / base - 1) * 100:+.1f} %)  drafts {sum(r['acc'] or 0 for r in res[name])}/{sum(r['ver'] or 0 for r in res[name])}  "
              f"prompt tokens read {sorted(set(r['read'] for r in res[name]))}  hashes {sorted(set(r['sha'] for r in res[name]))}")


if __name__ == "__main__":
    main()
