# window-algebra: what a verification round costs, and what it would have to cost (arithmetic only)

Round time = V(W) + drafter + hand-over, with V(W) = a + r (W - 1): `a` the first row (a plain token), `r` one added row. Pure Python 3, standard library only, no input files, no card. Both scripts print tables and finish in a fraction of a second.

* `think.py`: speed of a thinking-text round with the model's own draft block (chain of depth 1 to 4, tokens per round 1.69, 2.08, 2.28, 2.37 from the measured conditional acceptance of one text) as a function of `a`, `r`, the hand-over `g` and the draft-chain cost. At today's costs (a = 4,035 us, r = 646 us, g = 200 us, chain 113 + 139 us per depth) it prints 351 tokens per second at depth 2, against 342 measured through the server (the model does not include the first-row premium of a two-row window or the margin gate).
* `acc.py`: the same model against a shift of the conditional acceptance at every depth (+0.03, +0.05, +0.08, +0.10, +0.15): +0.05 gives 2.56 tokens per round at depth 3 and +6.7 % speed (357 to 381 tokens per second in the model, at today's costs).

What `docs/FINDINGS.md` section 5.2 takes from them: the sensitivities (first row -10 %, added row -10 %, drafter and hand-over -100 us, acceptance +0.05) and the first row and added row a round would need for a given speed.
Left out of this directory on purpose: the replay of the engine's cut rule on recorded anchor tables of a code request (it reproduced the engine's 538 tokens per second at 536.5 and its calibrated static cut at 553.9), because the anchor tables are written by a statistics recorder that is not part of this repository and could not be regenerated from the tree;
and the knock-out copy of the dense K-quant kernel, a variant of an engine kernel with parts removed for timing, which needs the engine's build. The code-round numbers in `docs/FINDINGS.md` section 5.2 that depend on them are labelled as one measurement of one text.
