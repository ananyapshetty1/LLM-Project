# Part 3 · Activation patching results

Model: Gemma 2 2B, revision `c5ebcd40…`, Tesla T4, float16, eager attention. Greedy generations on all 108 checked prompts matched the Part 2 token IDs exactly, and the tokenizer hash matched the Part 2 manifest.

## Question and design

Does restoring the activations of the clean prompt (`no_contradiction`, answered `original`) inside the explicit-correction prompt (answered `new`) restore the original answer? The metric is D = logP(original answer) − logP(new answer), each a sum over the continuation `"\n\n" + answer`. Both prompts end with the identical question block, so sites are aligned from the end of the prompt. The clean prompt has no correction block, so the claim tokens could not be patched.

Layer and site were chosen on the 10 eligible facts in F001–F015 only, recorded in [part3_step1_selection.md](part3_step1_selection.md), then applied once to the 44 eligible facts outside F001–F015.

- **Primary config** (rule recorded before fitting): layer 22, site `q7` (the 7th token from the end of the prompt).
- **Secondary config** (added after viewing exploratory results, so it is exploratory in origin): layer 23, all question-block tokens (`qblock_all`).

## Results (confirmatory facts, n = 44)

| Config | Mean shift toward original | 95% bootstrap CI | Facts with positive shift | Mean recovery of D gap |
|---|---|---|---|---|
| Primary: L22 `q7` | 0.10 nats | 0.07 to 0.14 | 32/44 | 0.5% (0.3 to 0.7) |
| Secondary: L23 `qblock_all` | 0.56 nats | 0.41 to 0.70 | 39/44 | 3.0% (2.3 to 3.7) |

Typical gap between the clean and correction prompts is about 15 nats (3 to 25 across exploratory facts), so recovery means the shift divided by that gap. Per-fact values are in `results/part3/confirm_effects.csv`.

Controls:
- **Self-patch sham** (writing a prompt's own activations back) changed D by at most 0.016 nats, so the hook does not disturb the model.
- **Mismatched-fact sham** (another fact's clean activations at the same site): the true-fact patch exceeded it by 0.09 nats (95% CI 0.06 to 0.12) for the primary config and 0.41 nats (0.29 to 0.53) for the secondary. The sham's own shift was therefore about 0.01 and 0.15 nats, so most of the small shift is specific to the matching fact, not generic prompt structure.
- **Non-eligible facts** (46 facts with no behavioral switch) showed similar shifts: 0.13 nats (primary) and 0.55 nats (secondary). The effect does not track whether the model changed its answer.
- **Order and position variants** of the correction prompt gave shifts of 0.01 to 0.10 nats (primary) and 0.22 to 0.48 nats (secondary), all well under 1% to 3% of the gap.
- **Token boundary check**: 0 failures. **Neutral-slot prompts**: mean D 16.1, so the model strongly favors the original answer when nothing contradicts it.

## Interpretation

- Within the prompt pair, layers and sites tested, clean activations at the question tokens and the final token do not restore the original answer. The best case recovers about 3% of the log-probability gap. Effects are statistically distinguishable from zero and fact-specific relative to the mismatched sham, but small, and they were similar on non-eligible facts that did not switch behavior.
- This is evidence about the tested intervention only. It does not show that the answer is decided elsewhere. The correction text is the obvious candidate, but the design could not patch it because the clean prompt has no corresponding tokens. A causal account of how the model weighs a correction would need an alignment-free design, for example patching from a prompt with a neutral correction slot, or attention-level interventions.

## Limitations

- The scoring rule uses the bare answer after `"\n\n"`, while the model usually writes a full sentence. On the confirmatory facts the correction prompt scored D < 0 (favoring `new`) in only 33/44 cases, so scoring and the Part 2 labels do not always agree.
- Only one prompt pair and 44 confirmatory facts, with fixed templates and greedy decoding. Intervals describe variation across facts, not across prompt wordings.
- The secondary config was chosen after seeing exploratory data. Report it as exploratory in origin.
- Layer 25 sweeps are uninformative for non-final positions, because no later layer reads those positions.

Figure: `results/figures/figure5_part3_patching.png`. Reproduce on CPU from the saved CSVs: `python part3/analyze.py summarize`, `python part3/figures.py` (needs matplotlib).
