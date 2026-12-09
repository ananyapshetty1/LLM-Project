# Part 3 · Step 1: contrast and subset selection (recorded before any fitting)

## Primary contrast
- **Clean prompt:** `no_contradiction/reviewed/reviewed`, final label `original`.
- **Comparison prompt:** `explicit_correction/reviewed/reviewed`, final label `new`.
- Same fact in both prompts. Labels are the audited `label` column of `results/part2/classified_trials.csv`, which already includes `adjudications.csv`.

## Eligibility counts (100 facts)
| no_contradiction -> explicit_correction | facts |
|---|---|
| original -> new (**eligible**) | 54 |
| original -> original | 16 |
| original -> neither | 11 |
| neither -> neither | 15 |
| neither -> new | 2 |
| ambiguous -> ambiguous / neither | 1 / 1 |

The 46 non-eligible facts stay in the tables. They are the natural "no behavioral switch" comparison, and the 29 ambiguous trials are not dropped silently.

## Fact-level split
- F001–F015 were used for Part 1 pilot probing and layer exploration. 10 of them are eligible (F001, F002, F003, F005, F006, F007, F010, F011, F012, F013). They are **exploratory only**, for layer and site selection.
- **Confirmatory set:** the 44 eligible facts outside F001–F015. Layers, sites and scoring rules are fixed using the exploratory facts only, then applied once to the confirmatory set.

## Alignment issue found
Prompt lengths differ between the pair (clean 41–51 tokens, correction 63–78 tokens, zero equal). Position-wise patching therefore needs explicit alignment. Planned sites:
- the final prompt token, which is the only site Part 1 captured;
- the subject and fact tokens inside the claim block, aligned via `block_token_spans`.

Spans must be re-verified with the pinned tokenizer (sha256 `8db7bdd5…`) before use.

## Controls
- Order/position variants within the explicit_correction framing, from `control_token_positions.csv`.
- Neutral-slot baseline (`no_contradiction` alternative_first/last, near/far) for prompt layout.

## Constraints for later steps
- Part 2 has no archived activations, so all captures are new. Use Gemma 2 2B at revision `c5ebcd40…`, a T4 and float16, matched to the manifest. Part 1 mixed A100 and T4.
- Answer scoring: sum the log-prob of the full multi-token answer, with the token boundary checked. Report original-minus-new log-prob change under intact, corrupted, patched and sham conditions. Report per-fact effects with denominators and intervals.

## Next step
Write a capture script that loads the pinned checkpoint, verifies the tokenizer hash and block spans for the 54 eligible pairs, and checks that greedy answers on the T4 reproduce the Part 2 labels. (Done: `part3/patch.py verify`, 108/108 token-identical.)

## Exploratory results and frozen configs (recorded 2026-12-09, before any confirmatory run)
Exploratory sweep: the 10 eligible exploratory facts, 26 layers x 27 sites, 21,080 rows, T4 float16. Greedy token IDs reproduced Part 2 on all 108 checked prompts. Tokenizer hash matched; 0 boundary failures; max self-patch sham 0.032 nats.
- Intact scores: the clean prompt favored the original answer on all 10 facts (gap 3-25 nats). The correction prompt had D < 0 on only 6/10 facts, so bare-answer scoring does not always agree with the Part 2 behavioral label.
- Patching effects were small. Best single-token cell: layer 22, `q7`, mean recovery 0.5%. Best overall: layer 23, `qblock_all`, mean recovery 2.5%.
- **Primary config (preset rule, recorded before fitting):** layer 22, site `q7`.
- **Secondary config (added after viewing exploratory results, so labelled as such):** layer 23, site `qblock_all`.

Both are applied once to the 44 confirmatory facts. Nothing is tuned on the confirmatory set. Frozen file: `results/part3/chosen_config.json`.
