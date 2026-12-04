# Part 2 · Behavioral evaluation

## Running the study

The [Part 2 README](README.md) describes offline reproduction of the audited release and the original CUDA workflow. The analysis can reuse the archived raw generations directly. The completed study requires no new inference.

For a separate CUDA replication, authenticate to Hugging Face with an account that has accepted the [Gemma access terms](https://huggingface.co/google/gemma-2-2b). Use one process per checkpoint directory. Matching model and runtime settings reuse completed generations, and changed settings create separate cohorts. Adjudications require the trial ID, matching raw response digest, label and reason.

## Design and inference

The 500 primary trials reproduce the reviewed prompt strings for all 100 facts and five unordered framing categories. The 2,000 supplemental trials cross the five categories with two statement orders and two placements of the claim pair. Every fact appears in every cell.

- **Relative order / recency.** Swap the original and alternative blocks while holding spacer placement and the final question fixed. The no-contradiction control swaps a neutral slot with the original.
- **Prompt position / distance.** Place the same task-irrelevant spacer before both claim blocks (near) or after both (far), while holding claim order and the final question fixed. Each within-framing control uses the same blocks and separators in each layout. BPE boundary differences can affect token counts. Actual offsets and distances are exported.
- **Wording.** In the crossed controls the correction identifies the initial record by subject and property so it can appear first. Reviewed prompts retain their exact original wording. The estimand compares layouts within the crossed experiment. It does not treat a comparison of reviewed and supplemental layouts as an isolated position effect.

The Part 2 runner uses the Part 1 Gemma 2 2B model identifier and CUDA dtype convention. The Colab fix resolves the Hugging Face repository SHA before loading and passes that revision to both the tokenizer and model. Generation is greedy with a 24-new-token cap and one prompt per call. The run manifest records the resolved checkpoint commit, tokenizer hash, runtime and generation configuration. Raw generations include token IDs, token counts, span offsets and stop reasons. Trial order is shuffled with a fixed seed, and every prompt is evaluated independently.

## Outcome definitions

- **Adoption** is the fraction of all facts emitting the alternative answer in a cell.
- **Retention** is the fraction of all facts emitting the original answer in a cell.
- **Revision** is alternative adoption among facts emitting the original answer in the same layout's no-contradiction baseline. **Baseline retention** uses that same denominator and counts original responses. Each layout's baseline failures remain in the raw data and unconditional rates. Conditional exclusions are listed explicitly. Conditional estimates across layouts can select different facts and are not used for position tests.
- **Thresholds** are operational rate cutoffs of 25%, 50% and 75% for baseline-conditioned revision. The main cutoff is 50%. A framing is marked above or below a cutoff only if its pointwise 95% interval lies wholly on one side, and otherwise marked inconclusive. The output also lists each fact's set of adopting framings. Without a validated strength scale, the design does not identify a minimum evidential strength or a continuous dose threshold.

The parser normalizes case, Unicode, whitespace and an optional leading article. It checks token boundaries, looks for an affirmative answer in common formats, and flags competing mentions, qualifications, empty responses and recognizable capped fragments. A response containing neither target and no detected partial answer is labeled neither. Ambiguous and neither are retained in primary denominators and count as no observed adoption or retention. Tables include an ambiguity upper-bound sensitivity within each fixed denominator and a resolved-only summary conditional on original/new classifications. The review queue contains all automatic neither and ambiguous labels. The historical pilot audit compares 14 manually adjudicated responses and 61 legacy string labels separately. Legacy labels are not independent ground truth, and the pilot helped inform parser rules. A blinded independent review of a sample of both confident and unresolved Part 2 labels is needed to estimate full-run classification error.

## Statistics and interpretation

Rates use pointwise 95% Wilson intervals. Exact two-sided McNemar tests compare the binary outcomes within facts, with 95% conservative paired rate-difference intervals formed from simultaneous exact binomial bounds on the two discordant proportions. Holm correction is applied across both outcomes within each of four families. The reviewed framing family has 20 tests (10 pairs × two unconditional outcomes). The reviewed conditional family has 12 tests (six contradictory-framing pairs × two outcomes on the shared baseline-original subset). Each supplemental family has 20 tests (five framings × two layout strata × two outcomes). Baseline layout contrasts are placebo diagnostics. The paired figures show pointwise intervals. Category breakdowns are descriptive and the categorical cutoffs are unadjusted.

The 100 synthetic facts share question templates, answer patterns and categories. Fact-level intervals and tests apply an independent-fact sampling model as a working approximation. Dependence among templated facts can change interval coverage and p-value calibration. The dataset is fixed and the model is decoded deterministically, so the reported rates exactly describe the completed dataset under the recorded configuration. The design supports within-prompt behavioral comparisons under these specific manipulations. It cannot isolate pure recency from order-dependent discourse effects, or pure physical position from the placement of the spacer. Framing comparisons also vary wording and can vary length. There is no inference about model-internal beliefs, mechanisms, real-world truth, or generalization to other models, templates or decoding strategies.

## ZIP contents

The archive includes the complete trial schedule and raw generations, run manifest, token-placement audit, classified trials, review queue, conditional exclusions, pilot parser audit, condition and category rates, paired tests, threshold estimates, fact-level adoption patterns, and vector figures in PDF and SVG. Code and required source inputs are included for reproducibility.
