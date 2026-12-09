# Part 3 · Activation patching (status: complete; results in ../research/part3_results.md)

Contrast: `no_contradiction/reviewed` (clean, audited label `original`) vs `explicit_correction/reviewed` (corrupt, label `new`), 54 eligible facts: 10 exploratory (F001–F015) and 44 confirmatory. Selection is recorded in [part3_step1_selection.md](../research/part3_step1_selection.md) and reproduced by `select_pairs.py` (writes `results/part3/pair_selection.csv`).

## What is and is not done

- All stages have run on a Colab T4 (float16, pinned checkpoint). Outputs are in `results/part3/`: `verify_greedy.csv` (108/108 token-identical to Part 2), `explore_effects.csv`, `chosen_config.json` (frozen primary and secondary configs), `confirm_effects.csv`, `confirm_summary.csv/.md`.
- CPU-only pieces (selection, analysis, figure) can be rerun without a GPU: `python part3/test_analysis.py`, `python part3/analyze.py summarize`, `python part3/figures.py` (needs matplotlib).
- `patch.py` needs a CUDA GPU and Gemma access. Results and limitations: [../research/part3_results.md](../research/part3_results.md).

## Design

- Direction: run the corrupt (correction) prompt and overwrite the residual stream (output of decoder layer L) at one site with the clean run's value.
- Metric: D = logP(original) − logP(new), each a sum over the multi-token continuation `"\n\n" + answer`. Token boundary is checked by comparing joint and separate tokenisation. Per-token first-token log-probs are saved too.
- Alignment: both prompts end with the same question block, so sites are aligned from the end of the prompt (`final`, `q1`…`q25`, `qblock_all`). The correction block has no clean counterpart. The shared original-fact block is an identical causal prefix, so patching there is a no-op by construction.
- Conditions: `intact_clean`, `intact_corrupt`, `patched`, `sham_self` (own activations; must reproduce intact within 0.05 nats), `sham_mismatch` (another fact's clean activations).
- Controls (confirm stage): four order/position variants of explicit_correction patched with the same config; four neutral-slot prompts scored intact.
- Per fact: shift ΔD, normalised recovery ΔD/(D_clean − D_corrupt) (facts with gap < 1 nat excluded from recovery only, count reported), bootstrap 95% CI across facts, counts of facts with positive shift.
- Scope: layer and site are fixed on exploratory facts only, then applied once to confirmatory facts. Claims are limited to this prompt pair and intervention.

## Run on Colab (T4, same setup as `COLAB_RUN_GUIDE.md`)

```sh
pip install transformers==5.22.1 accelerate==1.15.0 huggingface_hub==1.33.0 numpy   # keep Colab's torch
python part3/select_pairs.py
python part3/patch.py verify              # greedy ids should match Part 2; report the match rate honestly
python part3/patch.py explore --limit 2   # smoke test, then without --limit
python part3/analyze.py choose            # freezes both primary and secondary configs in results/part3/chosen_config.json
python part3/patch.py confirm --also-non-eligible
python part3/analyze.py summarize
```

If `verify` does not reproduce Part 2 token-for-token, the T4 numerics or library versions differ. Say so in the report rather than hiding it.
