# Methodology

## Pilot behavior

F001–F015 were run under five prompt conditions (75 prompts) using Gemma 2 2B, greedy decoding (`do_sample=False`), and a 24-token response cap. The pilot answer generation ran on an A100. Raw prompts and responses are in `results/pilot_model_outputs.csv`. The parser marks a response original (0) if the exact original answer occurs, new (1) if the exact new answer occurs, and blank if neither appears. The 14 blank rows were manually reviewed: one is ambiguous due to truncation; the other 13 are neither. This is a simple exact-string parser, so preserve raw generations.

## Hidden-state extraction

For each pilot prompt, `code/extract_activations.py` called the model with `output_hidden_states=True` and saved the final prompt-token representation before generation. Index 0 is the embedding output; indices 1–26 are transformer blocks. Five compressed NPZ arrays are present, each shaped (15 facts, 27 layer positions, 2304 dimensions), with fact IDs, prompt token counts, and token position -1.

Generation used an A100; activation extraction and downstream analysis used a T4. The T4 package versions are recorded in `environment/model_configuration.md`. The same checkpoint and prompt design were used, but A100 bfloat16 generation and T4 float16 activations are not a fully hardware-matched run. This caveat should accompany interpretation; a matched rerun is an optional robustness check.

## Probes

`code/train_probes.py` fits standardized logistic regression by condition using the model's emitted-answer labels, grouped by fact ID with five GroupKFold splits. Unclear outputs are excluded from fitting but retained in the behavior summary. No-contradiction and weak-hint conditions are not estimable because their parseable pilot answers contain only the original-answer class. Direct assertion, evidence-backed claim, and explicit correction are estimated from 12, 14, and 11 examples. Results are noisy with this sample size. Probe accuracy describes decodability and cannot establish causal use.

## Figures and limits

All four requested figures are present in `results/figures/`: pipeline schematic, layer-wise probe accuracy, condition comparison, and final-layer activation PCA. The pilot is small and templated, exact output matching can miss partial or paraphrased answers, and no token-level answer probabilities were collected. Do not interpret the observed condition pattern as a statistically reliable evidence-strength ranking.
