# Preliminary findings — 15-fact pilot

## Run details

F001–F015 were tested under five conditions (75 responses), using Gemma 2 2B, greedy decoding, and a 24-new-token limit. Pilot answers were generated on an A100. Activations, probes, and figures were generated on a T4 using PyTorch 2.14.1+cu130, Transformers 5.22.1, Hugging Face Hub 1.33.0, Accelerate 1.15.0, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, and Matplotlib 3.10.0. The mixed-hardware setup is recorded; hardware dtype differs between the two runs, so a matched rerun would be a useful robustness check.

## Exact-answer counts

| Condition | Original answer | New answer | Neither/unclear |
|---|---:|---:|---:|
| No contradiction | 13/15 | 0/15 | 2/15 |
| Weak hint | 11/15 | 0/15 | 4/15 |
| Direct assertion | 7/15 | 5/15 | 3/15 |
| Evidence-backed claim | 7/15 | 7/15 | 1/15 |
| Explicit correction | 3/15 | 8/15 | 4/15 |

Counts use exact answer-string matching, not inferential statistics. F004 and F008 missed the original answers in the no-contradiction control. The 14 unclear answers were reviewed: F003 weak-hint is ambiguous because it is cut off during the founding year; the other 13 are neither expected answer. See `results/pilot_manual_review.csv`.

Descriptively, no weak-hint output matched the new answer, while new-answer matches were 5/15 for direct assertion, 7/15 for evidence-backed claims, and 8/15 for explicit corrections. The pilot is too small to establish a reliable or statistically significant trend.

## Probe results

Grouped probes were estimable only for direct assertion, evidence-backed claim, and explicit correction. The other two conditions had only original-answer labels among parseable responses. Final-layer held-out accuracies were 0.90 (SD 0.22), 0.83 (SD 0.24), and 0.57 (SD 0.43), respectively; the explicit-correction majority baseline was 0.77. Each estimate uses only 11–14 samples and five fact-grouped folds, so uncertainty is high. These results measure decodability, not causal model use.

## Remaining research caveat

Response labels were generated on A100, while the saved hidden states were extracted on T4. The model checkpoint and prompt set match, but dtype/runtime differs. Preserve this caveat and consider a matched-hardware rerun if stronger claims rely on the probe comparison.
