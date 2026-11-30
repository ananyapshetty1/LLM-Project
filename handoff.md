# Handoff to Mokshith — Part 2

## Part 1 status

Part 1's pilot and analysis pipeline are assembled in this folder. It contains 100 synthetic facts, five prompt conditions, 500 generated prompts, 75 pilot responses (15 facts × five conditions), five activation arrays, grouped probe outputs, and four figures. Each activation array is shaped (15 facts, 27 layer positions, 2304 dimensions). Index 0 is the embedding output and indices 1–26 are transformer blocks; activations were read from the final prompt token before answer generation.

The pilot answers were generated on an A100 with Gemma 2 2B, greedy decoding, and a 24-token limit. The saved activations, probes, and figures were run later on a T4. The T4 analysis stack was PyTorch 2.14.1+cu130, Transformers 5.22.1, Hugging Face Hub 1.33.0, Accelerate 1.15.0, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, and Matplotlib 3.10.0. See `environment/model_configuration.md`. This mixed-hardware provenance is intentional and documented; a matched hardware rerun is an optional robustness check.

## Pilot behavior summary

Counts are based on exact answer-string matching. “Neither/unclear” means neither expected answer string appeared.

| Condition | Original match | New-answer match | Neither/unclear |
|---|---:|---:|---:|
| No contradiction | 13/15 | 0/15 | 2/15 |
| Weak hint | 11/15 | 0/15 | 4/15 |
| Direct assertion | 7/15 | 5/15 | 3/15 |
| Evidence-backed claim | 7/15 | 7/15 | 1/15 |
| Explicit correction | 3/15 | 8/15 | 4/15 |

These are descriptive results from a small pilot, not statistical conclusions. F004 and F008 missed the original answer in the no-contradiction condition. Ananya manually reviewed all 14 unclear responses: F003 weak-hint is ambiguous due to truncation; the other 13 are neither. The confirmed decisions are in `results/pilot_manual_review.csv`. Keep F004/F008 in the record as baseline failures unless the item itself has a factual or wording defect. If an item or prompt is revised, preserve the original and rerun all five conditions for that fact.

## Probe and figure results

The answer-class probe was estimable for direct assertion, evidence-backed claim, and explicit correction. No-contradiction and weak-hint had only original-answer labels among parseable pilot outputs, so they are marked not estimable rather than assigned a score. At layer 26, mean held-out accuracy was 0.90 (SD 0.22), 0.83 (SD 0.24), and 0.57 (SD 0.43), respectively. Each condition has only 11–14 labeled examples and five fact-grouped folds; uncertainty is high. For explicit corrections, the majority baseline was 0.77, higher than the probe's 0.57. Probes indicate decodability, not causal use.

All four figures are in `results/figures/`: experimental pipeline, layer-wise probe accuracy, final-layer condition comparison, and activation PCA. These figures are exploratory pilot outputs.

## Ananya's closeout

The manual review and run metadata are complete. No additional Part 1 computation is required for a preliminary handoff. Ananya may send the complete `LLM_Project/` folder, including `results/saved_activations/*.npz`, to Mokshith now. The pilot answers (A100) and activations (T4) are clearly documented. A hardware-matched rerun is optional; if performed, preserve this run as the original pilot, rerun responses and activations in the same new runtime, then regenerate probes and figures.

## Mokshith — Part 2

Run the full behavioral evaluation over all 100 facts using the reviewed prompt setup. Add recency and prompt-position controls; calculate revision rates, thresholds, confidence intervals, statistical comparisons, and behavioral graphs. Preserve raw outputs and exclusions, validate answer parsing, record run settings, and do not assume the five evidence framings have an objective strength order.

## Arya — Part 3

Use the pilot activations for activation-patching or other causal-intervention experiments and coordinate final report integration. The Part 1 probes are correlational and do not replace causal tests.

## Reproduction

Run commands from the project directory (the folder containing `LLM_Project`):

```bash
python LLM_Project/code/generate_prompts.py
python LLM_Project/code/run_pilot.py --n-facts 15 --max-new-tokens 24
python LLM_Project/code/extract_activations.py --n-facts 15
python LLM_Project/code/train_probes.py
python LLM_Project/code/evaluate_probes.py
```

Existing outputs are included. `run_pilot.py` overwrites the pilot CSV if rerun. For Colab setup and Drive backup instructions, see `COLAB_RUN_GUIDE.md`. Gemma access is gated; authenticate in each new runtime using an account that accepted Google's terms.
