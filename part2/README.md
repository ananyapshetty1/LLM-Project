# Part 2 · Behavioral evaluation

This release contains 2,500 completed trials on Gemma 2 2B. The first 500 trials use all 100 fictional facts and the five reviewed Part 1 framings. The 2,000 supplemental trials cross those framings with claim order and claim distance from the question. The Colab checkpoint fix resolves the Hugging Face commit before loading and passes the same commit to the tokenizer and model. The run used commit `c5ebcd40d208330abc697524c919956e692655cf`, a Tesla T4, float16, and greedy decoding.

## Audited findings

- The original answer was retained on 81/100 reviewed no-contradiction prompts.
- Reviewed adoption was 2/100 for weak hints, 29/100 for direct assertions, 40/100 for fictional registry claims, and 56/100 for explicit corrections.
- Among the 81 facts with an original response at baseline, revision counts were 2, 25, 28 and 54, respectively. Explicit correction crossed the operational 50% cutoff (66.7%, pointwise 95% Wilson interval 55.9–76.0%).
- Order and placement effects varied by framing. For example, in the near layout, placing the alternative last was associated with 62 percentage points less adoption for weak hints. In a no-contradiction placebo contrast, swapping the neutral slot also changed original retention by 28 percentage points. These contrasts describe the specific prompt manipulations.

The classifier matched normalized target answers and flagged unresolved responses. Review changed eight ambiguous labels, four to original and four to alternative. Mokshith reviewed the final classifications and results. The final counts were 1,055 original, 822 alternative, 594 neither and 29 ambiguous. All generations reached the 24-token cap. The shared templates and deterministic decoding limit the interpretation of intervals and paired tests. The study measures emitted answers under specific prompts. A validated evidence-strength scale and a causal account of model behavior remain open.

## Files and reproduction

The [audited release](../results/part2/) contains the raw JSONL and run manifest, trial and token-position records, classifications and adjudications, rate and paired-test tables, threshold estimates, and PDF/SVG figures. The [audit note](../results/part2/VALIDATION.md) documents the review. [Methods](METHODS.md) defines outcomes, uncertainty and test families. [Part 3 handoff](../research/part3_handoff.md) identifies the mechanistic inputs.

From the repository root, reproduce the tables and figures on CPU with Python 3.11 or newer:

```sh
python -m pip install reportlab==4.4.9
python -m unittest discover -s part2 -p 'test_*.py' -v
python part2/reproduce.py --out /tmp/part2-reproduction
```

The verifier checks the inference source and schedule hashes, all audited CSV contents, and the three SVG figures. It allows an absolute tolerance of `1e-12` for interval bounds to accommodate floating-point rounding. The audited inputs and outputs are preserved in the repository, including the original run manifest and its provenance. The rebuild ZIP has a new export timestamp.

For a separate inference replication, install `part2/requirements.txt` alongside CUDA-enabled PyTorch, authenticate with a Hugging Face account that has accepted the Gemma terms, and run `python part2/run.py --state /external/checkpoints --out /external/results`. The CUDA runner resolves the then-current model revision. Compare it with the archived commit before treating a replication as checkpoint-matched.
