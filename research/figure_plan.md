# Figure definitions

`code/evaluate_probes.py` generates figures from the actual pilot output, activation NPZ files, and grouped probe result CSVs.

1. **Experimental pipeline** (`figure1_pipeline.png`): facts → prompt conditions → Gemma responses → final prompt-token activations → grouped probes and behavior checks. This is a method schematic, not a result.
2. **Layer-wise probe accuracy** (`figure2_layer_probe_accuracy.png`): held-out accuracy at embedding output and each transformer block, with fold standard-deviation bands and a separate line per estimable evidence condition.
3. **Condition comparison** (`figure3_condition_comparison.png`): final-layer held-out accuracy by estimable condition, with fold standard deviation and the balanced 0.5 reference line.
4. **Representation analysis** (`figure4_activation_pca.png`): PCA of final-layer activation vectors colored by emitted answer class and marked by condition.

Interpretation caveats: the pilot has 15 facts, answer labels are exact substring matches, and PCA/probe separation is correlational. Conditions with only one emitted answer class have no within-condition answer-class probe and are omitted/marked not estimable; this is a valid outcome, not a missing result. Do not interpret any plot as causal evidence.
