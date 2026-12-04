# Part 3 handoff · Mechanistic analysis for Arya

Part 2 completed 2,500 Gemma 2 2B behavioral trials. Use [the Part 2 README](../part2/README.md) and [audited classifications](../results/part2/classified_trials.csv) for behavioral context. Keep ambiguous and neither cases visible when defining eligible subsets.

## Inputs

- Join [raw generations](../results/part2/raw_generations.jsonl), [trial schedule](../results/part2/trial_schedule.csv), and [classification corrections](../results/part2/adjudications.csv) by `trial_id`. Each ID encodes fact, framing, order and position.
- [Control token positions](../results/part2/control_token_positions.csv) provides block spans. Use the raw token spans and verify token alignment in the selected tokenizer before comparing activations at corresponding positions.
- [Part 1 pilot activations](../results/saved_activations/) cover 15 facts and 27 layer positions at the final prompt token. Part 1 generated pilot answers on A100 and extracted activations later on T4. Part 2 has no archived activations. Its [manifest](../results/part2/run_manifest.json) records the T4 run, exact checkpoint, dtype, tokenizer hash and decoding.
- [Part 1 probe results](../results/probe_results.csv) describe held-out decodability. They can guide exploratory layer selection. Use held-out facts for confirmatory intervention analyses.

## Suggested starting contrast

Select same-fact clean and comparison prompts with a clear behavioral switch, such as reviewed no-contradiction original versus reviewed explicit-correction alternative. Preserve the fact-level split and record selection criteria before fitting anything. Include order/position contrasts within a framing and the neutral-slot baseline as controls for prompt layout. Use matched hardware and checkpoint for new activation captures.

For activation patching, specify the source and destination prompts, layers, sites and token alignment. Measure original-versus-alternative log-probability change under intact, corrupted, patched and sham conditions. Document how multi-token answers are scored and check grounding at the answer token boundary. Keep per-fact effects with denominators and uncertainty. Report effects as evidence about the tested intervention and scope any causal claims to the prompt pair and intervention.
