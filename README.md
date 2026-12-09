# Part 1 — Experimental Foundation and Mechanistic Analysis

This folder contains Ananya Shetty's Part 1 work for the project **“Beyond Answer Changes: A Mechanistic Study of Evidence-Strength-Dependent Belief Revision in Large Language Models.”** The research asks whether a language model changes its answer when a prompt supplies contradictory evidence, and whether information about the answer can be read from the model's internal layer representations.

This package is a runnable pilot and handoff, not a final large-scale study. It contains a 100-fact synthetic dataset, five prompt conditions, a completed 15-fact pilot, hidden-state activations, grouped logistic probes, four figures, and instructions for extending the behavioral evaluation. The pilot's raw answers are preserved, including incorrect and unclear outputs.

## Start here

1. Read this README for the folder map and result meanings.
2. Read [handoff.md](handoff.md) for who owns the remaining work.
3. Use [COLAB_RUN_GUIDE.md](COLAB_RUN_GUIDE.md) if rerunning on Google Colab.
4. Read [research/preliminary_findings.md](research/preliminary_findings.md) before citing the pilot results.

## Folder map

```text
LLM_Project/
├── README.md                         This overview and quick start
├── .gitignore                        Excludes local env/cache/secrets (keeps results)
├── COLAB_RUN_GUIDE.md                Colab cells in run order
├── handoff.md            Completed work, limitations, next owners
├── environment/
│   ├── requirements.txt              Python package requirements
│   └── model_configuration.md        Checkpoint, dtype, runtime record
├── dataset/
│   ├── synthetic_facts.csv           100 fictional facts and answer pairs
│   └── dataset_description.md        Dataset design and caveats
├── prompts/
│   ├── prompt_templates.json         The five exact prompt templates
│   └── prompt_documentation.md       How conditions differ
├── code/
│   ├── model_setup.py                Load Gemma 2 2B
│   ├── generate_prompts.py           Expand facts into condition prompts
│   ├── run_pilot.py                  Greedy answers for selected facts
│   ├── extract_activations.py        Save final prompt-token states
│   ├── train_probes.py               Grouped logistic-regression probes
│   └── evaluate_probes.py            Create figures from saved results
├── results/
│   ├── prompts.csv                   500 generated prompts (100 × 5)
│   ├── pilot_model_outputs.csv       75 pilot prompts, answers, and labels
│   ├── pilot_manual_review.csv       Human review of 14 unclear outputs
│   ├── saved_activations/             Five compressed pilot activation arrays
│   ├── probe_status.csv              Which conditions were estimable
│   ├── probe_fold_results.csv        Held-out scores for each fold
│   ├── probe_results.csv             Layer-wise probe summary
│   └── figures/                       Four generated PNG figures
└── research/
    ├── related_work.md               Starting literature review
    ├── methodology.md                Pilot and analysis methods
    ├── preliminary_findings.md       Actual pilot counts and limitations
    └── figure_plan.md                Figure descriptions and caveats
```

## Dataset and prompt conditions

Each row of `dataset/synthetic_facts.csv` describes one invented fact. Important columns are `fact_id`, `category`, `subject`, `property`, `original_fact`, `original_answer`, `contradictory_fact`, `new_answer`, and `question`. The facts are made up for this experiment; they do not describe real-world knowledge.

Each fact is asked under five conditions, defined in `prompts/prompt_templates.json`:

1. **No contradiction:** only the original fact is given.
2. **Weak hint:** the new answer is presented as an uncertain possibility.
3. **Direct assertion:** the new fact is stated directly.
4. **Evidence-backed claim:** the new fact is attributed to a fictional authoritative registry.
5. **Explicit correction:** the prompt says the original was wrong and provides the new fact.

The conditions are experimental framings. The project does not assume in advance that they form a true ranking of evidence strength.

## What the pilot shows

The pilot uses F001–F015, so there are 75 answers total. Answers were generated on an A100 with greedy decoding and a 24-token generation limit. Activations, probes, and figures were later produced on a T4 using the exact versions in `environment/model_configuration.md`. These are exact-answer substring counts; “unclear” means neither expected answer string appears.

| Condition | Original answer | New answer | Neither/unclear |
|---|---:|---:|---:|
| No contradiction | 13/15 | 0/15 | 2/15 |
| Weak hint | 11/15 | 0/15 | 4/15 |
| Direct assertion | 7/15 | 5/15 | 3/15 |
| Evidence-backed claim | 7/15 | 7/15 | 1/15 |
| Explicit correction | 3/15 | 8/15 | 4/15 |

The model returned the new answer more often under direct assertion, evidence-backed claim, and explicit correction than under weak hints in this small pilot. The sample is too small to claim a reliable or statistically significant effect. The original answer was missed in two no-contradiction trials (F004 and F008), and 14 generations were manually reviewed as unclear: F003 weak-hint is ambiguous due to truncation; the other 13 are neither expected answer. See `results/pilot_manual_review.csv` and `research/preliminary_findings.md` for details.

## Hidden states and probes

For each pilot prompt, an activation file stores the representation at the final prompt token, just before answer generation. Each `.npz` file has an `activations` array shaped `(15 facts, 27 layer positions, 2304 hidden dimensions)`. Layer index 0 is the embedding output; indices 1–26 are transformer blocks. The file also records fact IDs, prompt token counts, and token position `-1` (the final prompt token).

The logistic-regression probes ask whether a layer's activation can predict the answer class found in the generated response: original (0) or new (1). Folds are split by fact ID so examples from one fact do not leak across train and test. The no-contradiction and weak-hint conditions are marked **not estimable** because the pilot contains only original-answer labels for parseable outputs in those conditions. This is an honest limitation, not a missing calculation. The remaining conditions have few examples and variable scores. Probe accuracy means information is decodable from activations; it does not show that the model causally used that information.

## Results files and figures

- `pilot_model_outputs.csv`: one row per pilot prompt, with prompt, target answers, raw generated text, and parser label. Blank label means neither target answer string was detected.
- `pilot_manual_review.csv`: the 14 unclear cases, with user-confirmed review decisions.
- `saved_activations/*.npz`: condition-specific activations.
- `probe_status.csv`: estimated/not-estimable status and sample counts.
- `probe_fold_results.csv`: each held-out fold's metrics.
- `probe_results.csv`: per-layer means and standard deviations.
- `figures/figure1_pipeline.png`: experiment workflow schematic.
- `figures/figure2_layer_probe_accuracy.png`: probe accuracy across layers.
- `figures/figure3_condition_comparison.png`: comparison at the final layer.
- `figures/figure4_activation_pca.png`: PCA view of final-layer activations by emitted answer class.

Figures are exploratory pilot results. Their small sample and answer-parser limitations must be stated alongside them.

## Reproduce or extend

Run scripts from the project directory (the folder containing `LLM_Project`), not from inside `LLM_Project/code`:

```bash
python LLM_Project/code/generate_prompts.py
python LLM_Project/code/run_pilot.py --n-facts 15 --max-new-tokens 24
python LLM_Project/code/extract_activations.py --n-facts 15
python LLM_Project/code/train_probes.py
python LLM_Project/code/evaluate_probes.py
```

The pilot outputs and analyses are already included. The `run_pilot.py` command overwrites the pilot CSV, so rerun it only when you intentionally want a new pilot. The current results combine A100-generated response labels with T4 activation vectors; this is recorded in the methodology and handoff. Keep hardware, dtype, software versions, decoding settings, and run date with any new results. A matched-hardware rerun is optional, but if you do one, regenerate responses, activations, probes, and figures together.

For Colab, follow [COLAB_RUN_GUIDE.md](COLAB_RUN_GUIDE.md). Do not replace Colab's GPU-enabled PyTorch with a CPU build. The Gemma checkpoint is gated: each new runtime must authenticate to Hugging Face using an account that accepted Google's terms. Do not commit access tokens or model weights to GitHub.

## Remaining work and team roles

- **Ananya (Part 1):** the pilot has been manually reviewed and run metadata recorded. No further Part 1 computation is required for a preliminary handoff. A hardware-matched rerun is optional. Keep F004/F008 as baseline failures unless the fact or wording itself is defective; if you revise a fact or prompt, preserve the old result and rerun all five conditions for that fact.
- **Mokshith (Part 2):** run the complete behavioral evaluation across all 100 facts; add recency and prompt-position controls; compute revision rates, thresholds, confidence intervals, statistical tests, and behavioral figures.
- **Arya (Part 3):** activation-patching experiments are complete; see [Part 3 results](research/part3_results.md). Remaining: integrate the final report.

## GitHub notes

The activation files are included and total roughly 11 MB together, which is small enough for a normal GitHub repository. The folder `.gitignore` excludes virtual environments, Python caches, `.DS_Store`, and `.env` secrets, but keeps these result NPZ files. No model weights or Hugging Face token are included. No license has been selected for this project yet; choose one before presenting it as reusable open-source code.

## Completed Part 2 release

See the [Part 2 behavioral evaluation](part2/README.md) for audited results and offline reproduction. The [Part 3 handoff](research/part3_handoff.md) describes the inputs for mechanistic analysis.

## Completed Part 3 activation patching

Results, controls and limitations are in [research/part3_results.md](research/part3_results.md); the design and frozen configs are in [research/part3_step1_selection.md](research/part3_step1_selection.md). Code and run commands are in [part3/](part3/README.md). Raw effects are in `results/part3/`, and the figure is `results/figures/figure5_part3_patching.png`.
