# Beyond Answer Changes: Belief Revision and Activation Patching in Gemma 2 2B

When a prompt contradicts a fact it already stated, does a language model change its answer because of the evidence, or because of where the claims sit in the prompt? And can we see where that choice is made inside the model? We test this on Gemma 2 2B with fictional facts, so no prior knowledge competes with the context.

## Dataset

`dataset/synthetic_facts.csv` has 100 invented facts across five categories (geography, history, organizations, people and inventions, science). Each fact has an original claim and a conflicting claim with a different answer. Each fact is asked under five framings (`prompts/prompt_templates.json`):

1. No contradiction
2. Weak hint (the conflicting claim as an uncertain possibility)
3. Direct assertion
4. Registry claim (attributed to a fictional authoritative source)
5. Explicit correction

The framings are not assumed to form an evidence-strength scale.

## How we did it

1. **Behavior.** We ran 2,500 greedy-decoded trials (24 new tokens): the 500 reviewed prompts plus 2,000 controls that vary claim order and the placement of a neutral sentence. Answers are labeled original, alternative, neither or ambiguous, and compared with Wilson intervals and paired McNemar tests with Holm correction (`part2/`).
2. **Probing.** We saved the final-token hidden states (27 layer positions) and trained logistic-regression probes with fact-held-out folds, against category and character baselines (`code/`).
3. **Activation patching.** For facts where the model keeps the original answer without contradiction but adopts the alternative under an explicit correction (54 of 100), we copied clean-prompt activations into the corrected prompt at aligned token positions and measured the change in log-probability of the original versus the alternative answer. Layer and site were chosen on 10 exploratory facts and applied once to the other 44, with self-patch and mismatched-fact controls (`part3/`).

## Key results

- With the original claim first, explicit corrections are adopted in 56 of 100 prompts and weak hints in 2. Putting the alternative first raises weak-hint adoption to 67 in the near layout, so framing and order are entangled.
- The answer class is decodable from activations, but a category-only baseline explains much of it.
- Patching the question and final tokens recovers about 0.5% to 3% of the 16-nat log-probability gap and rarely changes the generated answer.

Results are descriptive, from one 2B model on templated facts. Details and limitations are in `part2/README.md`, `part3/README.md` and `research/`.

## Layout

`dataset/` facts · `prompts/` templates · `code/` pilot and probe scripts · `part2/` behavioral study · `part3/` patching · `results/` outputs · `research/` methods and findings · `environment/` versions

Gemma is gated: authenticate to Hugging Face with an account that accepted Google's terms. See `COLAB_RUN_GUIDE.md` for GPU runs.
