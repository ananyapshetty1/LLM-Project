"""Build the reviewed experiment and crossed controls without editing Part 1."""
import csv
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "no_contradiction"
BASELINE_SLOT = "This entry contains no additional information about the requested fact."
SPACER = "The page margin contains a simple pattern of circles and squares. The pattern repeats along the edge."
ORDERS = ("alternative_first", "alternative_last")
POSITIONS = ("near", "far")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_trials(root=ROOT):
    facts = read_csv(root / "dataset/synthetic_facts.csv")
    templates = json.loads((root / "prompts/prompt_templates.json").read_text())
    reviewed = read_csv(root / "results/prompts.csv")
    assert {f["fact_id"] for f in facts} == {f"F{i:03d}" for i in range(1, 101)}
    assert len(facts) == 100 and len(templates) == 5
    regenerated = []
    trials = []
    for fact in facts:
        for condition, template in templates.items():
            prompt = template.format(**fact)
            row = dict(fact_id=fact["fact_id"], condition=condition, prompt=prompt,
                       target_original=fact["original_answer"], target_new=fact["new_answer"])
            regenerated.append(row)
            assert row["target_original"].casefold() != row["target_new"].casefold()
            original = fact["original_fact"]
            parts = prompt.split("\n\n")
            assert parts[0] == original and len(parts) == (2 if condition == BASE else 3)
            question = parts[-1]
            evidence = BASELINE_SLOT if condition == BASE else parts[1]
            if condition == "explicit_correction":
                # Identify the corrected claim independently of its location in this prompt.
                evidence = ("Correction to the initial record about "
                            f"{fact['subject']} ({fact['property']}): "
                            f"{fact['contradictory_fact']}")
            for order, position in [("reviewed", "reviewed"), *itertools.product(ORDERS, POSITIONS)]:
                blocks = [original, evidence] if order == "alternative_last" else [evidence, original]
                if position == "near":
                    blocks.insert(0, SPACER)
                else:
                    blocks.append(SPACER)
                trial_prompt = prompt if order == "reviewed" else "\n\n".join([*blocks, question])
                trials.append(dict(row, prompt=trial_prompt, category=fact["category"],
                                   subject=fact["subject"], property=fact["property"],
                                   trial_id="/".join([row["fact_id"], condition, order, position]),
                                   order=order, position=position))
    if regenerated != reviewed:
        raise ValueError("Dataset and templates do not reproduce the reviewed 500 prompts.")
    if len({t["prompt"] for t in trials}) != len(trials):
        raise ValueError("Duplicate prompts in the trial schedule.")
    return trials
