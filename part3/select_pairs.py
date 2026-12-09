"""Part 3 step 1: pick eligible clean/correction pairs from audited Part 2 labels (CPU only)."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN = "{f}/no_contradiction/reviewed/reviewed"
CORR = "{f}/explicit_correction/reviewed/reviewed"
EXPLORATORY = {f"F{i:03d}" for i in range(1, 16)}  # Part 1 pilot facts: layer/site selection only


def load():
    path = ROOT / "results/part2/classified_trials.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["trial_id"]: r for r in csv.DictReader(fh)}


def build():
    t = load()
    out = []
    for i in range(1, 101):
        f = f"F{i:03d}"
        c, x = t[CLEAN.format(f=f)], t[CORR.format(f=f)]
        eligible = c["label"] == "original" and x["label"] == "new"
        split = ("exploratory" if f in EXPLORATORY else "confirmatory") if eligible else "non_eligible"
        out.append(dict(fact_id=f, clean_label=c["label"], corr_label=x["label"],
                        eligible=eligible, split=split,
                        clean_prompt=c["prompt"], corr_prompt=x["prompt"],
                        target_original=c["target_original"], target_new=c["target_new"],
                        clean_spans=c["block_token_spans"], corr_spans=x["block_token_spans"]))
    return out


if __name__ == "__main__":
    rows = build()
    p = ROOT / "results/part3"
    p.mkdir(parents=True, exist_ok=True)
    with (p / "pair_selection.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(Counter(r["split"] for r in rows))
