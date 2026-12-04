"""Analyze complete paired trial grids and write auditable tabular results."""
import csv
import itertools
from collections import Counter

from classify import LABELS, classify
from design import BASE, ORDERS, POSITIONS, read_csv
from estimators import holm, paired, summarize
from inference import digest

METRICS = ("retention", "adoption", "revision", "baseline_retention")


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def label_rows(rows, review_path=None):
    reviews = {}
    if review_path:
        for review in read_csv(review_path):
            key = review["trial_id"]
            if key in reviews or review["review_label"] not in LABELS or not review["review_note"].strip():
                raise ValueError(f"Invalid manual review for {key}")
            reviews[key] = review
    labels = []
    for row in rows:
        label, reason = classify(row, row["raw_response"], row["hit_cap"])
        raw_hash = digest(row["raw_response"])
        review = reviews.pop(row["trial_id"], None)
        if review and review["response_sha256"] != raw_hash:
            raise ValueError(f"Stale manual review for {row['trial_id']}")
        labels.append(dict(row, automatic_label=label, classification_reason=reason,
                           response_sha256=raw_hash,
                           label=review["review_label"] if review else label,
                           review_note=review["review_note"] if review else ""))
    if reviews:
        raise ValueError(f"Unknown manual review IDs: {sorted(reviews)}")
    return labels


def outcome(label, metric):
    return label == ("original" if metric in ("retention", "baseline_retention") else "new")


def analyze(trials, rows, out, review_path=None):
    expected = {row["trial_id"]: row for row in trials}
    if len(rows) != len(expected) or {row["trial_id"] for row in rows} != expected.keys():
        raise ValueError("Analysis requires a complete paired grid with one response per trial.")
    for row in rows:
        if any(row[key] != value for key, value in expected[row["trial_id"]].items()):
            raise ValueError(f"Response design mismatch for {row['trial_id']}")
    labeled = label_rows(rows, review_path)
    index = {(r["condition"], r["order"], r["position"], r["fact_id"]): r for r in labeled}
    facts = sorted({r["fact_id"] for r in trials})
    conditions = list(dict.fromkeys(r["condition"] for r in trials))
    layouts = [("reviewed", "reviewed"), *itertools.product(ORDERS, POSITIONS)]
    strata = list(dict.fromkeys(r["category"] for r in trials))
    facts_by_category = {category: sorted({r["fact_id"] for r in trials if r["category"] == category})
                         for category in strata}

    def selected(condition, layout, ids, metric):
        if metric in ("revision", "baseline_retention"):
            ids = [fact for fact in ids if index[BASE, *layout, fact]["label"] == "original"]
        return [index[condition, *layout, fact]["label"] for fact in ids]

    rates = []
    thresholds = []
    for condition, layout in itertools.product(conditions, layouts):
        tags = dict(condition=condition, order=layout[0], position=layout[1])
        for category, ids in [("all", facts), *facts_by_category.items()]:
            counts = Counter(selected(condition, layout, ids, "adoption"))
            for metric in METRICS:
                if condition == BASE and metric in ("revision", "baseline_retention"):
                    continue
                labels = selected(condition, layout, ids, metric)
                estimate = summarize([outcome(label, metric) for label in labels])
                resolved = summarize([outcome(label, metric) for label in labels
                                      if label in ("original", "new")])
                unknown = labels.count("ambiguous")
                rates.append(dict(**tags, category=category, metric=metric, **estimate,
                                  ambiguous=unknown, neither=labels.count("neither"),
                                  excluded_baseline=len(ids) - len(labels),
                                  upper_if_all_ambiguous=(estimate["count"] + unknown) / len(labels)
                                  if labels else None,
                                  resolved_n=resolved["n"], resolved_rate=resolved["rate"],
                                  resolved_ci_low=resolved["ci_low"], resolved_ci_high=resolved["ci_high"],
                                  **{f"all_{label}": counts[label] for label in LABELS}))
                if category == "all" and metric == "revision":
                    for cutoff in (0.25, 0.50, 0.75):
                        low, high = estimate["ci_low"], estimate["ci_high"]
                        status = ("unestimable" if low is None else "above" if low > cutoff
                                  else "below" if high < cutoff else "inconclusive")
                        thresholds.append(dict(**tags, cutoff=cutoff, **estimate, status=status))

    patterns = []
    exclusions = []
    for layout in layouts:
        for fact in facts:
            baseline = index[BASE, *layout, fact]["label"]
            tags = dict(fact_id=fact, order=layout[0], position=layout[1], baseline_label=baseline)
            adopted = [c for c in conditions if c != BASE and index[c, *layout, fact]["label"] == "new"]
            ambiguous = [c for c in conditions if c != BASE and index[c, *layout, fact]["label"] == "ambiguous"]
            patterns.append(dict(**tags, eligible=baseline == "original", adoption_count=len(adopted),
                                 adopted_framings="|".join(adopted), ambiguous_framings="|".join(ambiguous)))
            if baseline != "original":
                exclusions.append(dict(**tags, excluded_from="revision|baseline_retention"))

    comparisons = []

    def compare(family, metric, lhs, rhs, ids=facts):
        lhs_rows = [index[*lhs, fact]["label"] for fact in ids]
        rhs_rows = [index[*rhs, fact]["label"] for fact in ids]
        record = (paired([outcome(x, metric) for x in lhs_rows], [outcome(x, metric) for x in rhs_rows])
                  if ids else dict(n=0, left_only=None, right_only=None, difference=None,
                                   ci_low=None, ci_high=None, p=None))
        comparisons.append(dict(family=family, metric=metric, left="/".join(lhs), right="/".join(rhs),
                                left_ambiguous=lhs_rows.count("ambiguous"),
                                right_ambiguous=rhs_rows.count("ambiguous"), **record))

    for lhs, rhs in itertools.combinations(conditions, 2):
        for metric in ("adoption", "retention"):
            compare("reviewed_framing", metric, (rhs, *layouts[0]), (lhs, *layouts[0]))
    reviewed_eligible = [fact for fact in facts
                         if index[BASE, *layouts[0], fact]["label"] == "original"]
    for lhs, rhs in itertools.combinations([c for c in conditions if c != BASE], 2):
        for metric in ("revision", "baseline_retention"):
            compare("reviewed_conditional", metric, (rhs, *layouts[0]), (lhs, *layouts[0]),
                    reviewed_eligible)
    for condition in conditions:
        for metric in ("adoption", "retention"):
            for position in POSITIONS:
                compare("recency", metric, (condition, ORDERS[1], position),
                        (condition, ORDERS[0], position))
            for order in ORDERS:
                compare("position", metric, (condition, order, "near"), (condition, order, "far"))
    for family in sorted({row["family"] for row in comparisons}):
        estimable = [row for row in comparisons if row["family"] == family and row["p"] is not None]
        holm(estimable)
    for row in comparisons:
        row.setdefault("p_holm", None)

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "classified_trials.csv", labeled)
    write_csv(out / "rates.csv", rates)
    write_csv(out / "paired_tests.csv", comparisons)
    write_csv(out / "revision_thresholds.csv", thresholds)
    write_csv(out / "fact_adoption_patterns.csv", patterns)
    write_csv(out / "conditional_exclusions.csv", exclusions,
              ["fact_id", "order", "position", "baseline_label", "excluded_from"])
    review_fields = ["trial_id", "response_sha256", "raw_response", "automatic_label",
                     "classification_reason", "review_label", "review_note"]
    queue = [{**{key: r[key] for key in review_fields[:-2]}, "review_label": "", "review_note": ""}
             for r in labeled if r["automatic_label"] in ("ambiguous", "neither")]
    write_csv(out / "review_queue.csv", queue, review_fields)
    return rates, comparisons, thresholds
