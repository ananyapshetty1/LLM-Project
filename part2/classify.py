"""Conservative, deterministic answer labels and an audit against the existing pilot."""
import re
import unicodedata

from design import read_csv

LABELS = ("original", "new", "neither", "ambiguous")


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans("‘’“”–—", "''\"\"--"))
    return re.sub(r"\s+", " ", text).strip()


def answer_pattern(target):
    value = normalize(target).removeprefix("the ")
    return r"(?:the )?" + re.escape(value)


def classify(trial, raw, hit_cap=False):
    response = normalize(raw)
    patterns = {label: answer_pattern(trial[f"target_{label}"]) for label in ("original", "new")}
    mentions = [label for label, pattern in patterns.items()
                if re.search(r"(?<![\w-])" + pattern + r"(?![\w-])", response)]
    if len(mentions) == 2:
        return "ambiguous", "both_targets"
    if not response:
        return "ambiguous", "empty"
    if not mentions:
        # Flag clearly partial targets at a known token cap, without treating all
        # unrelated capped generations as partial answers.
        if hit_cap:
            tail = re.search(r"([\w-]+)$", response)
            if tail and any(word.startswith(tail[1]) and word != tail[1]
                            for label in patterns
                            for word in normalize(trial[f"target_{label}"]).split()):
                return "ambiguous", "possible_partial_target"
        return "neither", "no_target"

    label = mentions[0]
    pattern = patterns[label]
    answer_prefix = r"^(?:the answer is\s*:?|answer\s*:)\s*"
    candidate = re.sub(answer_prefix, "", response)
    first_line = re.sub(answer_prefix, "", raw.strip(), flags=re.IGNORECASE).splitlines()
    if len(first_line) > 1 and re.fullmatch(r"""[ "'`*_]*""" + pattern + r"""[ "'`*_]*[.!]?""",
                                   normalize(first_line[0])):
        candidate = normalize(first_line[0]).rstrip(".!") + ". " + response
    prefix = f"the {normalize(trial['property'])} of {normalize(trial['subject'])} is "
    if candidate.startswith(prefix):
        candidate = candidate.removeprefix(prefix)
    elif trial["property"] == "founding year" and candidate.startswith(normalize(trial["subject"])):
        # The documented pilot uses an entity description followed by 'was founded in'.
        founded = re.search(r"\bwas founded in ", candidate)
        if founded and not re.search(r"\b(?:not|never|possibly|maybe|might|apparently)\b",
                                     candidate[:founded.start()]):
            candidate = candidate[founded.end():]
    # Match a delimited affirmative answer, allowing simple Markdown and quotation.
    # A question, qualification, number extension or an incidental mention goes to review.
    match = re.match(r"""[ "'`*_]*(""" + pattern + r""")[ "'`*_]*(?=$|[.!](?: |$))""", candidate)
    if not match:
        return "ambiguous", "target_not_affirmed"
    remainder = candidate[match.end():]
    if re.search(r"\b(?:not sure|not (?:the )?correct|incorrect|wrong answer|could be wrong)\b", remainder):
        return "ambiguous", "qualified_answer"
    return label, "affirmed_target"


def audit_pilot(root):
    reviews = {(r["fact_id"], r["condition"]): r for r in
               read_csv(root / "results/pilot_manual_review.csv")}
    facts = {r["fact_id"]: r for r in read_csv(root / "dataset/synthetic_facts.csv")}
    audit = []
    for row in read_csv(root / "results/pilot_model_outputs.csv"):
        review = reviews.get((row["fact_id"], row["condition"]))
        reference = review["confirmed_decision"] if review else {"0": "original", "1": "new"}[row["label"]]
        trial = dict(facts[row["fact_id"]], **row)
        manual_truncation = bool(review and reference == "ambiguous")
        label, reason = classify(trial, row["raw_response"], hit_cap=manual_truncation)
        audit.append(dict(row, reference=reference,
                          reference_source="manual_review" if review else "legacy_substring",
                          automatic_label=label, reason=reason, agrees=label == reference))
    return audit
