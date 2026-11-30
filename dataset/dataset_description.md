# Synthetic dataset

100 deterministic, fictional records across five categories. Each row has a unique ID, category, subject, property, original assertion and answer, contradictory assertion and answer, and a fixed question. Values are generated with unique numeric suffixes to limit collisions. All facts are newly constructed; no real-world truth is intended. Review generated wording and uniqueness before an experiment. The pilot subset is F001–F015.

The dataset has one answer pair per fact and therefore supports paired-condition comparisons. The labels describe which supplied answer the model emits, not an internal belief. The current 100 rows are suitable for pipeline development; meaningful statistical generalization requires more diverse templates and independent fact generation.
