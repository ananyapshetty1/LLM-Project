# Classification and statistical checks

All 2,500 trial IDs matched the schedule and raw generations. Response digests and target mentions were checked against the saved text. An AI-assisted review corrected eight ambiguous labels with clear affirmative answers, four to original and four to alternative. The [correction log](adjudications.csv) gives the reasons. Mokshith reviewed the final results and classifications. The review was unblinded.

Tables and figures were rebuilt from the original generations. Wilson intervals, exact McNemar p-values, and Holm adjustments were cross-checked using SciPy and statsmodels. The reviewed adoption and revision rates were unchanged after corrections. Two near-layout order contrasts for retention crossed the adjusted 0.05 cutoff. The review queue preserves automatic flags, and the run manifest records the original inference run.
