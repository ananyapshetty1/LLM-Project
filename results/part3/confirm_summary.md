# Part 3 confirmatory summary

Both configs were fixed on exploratory facts only. The primary follows the rule recorded before fitting. The secondary was added after viewing exploratory results. The confirmatory group is the 44 eligible facts outside F001-F015; the non-eligible group (46 facts with no clean-to-correction behavioral switch) is shown separately as a comparison.

## Primary: layer 22, site `q7`
**Confirmatory facts, clean -> correction patch:** n=44 facts; mean log-prob shift toward original 0.10 nats (95% bootstrap CI 0.07 to 0.14); 32/44 facts positive; normalised recovery 0.005 (0.003 to 0.007), n=44 (0 excluded for gap < 1.0 nats). Patched minus mismatched-fact sham: 0.09 (0.06 to 0.12). Max |self-sham| = 0.0160 nats.
**Non-eligible facts (comparison):** n=46 facts; mean log-prob shift toward original 0.13 nats (95% bootstrap CI 0.09 to 0.18); 37/46 facts positive; normalised recovery 0.004 (0.003 to 0.006), n=46 (0 excluded for gap < 1.0 nats). Patched minus mismatched-fact sham: 0.08 (0.05 to 0.11). Max |self-sham| = 0.0175 nats.

Same config applied to order/position variants of the correction prompt (confirmatory facts):
- explicit_correction/alternative_first/far: mean shift 0.05 nats (0.03 to 0.08), 31/44 positive, recovery 0.003
- explicit_correction/alternative_first/near: mean shift 0.01 nats (-0.00 to 0.03), 29/44 positive, recovery 0.000
- explicit_correction/alternative_last/far: mean shift 0.10 nats (0.07 to 0.14), 35/44 positive, recovery 0.005
- explicit_correction/alternative_last/near: mean shift 0.08 nats (0.05 to 0.11), 36/44 positive, recovery 0.004

## Secondary: layer 23, site `qblock_all`
**Confirmatory facts, clean -> correction patch:** n=44 facts; mean log-prob shift toward original 0.56 nats (95% bootstrap CI 0.41 to 0.70); 39/44 facts positive; normalised recovery 0.030 (0.023 to 0.037), n=44 (0 excluded for gap < 1.0 nats). Patched minus mismatched-fact sham: 0.41 (0.29 to 0.53). Max |self-sham| = 0.0160 nats.
**Non-eligible facts (comparison):** n=46 facts; mean log-prob shift toward original 0.55 nats (95% bootstrap CI 0.40 to 0.70); 40/46 facts positive; normalised recovery 0.019 (0.014 to 0.024), n=46 (0 excluded for gap < 1.0 nats). Patched minus mismatched-fact sham: 0.29 (0.21 to 0.37). Max |self-sham| = 0.0171 nats.

Same config applied to order/position variants of the correction prompt (confirmatory facts):
- explicit_correction/alternative_first/far: mean shift 0.26 nats (0.19 to 0.34), 37/44 positive, recovery 0.012
- explicit_correction/alternative_first/near: mean shift 0.22 nats (0.16 to 0.29), 38/44 positive, recovery 0.011
- explicit_correction/alternative_last/far: mean shift 0.46 nats (0.33 to 0.60), 41/44 positive, recovery 0.024
- explicit_correction/alternative_last/near: mean shift 0.48 nats (0.35 to 0.61), 39/44 positive, recovery 0.025

Confirmatory facts whose correction-prompt D < 0 (score agrees with the behavioral label `new`): 33/44.
Token-boundary check failures (confirmatory): 0 of 220 rows.
Neutral-slot intact D (confirmatory, n=176 prompts): mean 16.14.

See confirm_summary.csv for all cells. Effects are scoped to this prompt pair, layer and site.