# Patching follow-up: generated answers and sentence scoring

## confirmatory facts

| Config | Condition | Restored original | Text changed |
|---|---|---|---|
| none | intact_corrupt | 0/44 | 0/44 |
| primary | patched | 1/44 | 1/44 |
| primary | sham_mismatch | 1/44 | 3/44 |
| primary | sham_self | 0/44 | 0/44 |
| secondary | patched | 5/44 | 6/44 |
| secondary | sham_mismatch | 3/44 | 23/44 |
| secondary | sham_self | 0/44 | 0/44 |

Score flips (D < 0 on the intact prompt, D > 0 under the intervention) and how many of those also generated the original answer:

| Config | Condition | Bare: flips | Bare: also restored | Sentence: flips | Sentence: also restored |
|---|---|---|---|---|---|
| primary | patched | 1/33 | 0 | 0/44 | 0 |
| primary | sham_mismatch | 0/33 | 0 | 0/44 | 0 |
| primary | sham_self | 0/33 | 0 | 0/44 | 0 |
| secondary | patched | 15/33 | 2 | 3/44 | 3 |
| secondary | sham_mismatch | 2/33 | 1 | 1/44 | 1 |
| secondary | sham_self | 0/33 | 0 | 0/44 | 0 |

Intact correction prompt, sign of D matches the generated answer: bare 33/44, sentence 44/44.

Sentence scoring was added after seeing the bare-answer disagreements, so report it as post hoc.