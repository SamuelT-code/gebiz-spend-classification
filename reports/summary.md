# Can Singapore's government tenders be categorised automatically?

On 100 test tenders, the model categorised 79% on its own (95% interval 71% to 86%) and 76% of those answers agreed with the label (67% to 84%, 79 of 100 tenders). That missed the 90% target.

One person labelled the 400 tenders by hand, following a written guide.

After the freeze, 150 more automatic answers were labelled: 87% agreed (81% to 92%). Together with the test set that is 83% (78% to 88%, 229 tenders).

## What was built

A model trained on labelled tenders reads a tender description and picks one of the GeBIZ categories. When it is not sure enough, the tender goes to a review queue instead. The app sorts a CSV of tenders this way.

## What it compares with

SetFit scored higher than TF-IDF + logistic regression on the same tenders (+0.21 macro-F1, 95% interval +0.06 to +0.30).

| Model | Macro-F1 (95% interval) | Accuracy |
| --- | --- | --- |
| Always the largest category | 0.05 (0.03 to 0.06) | 23% |
| GeBIZ keyword rules | 0.18 (0.11 to 0.25) | 23% |
| TF-IDF + logistic regression | 0.47 (0.38 to 0.58) | 61% |
| Sentence embeddings + logistic regression | 0.62 (0.51 to 0.71) | 65% |
| SetFit (chosen) | 0.68 (0.57 to 0.76) | 67% |
| Qwen3-4B, no training | 0.58 (0.46 to 0.67) | 62% |

## What to keep in mind

- There are 400 labels in total, and 0 of the 100 test tenders were too unclear to categorise.
- The test set is small, so the intervals are wide.
- The data ends in March 2026 and is published once a year.
- Dollar totals are estimates, because many award amounts are unit prices.
