# Can Singapore's government tenders be categorised automatically?

Of the 2,920 tenders awarded after the ones it learned from, the second version sorts 90% on its own, and about 89.9% of those answers agree with the label (95% interval 85% to 94%). That is just short of the 90% target. It is an open-weights LLM that reads the labelling guide and the labelled tenders before it answers. The first version, a small model trained on the same labels, sorted 81% with about 83% right.

One person labelled the 400 tenders by hand, following a written guide.

## What was built

A model reads a tender description and picks one of the GeBIZ categories. When it is not sure enough, the tender goes to a review queue instead. The app sorts a CSV of tenders this way.

## How the versions compare

|  | First version | Small model, for the app | Second version |
| --- | --- | --- | --- |
| Model | SetFit | The same encoder with a classification head | Qwen3-14B, not trained further |
| Learned from | 299 labelled tenders | Those and the LLM's answers to 2,000 older ones | The labelling guide and those 299 tenders, all in its prompt |
| Sorted on its own | 81% | 42% | 90% |
| Right, of those | 83% (79% to 88%) | 89.7% (84% to 95%) | 89.9% (85% to 94%) |
| Right, if it sorted everything | 74% (68% to 79%) | 83% (77% to 88%) | 85% (79% to 89%) |
| Macro-F1 on the test tenders | 0.68 (0.57 to 0.76) | 0.80 (0.71 to 0.88) | 0.81 (0.71 to 0.89) |

The LLM needs a GPU. The small model learned from its answers and runs on a normal computer, so that is the one in the app. Macro-F1 averages the scores of the categories, so a rare one counts as much as a common one. The ranges in brackets are 95% intervals.

These numbers come from 250 labelled tenders. The 100 test tenders are among them, used here for the second time. The other 150 had been sorted automatically by the first version, which makes them easier than average, so each tender is weighted by how many it stands for. The labelling guide was finished with the test tenders at hand, and that may flatter the LLM. On the 150, drawn after that, the LLM was right 135 times, the small model 133 times and the first version 131 times.

Of the LLM's automatic answers on these tenders, 19 were wrong. The most common mix-ups were Construction taken for Facilities Management (4) and Administration & Training taken for Services (3).

## The first version

On 100 test tenders, the model categorised 79% on its own (95% interval 71% to 86%) and 76% of those answers agreed with the label (67% to 84%, 79 of 100 tenders). That missed the 90% target.

After the model was frozen, 150 more of its automatic answers were labelled: 87% agreed (81% to 92%). Together with the test set that is 83% (78% to 88%, 229 tenders).

The likely reason for the miss is the threshold, which came from models trained on fewer tenders. With every year added the model grew surer of itself, and its accuracy did not keep up. Its average confidence was 0.70, 0.81 and 0.87 in the validation years and 0.90 on the test tenders. Its accuracy was 66%, 78% and 75%, then 67%.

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

- There are 400 labels from before the first test, and 0 of the 100 test tenders were too unclear to categorise.
- Few newer tenders are labelled, so the intervals are wide.
- The data ends in March 2026 and is published once a year.
- Dollar totals are estimates, because many award amounts are unit prices.
