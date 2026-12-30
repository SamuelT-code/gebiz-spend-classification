# GeBIZ Spend Classification

GeBIZ is where Singapore's public agencies post their tenders. How many of those can a model sort into spending categories on its own, and how many still need a person? This project tests that for an analyst who wants at least 90% of the automatic answers to be right. The public data has no category per tender, so 400 tenders were labelled for this project, following a [written guide](docs/labelling_guide.md).

**[Open the app](https://gebiz-spend-classification.streamlit.app/)**. It goes to sleep after 12 hours without visitors, so you may have to click once to wake it up.

## Results

<!-- results:start -->
Of the 2,920 tenders awarded after the ones it learned from, the second version sorts 90% on its own, and about 89.9% of those answers agree with the label (95% interval 85% to 94%). That is just short of the 90% target. It is an open-weights LLM that reads the labelling guide and the labelled tenders before it answers. The first version, a small model trained on the same labels, sorted 81% with about 83% right.

![Share of the automatic answers that is right, against the share of tenders sorted automatically](reports/figures/versions.png)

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

One person labelled the 400 tenders by hand, following a written guide.

### First version

On 100 test tenders, the model categorised 79% on its own (95% interval 71% to 86%) and 76% of those answers agreed with the label (67% to 84%, 79 of 100 tenders). That missed the 90% target.

After the model was frozen, 150 more of its automatic answers were labelled: 87% agreed (81% to 92%). Together with the test set that is 83% (78% to 88%, 229 tenders).

The likely reason for the miss is the threshold, which came from models trained on fewer tenders. With every year added the model grew surer of itself, and its accuracy did not keep up. Its average confidence was 0.70, 0.81 and 0.87 in the validation years and 0.90 on the test tenders. Its accuracy was 66%, 78% and 75%, then 67%.

| Model | Macro-F1 (95% interval) | Accuracy |
| --- | --- | --- |
| Always the largest category | 0.05 (0.03 to 0.06) | 23% |
| GeBIZ keyword rules | 0.18 (0.11 to 0.25) | 23% |
| TF-IDF + logistic regression | 0.47 (0.38 to 0.58) | 61% |
| Sentence embeddings + logistic regression | 0.62 (0.51 to 0.71) | 65% |
| SetFit (chosen) | 0.68 (0.57 to 0.76) | 67% |
| Qwen3-4B, no training | 0.58 (0.46 to 0.67) | 62% |

SetFit scored higher than TF-IDF + logistic regression on the same tenders (+0.21 macro-F1, 95% interval +0.06 to +0.30).

SetFit went from 0.69 with 200 labelled tenders to 0.71 with 299; TF-IDF + logistic regression went from 0.42 with 200 labelled tenders to 0.47 with 299 (macro-F1, mean of three seeds).

[One-page summary](reports/summary.md) | Cross-validation of the [first](reports/cv.md) and [second](reports/second/cv.md) version | [Tenders per category](reports/spend_summary.md)
<!-- results:end -->

## The app

![The app: a river of 40 tenders splits into 16 sorted automatically and 24 for a person](docs/app.png)

The app opens with 40 example tenders, drawn as boats on a river that splits in two. One arm is what the model sorts on its own, the other is what a person has to check. A slider sets how sure the model has to be. Move it and the boats change arms, and the text below shows what that does to the share of right answers.

The list for a person starts with the least certain tender and gives the model's first and second guess. Tick a row that is right or pick another category, then download everything as a CSV. The other two pages show what each agency tenders for, by number and by value, and how often the models are right.

The example works in a fresh clone. Sorting a CSV of your own needs the small model, which is too large for this repo, and the packages in `requirements-models.txt`.

## How it works

1. The 400 tenders were drawn at random, 80 per financial year. The newest quarter, awarded from 22 January 2025, is the test set. That date was committed before the first label.
2. Models and settings were picked by cross-validation on the older tenders. Each year is predicted by a model that has only seen the years before it.
3. A tender is sorted automatically when the model's highest probability reaches a threshold, the lowest one that kept at least 90% of the validation answers right (with a safety margin in the second version). Everything below it goes to a person.
4. The LLM gets the category list, the labelling guide and the labelled tenders in its prompt. The probability of each category is read off the first token of its answer, which gives the confidence that a review queue needs.
5. The [evaluation rules](docs/evaluation.md) of each version were committed before it was scored. Models, thresholds and predictions were frozen with checksums, and each version was scored once.

## What this cannot show

- One person made the labels, and no second person has labelled any of them. The scores measure agreement with that person's reading of the guide.
- The second version was designed after seeing how the first one did on the same test tenders. A new sample would be a stricter check.
- Few of the labelled newer tenders are ones the first version was unsure about, so the estimates are roughest for the hard cases.
- The LLM was first left out of the candidates because it needs a GPU. That changed after cross-validation, before any newer tender was scored, and the rules say so.

## Data

18,464 award rows for 12,052 tenders from 113 agencies, April 2021 to March 2026. Three things in it shaped the project:

- The dates are day/month/year, which a default parser gets wrong without an error.
- Award amounts are not always contract values. 15.7% of awarded tenders total less than S$90,000, and some are clearly unit prices, such as S$23.58 for a supply of aggregate.
- Supplier names are already consistent. Fuzzy matching would have merged AECOM with SECOM.

Eighteen descriptions gave the email address or office phone number of a member of staff. In this copy those are replaced with `***`.

All 13 checks are in [reports/data_quality.md](reports/data_quality.md).

## Running it

Requires Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
make all
```

`make all` runs the tests, rebuilds the data checks and, once there are results, recomputes them from the frozen predictions. It needs no GPU and no internet.

To redo the project from the start:

| Step | Command |
| --- | --- |
| Label the 400 tenders | `make label` |
| Label test tenders a second time and measure the agreement | `make relabel`, `make label SHEET=data/labels/relabel.csv`, `make agreement` |
| Majority, keyword and TF-IDF models | `make baseline` |
| Embeddings, SetFit and a small LLM (own environment, see `requirements-models.txt`) | `python src/neural.py`, `python src/llm.py`, or `src/kaggle_export.py` and `src/kaggle_run.py` on a Kaggle GPU |
| Pick the model and threshold from cross-validation and freeze them | `make choose` |
| Open the test set, once | `make open-test` |
| Label 150 more automatic answers | `make audit`, `make label SHEET=data/labels/audit.csv`, `make audit-score` |
| Second version: let the large LLM answer, then train the small model on its answers (GPU) | `src/kaggle_export.py` and `src/kaggle_run.py` with the jobs listed in the first file |
| Second version: choose, freeze and commit, then score once | `make choose-second`, `make score-second` |
| Categorise all 12,052 tenders | `make classify summary` |
| Write the results into this file | `make report` |
| Save the small model's answers for the example tenders | `python src/example.py answers` |
| Start the app | `make app` |

`make data` checks the CSV in the repo against its sha256 and works offline. `make data-latest` asks data.gov.sg for a newer version and never overwrites the pinned file.

## Licence

The code is under the MIT License. The data has its own licence:

Contains information from Government Procurement via GeBIZ accessed on 22 December 2026 from data.gov.sg which is made available under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence

This project is not affiliated with or endorsed by the Ministry of Finance or GeBIZ.
