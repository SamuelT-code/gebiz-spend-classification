# GeBIZ Spend Classification

How many Singapore government tenders can a model sort into spending categories on its own, and how many still need a person? This project tests that for an analyst who wants at least 90% of the automatic answers to be right. The public data has no category per tender, so 400 tenders were labelled for this project, following a [written guide](docs/labelling_guide.md).

## Results

<!-- results:start -->
On 100 test tenders, the model categorised 79% on its own (95% interval 71% to 86%) and 76% of those answers agreed with the label (67% to 84%, 79 of 100 tenders). That missed the 90% target.

One person labelled the 400 tenders by hand, following a written guide.

![Accuracy of the automatic answers against the share that is automatic](reports/figures/coverage_accuracy.png)

| Model | Macro-F1 (95% interval) | Accuracy |
| --- | --- | --- |
| Always the largest category | 0.05 (0.03 to 0.06) | 23% |
| GeBIZ keyword rules | 0.18 (0.11 to 0.25) | 23% |
| TF-IDF + logistic regression | 0.47 (0.38 to 0.58) | 61% |
| Sentence embeddings + logistic regression | 0.62 (0.51 to 0.71) | 65% |
| SetFit (chosen) | 0.68 (0.57 to 0.76) | 67% |
| Qwen3-4B, no training | 0.58 (0.46 to 0.67) | 62% |

After the freeze, 150 more automatic answers were labelled: 87% agreed (81% to 92%). Together with the test set that is 83% (78% to 88%, 229 tenders).

SetFit scored higher than TF-IDF + logistic regression on the same tenders (+0.21 macro-F1, 95% interval +0.06 to +0.30).

SetFit went from 0.69 with 200 labelled tenders to 0.71 with 299; TF-IDF + logistic regression went from 0.42 with 200 labelled tenders to 0.47 with 299 (macro-F1, mean of three seeds).

[One-page summary](reports/summary.md) | [Cross-validation](reports/cv.md) | [Tenders per category](reports/spend_summary.md)
<!-- results:end -->

The test cutoff was committed before the first label. The [evaluation rules](docs/evaluation.md) of each version were committed before it was scored, and each version was scored once.

## Data

18,464 award rows for 12,052 tenders from 113 agencies, April 2021 to March 2026. Three things in it shaped the project:

- The dates are day/month/year, which a default parser gets wrong without an error.
- Award amounts are not always contract values. 15.7% of awarded tenders total less than S$90,000, and some are clearly unit prices, such as S$23.58 for a supply of aggregate.
- Supplier names are already consistent. Fuzzy matching would have merged AECOM with SECOM.

Seventeen descriptions gave a staff email address. In this copy the addresses are replaced with `***`.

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
| Start the app (needs `models/` and the packages in `requirements-models.txt`) | `make app` |

`make data` checks the CSV in the repo against its sha256 and works offline. `make data-latest` asks data.gov.sg for a newer version and never overwrites the pinned file.

## Licence

The code is under the MIT License. The data has its own licence:

Contains information from Government Procurement via GeBIZ accessed on 22 December 2026 from data.gov.sg which is made available under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence

This project is not affiliated with or endorsed by the Ministry of Finance or GeBIZ.
