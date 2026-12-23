# GeBIZ Spend Classification

How many Singapore government tenders can a model sort into spending categories on its own, and how many still need a person? This project tests that for an analyst who wants at least 90% of the automatic answers to be right. The public data has no category per tender, so 400 tenders were labelled for this project, following a [written guide](docs/labelling_guide.md).

## Results

<!-- results:start -->
Not available yet. The 400 tenders are being labelled.
<!-- results:end -->

The test cutoff was committed before the first label, and the [evaluation rules](docs/evaluation.md) before any model was scored. The test set is opened once, for all models together.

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
| Embeddings, SetFit and the LLM (own environment, see `requirements-models.txt`) | `python src/neural.py`, `python src/llm.py`, or `src/kaggle_export.py` and `src/kaggle_run.py` on a Kaggle GPU |
| Pick the model and threshold from cross-validation and freeze them | `make choose` |
| Open the test set, once | `make open-test` |
| Label 150 more automatic answers | `make audit`, `make label SHEET=data/labels/audit.csv`, `make audit-score` |
| Categorise all 12,052 tenders | `make classify summary` |
| Write the results into this file | `make report` |
| Start the app | `make app` |

`make data` checks the CSV in the repo against its sha256 and works offline. `make data-latest` asks data.gov.sg for a newer version and never overwrites the pinned file.

## Licence

The code is under the MIT License. The data has its own licence:

Contains information from Government Procurement via GeBIZ accessed on 22 December 2026 from data.gov.sg which is made available under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence

This project is not affiliated with or endorsed by the Ministry of Finance or GeBIZ.
