# GeBIZ Spend Classification

How many Singapore government tenders can a model sort into spending categories on its own, and how many still need a person? This project tests that for an analyst who wants at least 90% of the automatic answers to be right. The public data has no category per tender, so the labels are made by hand.

Work in progress. The data is checked, 400 tenders are drawn for labelling and the test cutoff is fixed. The [evaluation rules](docs/evaluation.md) were written before the first label. Models and results come next.

## Data

18,464 award rows for 12,052 tenders from 113 agencies, April 2021 to March 2026. Three things in it shaped the project:

- The dates are day/month/year, which a default parser gets wrong without an error.
- Award amounts are not always contract values. 15.7% of awarded tenders total less than S$90,000, and some are clearly unit prices, such as S$23.58 for a supply of aggregate.
- Supplier names are already consistent. Fuzzy matching would have merged AECOM with SECOM.

All 13 checks are in [reports/data_quality.md](reports/data_quality.md).

## Running it

Requires Python 3.12 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
make test
make quality
```

`make data` checks the CSV in the repo against its sha256 and works offline. `make data-latest` asks data.gov.sg for a newer version and never overwrites the pinned file.

## Licence

The code is under the MIT License. The data has its own licence:

Contains information from Government Procurement via GeBIZ accessed on 22 December 2026 from data.gov.sg which is made available under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence

This project is not affiliated with or endorsed by the Ministry of Finance or GeBIZ.
