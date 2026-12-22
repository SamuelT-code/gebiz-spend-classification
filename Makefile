PY ?= .venv/bin/python

.PHONY: test data data-latest load quality supplier sample label baseline choose open-test relabel agreement audit audit-score classify summary app

test:
	$(PY) -m pytest -q

data:
	$(PY) src/download_data.py check

data-latest:
	$(PY) src/download_data.py fetch

load: data
	$(PY) src/run_sql.py data/gebiz.duckdb sql/00_load.sql

quality: load
	$(PY) src/run_sql.py data/gebiz.duckdb sql/01_quality_checks.sql > reports/data_quality_tables.md

supplier: data
	$(PY) src/supplier_match.py data/supplier_pairs.csv

# refuses to run again once the sheet exists
sample: load
	$(PY) src/label_sample.py
	$(PY) src/freeze_split.py

label:
	$(PY) src/label_cli.py $(SHEET)

relabel:
	$(PY) src/relabel.py draw

agreement:
	$(PY) src/relabel.py score

baseline:
	$(PY) src/baseline.py

# after src/neural.py and src/llm.py
choose:
	$(PY) src/choose.py

open-test:
	$(PY) src/open_test.py --open-test

audit:
	$(PY) src/audit.py draw

audit-score:
	$(PY) src/audit.py score

classify:
	$(PY) src/classify.py

summary: load
	$(PY) src/example.py
	$(PY) src/run_sql.py data/gebiz.duckdb sql/02_spend_summary.sql > reports/spend_summary.md

app:
	$(PY) -m streamlit run app.py
