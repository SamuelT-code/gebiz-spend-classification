PY ?= .venv/bin/python

.PHONY: test data data-latest load quality supplier sample label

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
	$(PY) src/label_cli.py
