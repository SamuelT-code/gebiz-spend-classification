PY ?= .venv/bin/python

.PHONY: test data data-latest load quality supplier pairs label-pairs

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

pairs: supplier
	$(PY) src/pair_sample.py data/supplier_pairs.csv

label-pairs:
	$(PY) src/label_cli.py pairs
