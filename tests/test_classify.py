import shutil
from pathlib import Path

import duckdb
import joblib
import pandas as pd
import pytest

import run_sql
from baseline import tfidf
from classifier import dir_sha256, load_model
from classify import assign, check_same


def test_folder_hash_sees_one_changed_byte(tmp_path):
    (tmp_path / "a").write_text("x")
    before = dir_sha256(tmp_path)
    assert before == dir_sha256(tmp_path)
    (tmp_path / "a").write_text("y")
    assert dir_sha256(tmp_path) != before


def test_load_model_rejects_a_different_file(tmp_path):
    fit = tfidf(None)
    fit(["road works", "software"] * 3, ["construction", "it_telecom"] * 3, ["road"])
    (tmp_path / "tfidf_plain").mkdir()
    joblib.dump(fit.model, tmp_path / "tfidf_plain" / "model.joblib")
    good = dir_sha256(tmp_path / "tfidf_plain")
    predict = load_model("tfidf_plain", good, tmp_path)
    assert predict(["road works"]).idxmax(axis=1).tolist() == ["construction"]
    with pytest.raises(SystemExit, match="checksum"):
        load_model("tfidf_plain", "0" * 64, tmp_path)


def test_source_of_each_category():
    proba = pd.DataFrame({"a": [0.9, 0.9, 0.9, 0.5], "misc": [0.1, 0.1, 0.1, 0.5]})
    labels = pd.Series({"T1": "misc", "T2": "unclear"})
    out = assign(["T1", "T2", "T3", "T4"], proba, labels, threshold=0.8)
    assert out.source.tolist() == ["label", "review", "automatic", "review"]
    assert out.category.tolist() == ["misc", "a", "a", "a"]


def test_predictions_must_match_the_frozen_file():
    out = pd.DataFrame({"tender_no": ["T1", "T2"], "pred": ["a", "b"]})
    check_same(out, pd.DataFrame({"tender_no": ["T1"], "pred": ["a"]}))
    with pytest.raises(SystemExit, match="1 "):
        check_same(out, pd.DataFrame({"tender_no": ["T1"], "pred": ["b"]}))


def test_summary_counts_tenders_and_only_sums_plausible_values(tmp_path, monkeypatch):
    sql = Path("sql/02_spend_summary.sql").read_text()
    monkeypatch.chdir(tmp_path)
    Path("reports").mkdir(), Path("app_data").mkdir()
    con = duckdb.connect()
    con.execute("""CREATE TABLE tenders AS SELECT * FROM (VALUES
        ('T1', 'HDB', 2021, 'Awarded to Suppliers', 200000.0), ('T2', 'HDB', 2021, 'Awarded by Items', 23.58),
        ('T3', 'HDB', 2021, 'Awarded to No Suppliers', 0.0)) t(tender_no, agency, fiscal_year, status, total_awarded)""")
    Path("reports/all_tenders.csv").write_text(
        "tender_no,category,confidence,source\nT1,misc,0.9,automatic\nT2,misc,0.9,automatic\nT3,misc,0.4,review\n")
    run_sql.run(con, sql)
    s = pd.read_parquet("app_data/summary.parquet")
    assert s.tenders.sum() == 3 and s.value_sgd.sum() == 200000 and s.tenders_with_value.sum() == 1
