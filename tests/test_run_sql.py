import duckdb

import run_sql

ROWS = """tender_no,tender_description,agency,award_date,tender_detail_status,supplier_name,awarded_amt
T1,Desk,A,6/9/2021,Awarded by Items,X PTE LTD,10
T1,Desk,A,6/9/2021,Awarded by Items,Y PTE LTD,20.5
T2,Chair,A,31/3/2022,Awarded to No Suppliers,Unknown,0
"""


def load(tmp_path):
    csv = tmp_path / "gebiz.csv"
    csv.write_text(ROWS)
    sql = open("sql/00_load.sql").read().replace("data/raw/gebiz.csv", str(csv))
    con = duckdb.connect()
    run_sql.run(con, sql)
    return con


def test_load_reads_day_before_month(tmp_path):
    con = load(tmp_path)
    got = con.execute("SELECT DISTINCT tender_no, award_date::VARCHAR, fiscal_year FROM awards ORDER BY 1").fetchall()
    assert got == [("T1", "2021-09-06", 2021), ("T2", "2022-03-31", 2021)]


def test_tenders_has_one_row_per_tender_and_sums_items(tmp_path):
    con = load(tmp_path)
    got = con.execute("SELECT tender_no, n_award_rows, total_awarded FROM tenders ORDER BY 1").fetchall()
    assert got == [("T1", 2, 30.5), ("T2", 1, 0.0)]


def test_run_returns_tables_with_their_titles():
    out = run_sql.run(duckdb.connect(), "-- Q1. one\nSELECT 1 AS a;\nCREATE TABLE t (x INT);\n-- Q2. two\nSELECT 2 AS b;")
    assert "Q1. one" in out and "Q2. two" in out and out.index("Q1") < out.index("Q2")
