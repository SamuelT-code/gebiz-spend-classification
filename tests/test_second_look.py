import pandas as pd
import pytest

from audit import audit_score, draw_audit
from relabel import agreement, blank_sheet, finished


def test_relabel_sheet_has_no_first_answers():
    d = pd.DataFrame({"tender_no": [f"T{i}" for i in range(60)], "award_date": "2024-01-01", "agency": "A",
                      "tender_description": "Works", "category": "misc", "note": "hint"})
    s = blank_sheet(d, n=40, seed=42)
    assert len(s) == 40 and list(s.columns) == list(d.columns)
    assert s.category.isna().all() and s.note.isna().all()


def test_agreement_lists_the_differences():
    a = pd.DataFrame({"tender_no": list("abcd"), "category": ["misc", "misc", "services", "services"], "tender_description": "W"})
    b = a.assign(category=["misc", "misc", "services", "misc"]).sample(frac=1, random_state=1)
    r, diff = agreement(a, b)
    assert r["agreement"] == 0.75 and r["kappa"] == pytest.approx(0.5)
    assert diff.tender_no.tolist() == ["d"]


def test_an_unfinished_sheet_is_skipped(tmp_path):
    p = tmp_path / "s.csv"
    assert not finished(p)
    p.write_text("tender_no,category\na,misc\nb,\n")
    assert not finished(p)
    p.write_text("tender_no,category\na,misc\n")
    assert finished(p)


def test_audit_draws_only_automatic_later_tenders_without_the_answer():
    later = pd.DataFrame({"tender_no": [f"L{i}" for i in range(300)], "award_date": "2025-05-01", "agency": "A", "tender_description": "W"})
    p = pd.DataFrame({"tender_no": later.tender_no, "fold": "later", "pred": "misc", "proba_misc": [0.9, 0.4] * 150})
    s = draw_audit(later, p, threshold=0.8, n=100, seed=42)
    assert len(s) == 100 and s.tender_no.str[1:].astype(int).mod(2).eq(0).all()
    assert list(s.columns) == ["tender_no", "award_date", "agency", "tender_description", "category", "note"]


def test_audit_score_merges_small_classes_and_pools_with_the_test_set():
    s = pd.DataFrame({"tender_no": ["a", "b", "c", "d"], "category": ["workshop", "misc", "unclear", "services"]})
    p = pd.DataFrame({"tender_no": ["a", "b", "c", "d"], "pred": ["misc", "misc", "misc", "services"]})
    r = audit_score(s, p, merged=["workshop"], queue={"n_auto": 4, "accuracy": 1.0})
    assert r["audit"]["accuracy"] == 0.75
    assert r["pooled"]["n"] == 8 and r["pooled"]["accuracy"] == 7 / 8
