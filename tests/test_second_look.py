import pandas as pd
import pytest

from audit import audit_score, draw_audit
from relabel import agreement, blank_sheet


def test_check_sheet_holds_the_test_tenders_without_their_labels():
    d = pd.DataFrame({"tender_no": [f"T{i}" for i in range(60)], "award_date": pd.to_datetime(["2024-01-01", "2025-06-01"] * 30),
                      "agency": "A", "tender_description": "Works", "category": "misc", "note": "hint"})
    s = blank_sheet(d, pd.Timestamp("2025-01-22"), seed=42)
    assert len(s) == 30 and s.award_date.eq("2025-06-01").all() and list(s.columns) == list(d.columns)
    assert s.category.isna().all() and s.note.isna().all()
    # shuffled, so stopping halfway still leaves a random sample
    assert not s.index.is_monotonic_increasing


def test_agreement_uses_the_finished_rows_and_lists_differences():
    a = pd.DataFrame({"tender_no": list("abcde"), "category": ["misc", "misc", "services", "services", "misc"], "tender_description": "W"})
    b = a.assign(category=["misc", "misc", "services", "misc", None]).sample(frac=1, random_state=1)
    r, diff = agreement(a, b)
    assert r["n"] == 4 and r["agreement"] == 0.75 and r["kappa"] == pytest.approx(0.5)
    assert diff.tender_no.tolist() == ["d"]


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
