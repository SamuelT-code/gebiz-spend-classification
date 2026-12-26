import json

import pandas as pd
import pytest

from view import FILES, ROOT, amounts, lead, right, years


def spend():
    return pd.DataFrame([(2021, "A", "construction", "automatic", 1, 100.0), (2021, "A", "services", "review", 3, 10.0),
                         (2022, "B", "services", "label", 2, 30.0)], columns=["fiscal_year", "agency", "category", "source", "tenders", "value_sgd"])


def test_a_share_just_under_the_target_is_not_rounded_up_to_it():
    assert [right(v) for v in (0.897, 0.8991, 0.9, 0.834)] == ["89.7%", "89.9%", "90%", "83%"]


def test_amounts_split_what_is_sure_from_what_is_not():
    g = amounts(spend(), "tenders").set_index("category")
    assert g.amount.to_dict() == {"construction": 1, "services": 5} and g.sure.to_dict() == {"construction": 1, "services": 2}
    v = amounts(spend(), "value").set_index("category")
    assert v.amount.to_dict() == {"construction": 100, "services": 40} and v.sure.to_dict() == {"construction": 100, "services": 30}


def test_the_lead_names_the_most_tenders_and_the_most_money():
    names = {"construction": "Construction", "services": "Services"}
    s = lead(spend(), names)
    assert "Services** has the most tenders, 5 of 6" in s and "Construction** has the most money" in s
    assert "has the most tenders" in lead(spend()[1:], names) and "and the most money" in lead(spend()[1:], names)


def test_financial_years_read_as_two_years():
    assert years(2021) == "2021/22" and years(2025) == "2025/26"


def test_everything_the_app_reads_is_in_the_repo():
    assert not [f for f in FILES if not (ROOT / f).exists()]


def test_mixups_add_up_to_the_wrong_answers():
    q = json.loads((ROOT / "reports/second/results.json").read_text())["queue"]["llm"]
    m = pd.read_csv(ROOT / "app_data/mixups.csv")
    assert m.n.sum() == q["n_checked"] - q["n_right"] and (m.label != m.pred).all()


def test_the_example_has_one_saved_answer_per_tender():
    d, a = (pd.read_csv(ROOT / f"app_data/{f}.csv", index_col="tender_no") for f in ("example", "example_answers"))
    assert a.index.equals(d.index) and a.sum(axis=1).to_numpy() == pytest.approx(1, abs=1e-3)
