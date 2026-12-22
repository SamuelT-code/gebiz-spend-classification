import pandas as pd
import pytest

from baseline import keyword_rules, majority, tfidf
from predictions import build, fixed

CATS = pd.DataFrame({"category": ["construction", "facilities", "misc"],
                     "gebiz_subcategories": ["Civil Engineering; Building Works", "Cleaning Services; Building Maintenance", "Others"]})


def test_keyword_rules_ignore_words_shared_by_categories():
    guess = keyword_rules(CATS)
    p = guess(None, None, ["civil engineering at a building", "cleaning of a building", "building", "boats"])
    assert p.idxmax(axis=1).tolist() == ["construction", "facilities", "misc", "misc"]


def test_build_covers_validation_test_and_later_tenders(labelled):
    later = pd.DataFrame({"tender_no": ["L1", "L2"], "text": ["road works", "software"]})
    out = build(labelled, later, tfidf(None))
    val = labelled[(labelled.split == "train") & (labelled.fiscal_year > 2021)]
    assert (out.fold.isin(["2022", "2023", "2024"])).sum() == len(val)
    assert (out.fold == "test").sum() == (labelled.split == "test").sum()
    assert out[out.fold == "later"].pred.tolist() == ["construction", "it_telecom"]
    proba = out.filter(like="proba_")
    assert proba.sum(axis=1).round(3).eq(1).all() and "proba_unclear" not in out


def test_majority_picks_the_largest_training_class():
    p = majority(["a", "b", "c"], pd.Series(["x", "y", "y"]), ["q"])
    assert p.idxmax(axis=1).tolist() == ["y"]


def test_fixed_answers_are_laid_out_like_the_models(labelled):
    answers = labelled.set_index("tender_no").label.replace("unclear", "workshop")
    out = fixed(labelled, answers, merged=["workshop"])
    model = build(labelled, pd.DataFrame({"tender_no": [], "text": []}), tfidf(None))
    assert out[["tender_no", "fold"]].values.tolist() == model[["tender_no", "fold"]].values.tolist()
    assert out.pred.isin(["construction", "it_telecom", "facilities", "misc"]).all()
    with pytest.raises(SystemExit, match="1 "):
        fixed(labelled, answers.drop(out.tender_no[0]), merged=[])
