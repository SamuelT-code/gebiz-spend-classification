import json

import pandas as pd
import pytest

from dataset import folds, load, merge_small


def write(tmp_path, categories):
    n = len(categories)
    pd.DataFrame({"tender_no": [f"T{i}" for i in range(n)], "agency": "A", "tender_description": "Road Works 12",
                  "award_date": ["2024-03-31", "2024-04-01"] + ["2025-01-22"] * (n - 2),
                  "category": categories, "note": None}).to_csv(tmp_path / "t.csv", index=False)
    (tmp_path / "s.json").write_text(json.dumps({"test_from": "2025-01-22"}))
    return tmp_path / "t.csv", tmp_path / "s.json"


def test_load_adds_split_year_and_clean_text(tmp_path):
    d = load(*write(tmp_path, ["misc"] * 4))
    assert d.split.tolist() == ["train", "train", "test", "test"]
    assert d.fiscal_year.tolist() == [2023, 2024, 2024, 2024]
    assert d.text[0] == "road works"


@pytest.mark.parametrize("bad", [None, "constructon"])
def test_load_refuses_missing_or_unknown_labels(tmp_path, bad):
    with pytest.raises(SystemExit, match="1 "):
        load(*write(tmp_path, ["misc", "misc", "misc", bad]))


def test_small_classes_go_to_misc_but_unclear_stays():
    y = pd.Series(["a"] * 15 + ["b"] * 14 + ["unclear"] * 2)
    assert merge_small(y, 15).value_counts().to_dict() == {"a": 15, "misc": 14, "unclear": 2}


def test_folds_only_look_back_and_never_touch_the_test_set(labelled):
    seen = list(folds(labelled))
    assert [name for name, _, _ in seen] == ["2022", "2023", "2024"]
    for _, train, val in seen:
        assert train.award_date.max() < val.award_date.min()
        assert (train.split == "train").all() and (val.split == "train").all()
        assert not train.label.eq("unclear").any()
    assert labelled[(labelled.split == "train") & (labelled.fiscal_year > 2021)].shape[0] == sum(len(v) for *_, v in seen)
