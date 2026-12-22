import pandas as pd

from dataset import folds
from kaggle_export import hide_test_labels
from predictions import final_train


def test_export_hides_test_labels_and_trains_on_the_same_rows(labelled, tmp_path):
    labelled["tender_description"] = labelled.text.str.upper()
    hide_test_labels(labelled).to_csv(tmp_path / "t.csv", index=False)
    back = pd.read_csv(tmp_path / "t.csv", keep_default_na=False)
    assert back.label[back.split == "test"].eq("").all() and back.label[back.split == "train"].ne("").all()
    assert "award_date" not in back
    assert final_train(back).tender_no.tolist() == final_train(labelled).tender_no.tolist()
    for (a, t1, v1), (b, t2, v2) in zip(folds(labelled), folds(back), strict=True):
        assert a == b and t1.label.tolist() == t2.label.tolist() and v1.tender_no.tolist() == v2.tender_no.tolist()
