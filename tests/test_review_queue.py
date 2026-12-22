import pandas as pd
import pytest

from review_queue import MAX_ROWS, read_upload, triage


def fake(texts):
    return pd.DataFrame([{"construction": 0.95, "misc": 0.05} if "road" in t else {"construction": 0.4, "misc": 0.6} for t in texts])


def test_sorts_out_what_needs_a_person():
    d = pd.DataFrame({"id": [1, 2, 3, 4], "text": ["Road Works", "Chairs for rent", "", None]})
    out = triage(d, "text", fake, threshold=0.9)
    assert out.decision.tolist() == ["automatic", "check", "check", "check"]
    assert out.category.tolist() == ["construction", "misc", "", ""]
    assert out.id.tolist() == [1, 2, 3, 4] and "decision" not in d


def test_nothing_usable_does_not_call_the_model():
    out = triage(pd.DataFrame({"text": ["", "12"]}), "text", lambda t: 1 / 0, threshold=0.9)
    assert out.decision.eq("check").all()


def test_upload_problems_are_explained():
    assert read_upload("﻿a,b\n1,Mesin é\n".encode()).b.tolist() == ["Mesin é"]
    assert read_upload("a\ncafé\n".encode("latin-1")).a.tolist() == ["café"]
    for bad, why in [(b"", "empty"), (b"a,b\n", "no rows"), (b"a\n" + b"x\n" * (MAX_ROWS + 1), "2,000")]:
        with pytest.raises(ValueError, match=why):
            read_upload(bad)


def test_own_columns_with_our_names_are_kept():
    d = read_upload(b"text,category,decision\nRoad works,mine,yes\n")
    out = triage(d, "text", fake, threshold=0.9)
    assert out.category_original[0] == "mine" and out.decision_original[0] == "yes" and out.category[0] == "construction"
