import pandas as pd
import pytest

from review_queue import MAX_ROWS, keep_edits, read_upload, settle, triage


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


def test_a_person_gets_the_second_guess_too():
    out = triage(pd.DataFrame({"text": ["Road works", "Chairs for rent", ""]}), "text", fake, threshold=0.9)
    assert out.next_guess.tolist() == ["misc", "construction", ""]


def test_edits_are_kept_by_row_and_can_be_taken_back():
    answers, shown = {}, [(7, "misc"), (2, "construction"), (5, "misc")]
    keep_edits(answers, shown, {0: {"checked": True}, 1: {"category": "misc"}})
    assert answers == {7: "misc", 2: "misc"}  # a changed category counts as checked
    keep_edits(answers, shown, {0: {"checked": False}})
    assert answers == {2: "misc"}


def test_an_answer_of_a_person_stays_when_the_threshold_moves():
    d = pd.DataFrame({"text": ["Road works", "Chairs for rent"]})
    for threshold in (0.9, 0.1):
        out = settle(triage(d, "text", fake, threshold), {1: "services"})
        assert out.category.tolist() == ["construction", "services"] and out.decision.tolist() == ["automatic", "checked"]


def test_an_untick_or_a_refused_tick_asks_for_a_fresh_table():
    # the table keeps its old edits, so an untick would hide a category picked after it
    answers, shown = {0: "misc"}, [(0, "misc"), (1, "")]
    assert keep_edits(answers, shown, {0: {"checked": False}}) and answers == {}
    assert not keep_edits(answers, shown, {0: {"category": "services"}}) and answers == {0: "services"}
    assert keep_edits(answers, shown, {1: {"checked": True}}) and 1 not in answers  # nothing to agree with yet


@pytest.mark.parametrize("header", ["next_guess,next_guess_original", "checked,text", "category,category_original"])
def test_columns_of_an_upload_never_clash_with_ours(header):
    columns = read_upload(f"{header}\na,b\n".encode()).columns
    assert columns.is_unique and not {"checked", "category", "next_guess", "confidence", "decision"} & set(columns)
