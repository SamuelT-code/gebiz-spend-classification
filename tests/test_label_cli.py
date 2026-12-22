import pandas as pd
import pytest

from label_cli import explain, load_keys, run

KEYS = {"a": "construction", "b": "misc", "x": "unclear"}


@pytest.fixture
def sheet(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({"tender_no": ["T1", "T2", "T3"], "award_date": "2025-01-01", "agency": "HDB",
                  "tender_description": ["Works", "Chairs", "Boats"], "category": None, "note": None}).to_csv(p, index=False)
    return p


def label(path, *answers, show=lambda s: None):
    it = iter(answers)
    run(path, KEYS, ask=lambda prompt: next(it), show=show)
    return pd.read_csv(path, dtype=str)


def test_saves_every_answer_and_resumes(sheet):
    assert label(sheet, "a", "q").category.tolist()[0] == "construction"
    assert label(sheet, "x", "b").category.tolist() == ["construction", "unclear", "misc"]


def test_undo_wrong_keys_and_notes(sheet):
    d = label(sheet, "z", "a", "u", "b spare parts", "q")
    assert d.category.tolist()[0] == "misc" and d.note.tolist()[0] == "spare parts"
    assert d.category.isna().sum() == 2


def test_shows_text_and_agency_but_never_the_date(sheet):
    shown = []
    label(sheet, "q", show=shown.append)
    text = "".join(shown)
    assert "Works" in text and "HDB" in text and "2025-01-01" not in text


def test_keys_must_be_unique_and_free(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("key,category\na,construction\nb,misc\n")
    assert load_keys(p) == {"a": "construction", "b": "misc", "x": "unclear"}
    for bad in ("a,one\na,two\n", "q,one\n", "x,one\n"):
        p.write_text("key,category\n" + bad)
        with pytest.raises(SystemExit):
            load_keys(p)


def test_a_failed_save_keeps_the_old_file(sheet, monkeypatch):
    label(sheet, "a", "q")
    before = sheet.read_text()

    def broken(self, path, **kw):
        open(path, "w").write("half a fi")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken)
    with pytest.raises(OSError):
        label(sheet, "b")
    assert sheet.read_text() == before


def test_records_seconds_per_answer(sheet):
    ticks = iter([0, 12, 100, 107])
    it = iter(["a", "b", "q"])
    run(sheet, KEYS, ask=lambda p: next(it), show=lambda s: None, clock=lambda: next(ticks, 200))
    times = pd.read_csv(sheet.with_name("s_times.csv"))
    assert times.values.tolist() == [["T1", 12], ["T2", 7]]


def test_question_mark_explains_the_categories(sheet, tmp_path):
    c = tmp_path / "c.csv"
    c.write_text("key,category,gebiz_heading,gebiz_subcategories\na,construction,Construction,Piling; Demolition\n")
    shown, it = [], iter(["?", "q"])
    run(sheet, KEYS, ask=lambda p: next(it), show=shown.append, explain=explain(c))
    assert "Piling; Demolition" in "".join(shown) and pd.read_csv(sheet).category.isna().all()
