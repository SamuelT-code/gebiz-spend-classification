import pandas as pd

from label_cli import run

KEYS = {"1": "1", "0": "0"}


def sheet(tmp_path):
    p = tmp_path / "s.csv"
    pd.DataFrame({"pair_id": [1, 2, 3], "a": ["A", "B", "C"], "same_supplier": None, "note": None}).to_csv(p, index=False)
    return p


def answers(*items):
    it = iter(items)
    return lambda prompt="": next(it)


def test_saves_every_answer_and_resumes(tmp_path):
    p, shown = sheet(tmp_path), []
    run(p, "same_supplier", ["a"], KEYS, ask=answers("1", "q"), show=shown.append)
    assert pd.read_csv(p, dtype=str).same_supplier.tolist()[0] == "1"
    run(p, "same_supplier", ["a"], KEYS, ask=answers("0", "1"), show=shown.append)
    assert pd.read_csv(p, dtype=str).same_supplier.tolist() == ["1", "0", "1"]


def test_undo_bad_keys_and_notes(tmp_path):
    p = sheet(tmp_path)
    run(p, "same_supplier", ["a"], KEYS, ask=answers("x", "1", "u", "0 same address", "q"), show=lambda s: None)
    d = pd.read_csv(p, dtype=str)
    assert d.same_supplier.tolist()[0] == "0" and d.note.tolist()[0] == "same address"


def test_only_the_asked_columns_are_shown(tmp_path):
    p, shown = sheet(tmp_path), []
    d = pd.read_csv(p); d["award_date"] = "2025-01-01"; d.to_csv(p, index=False)
    run(p, "same_supplier", ["a"], KEYS, ask=answers("q"), show=shown.append)
    assert "2025-01-01" not in "".join(shown)
