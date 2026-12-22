import pandas as pd
import pytest

from match_eval import weighted_precision
from pair_sample import band_counts, draw_pairs


def pairs(n80, n90):
    return pd.DataFrame({"a": [f"A{i}" for i in range(n80 + n90)], "b": "B", "score": [85.0] * n80 + [95.0] * n90})


def test_draws_the_same_number_per_band_and_hides_the_score():
    s = draw_pairs(pairs(200, 80), n=50, seed=42)
    assert len(s) == 100
    assert list(s.columns) == ["pair_id", "a", "b", "same_supplier", "note"]
    pd.testing.assert_frame_equal(s, draw_pairs(pairs(200, 80), n=50, seed=42))


def test_small_band_gives_what_it_has():
    assert len(draw_pairs(pairs(200, 7), n=50, seed=42)) == 57
    assert band_counts(pairs(200, 7)).to_dict() == {"80-90": 200, "90-100": 7}


def test_precision_is_weighted_by_population():
    r = weighted_precision({"80-90": [0, 1], "90-100": [1, 1]}, {"80-90": 10, "90-100": 90})
    assert r["precision_80"] == pytest.approx(0.95)
    assert r["bands"]["90-100"]["precision"] == 1
    assert r["bands"]["90-100"]["low"] < 1  # Wilson stays honest at 2 out of 2
