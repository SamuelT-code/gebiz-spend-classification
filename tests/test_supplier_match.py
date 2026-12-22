import pandas as pd
import pytest

from supplier_match import candidate_pairs, cluster_keys, normalise


@pytest.mark.parametrize("raw, want", [
    ("A.B.C. Engineering Private Limited", "ABC ENGINEERING"),
    ("ABC ENGINEERING PTE. LTD.", "ABC ENGINEERING"),
    ("Tan & Lim (S) Pte Ltd", "TAN AND LIM S"),
    ("LIMITED EDITION PTE LTD", "LIMITED EDITION"),
    ("PTE LTD", "PTE LTD"),
])
def test_normalise(raw, want):
    assert normalise(raw) == want


def test_candidate_pairs_keeps_each_close_pair_once():
    pairs = candidate_pairs(["ABC ENGINEERING", "ABC ENGINERING", "ZEBRA FOODS"], min_score=80)
    assert pairs[["a", "b"]].values.tolist() == [["ABC ENGINEERING", "ABC ENGINERING"]]
    assert 80 <= pairs.score[0] < 100


def test_clusters_are_transitive_and_respect_the_threshold():
    pairs = pd.DataFrame({"a": ["A", "B", "C"], "b": ["B", "C", "D"], "score": [95, 91, 85]})
    keys = cluster_keys(pairs, 90)
    assert keys["A"] == keys["B"] == keys["C"]
    assert "D" not in keys
