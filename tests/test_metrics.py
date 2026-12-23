import numpy as np
import pandas as pd
import pytest

from metrics import bootstrap, choose_threshold, coverage, kappa, macro_f1, paired_gain, wilson


def test_macro_f1_uses_only_classes_that_occur():
    y, p = np.array(["a", "a", "b"]), np.array(["a", "c", "b"])
    assert macro_f1(y, p) == pytest.approx((2 / 3 + 1) / 2)


def test_bootstrap_is_repeatable_and_missing_classes_do_not_count_as_zero():
    y = np.array(["a"] * 30 + ["b"])
    assert bootstrap(macro_f1, y, y) == [1.0, 1.0]
    p = np.where(np.arange(31) % 5 == 0, "b", y)
    assert bootstrap(macro_f1, y, p) == bootstrap(macro_f1, y, p)


def test_bootstrap_keeps_numbers_that_are_all_the_same():
    assert bootstrap(np.mean, np.ones(50, dtype=int)) == [1.0, 1.0]


def test_paired_gain_of_equal_predictions_is_zero():
    y, p = np.array(["a", "b"] * 20), np.array(["a", "a"] * 20)
    assert paired_gain(y, p, p) == {"gain": 0.0, "low": 0.0, "high": 0.0}


def test_coverage_counts_unclear_as_a_wrong_answer():
    y, p, conf = np.array(["a", "unclear", "b", "a"]), np.array(["a", "a", "b", "b"]), np.array([0.9, 0.8, 0.7, 0.2])
    assert coverage(y, p, conf, 0.5) == {"coverage": 0.75, "n_auto": 3, "accuracy": pytest.approx(2 / 3)}


def test_threshold_must_hold_at_every_higher_cutoff():
    conf = np.repeat([0.3, 0.5, 0.7, 0.9], 25)
    right = np.concatenate([np.zeros(25), np.ones(25), [0] * 8 + [1] * 17, np.ones(25)]).astype(bool)
    y, p = np.full(100, "a"), np.where(right, "a", "b")
    # from 0.51 on the 0.7 group pulls accuracy below 90%, so only the top group is safe
    t = choose_threshold(y, p, conf, target=0.9, min_auto=20)
    assert 0.7 < t["threshold"] <= 0.9 and t["reached"]
    miss = choose_threshold(y, np.full(100, "b"), conf, target=0.9, min_auto=20)
    assert not miss["reached"]


def test_kappa_and_wilson():
    a = pd.Series(["x", "y"] * 20)
    assert kappa(a, a)["kappa"] == 1
    low, high = wilson(45, 50)
    assert low == pytest.approx(0.786, abs=0.001) and high == pytest.approx(0.957, abs=0.001)


def test_same_numbers_as_scikit_learn():
    from sklearn.metrics import cohen_kappa_score, f1_score
    rng = np.random.default_rng(1)
    for _ in range(20):
        y, p = rng.choice(list("abcd"), 60), rng.choice(list("abcde"), 60)
        assert macro_f1(y, p) == pytest.approx(f1_score(y, p, labels=sorted(set(y)), average="macro", zero_division=0))
        assert kappa(y, p)["kappa"] == pytest.approx(cohen_kappa_score(y, p))
