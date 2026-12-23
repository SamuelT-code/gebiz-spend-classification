import numpy as np
import pandas as pd
import pytest

from metrics import choose_threshold
from second_version import average, stands_for, weighted_share
from student import merged, targets
from teacher import question, rounds, shared_prompt


def tenders(dates, prefix, **more):
    n = range(len(dates))
    return pd.DataFrame({"tender_no": [f"{prefix}{i}" for i in n], "award_date": pd.to_datetime(dates), "agency": "Parks Board",
                         "tender_description": [f"Supply of {prefix}{i}" for i in n], "text": [f"supply of {prefix}{i}" for i in n], **more})


@pytest.fixture
def out():
    d = tenders(["2021-05-01", "2021-06-01", "2022-05-01", "2023-05-01", "2024-05-01"], "L", label="services", category="services",
                fiscal_year=[2021, 2021, 2022, 2023, 2024], split=["train"] * 4 + ["test"])
    rest = tenders(["2021-07-01"] * 3 + ["2022-07-01"] * 3 + ["2023-07-01"] * 3 + ["2024-07-01"] * 3, "U")
    audit = tenders(["2024-08-01"], "A")
    return {name: parts for name, *parts in rounds(d, rest, audit, pd.Timestamp("2024-04-01"), n=2)}


def test_every_round_learns_only_from_earlier_tenders(out):
    assert list(out) == ["2022", "2023", "final"]
    for name, start in (("2022", "2022-04-01"), ("2023", "2023-04-01"), ("final", "2024-04-01")):
        labelled, older, _ = out[name]
        assert max(labelled.award_date.max(), older.award_date.max()) < pd.Timestamp(start)


def test_every_round_gets_the_same_number_of_unlabelled_tenders(out):
    assert {len(older) for _, older, _ in out.values()} == {2}


def test_the_last_round_answers_the_test_and_the_audit(out):
    assert out["2022"][2].tender_no.tolist() == ["L2"]
    assert out["final"][2].tender_no.tolist() == ["L4", "A0"]


def test_prompt_has_the_guide_and_the_labels_but_not_the_question(out):
    labelled, _, ask = out["2022"]
    categories = pd.DataFrame({"category": ["services"], "gebiz_heading": ["Services"], "gebiz_subcategories": ["Laundry"]})
    p = shared_prompt("Rule 1.", categories, labelled)
    assert "Rule 1." in p and "- services: Services (Laundry)" in p
    assert "Supply of L0 (buyer: Parks Board) -> services" in p and "Supply of L2" not in p
    assert "Supply of L2 (buyer: Parks Board)" in question(next(ask.itertuples()))


def test_small_categories_give_their_probability_to_misc():
    p = merged(pd.DataFrame({"services": [0.5], "misc": [0.1], "workshop": [0.3], "events_food": [0.1]}), ["misc", "services"])
    assert p.iloc[0].round(6).to_dict() == {"misc": 0.5, "services": 0.5}


def test_hand_labels_are_certain_and_the_others_as_sure_as_the_llm():
    labelled = pd.DataFrame({"tender_no": ["a"], "text": ["x"], "label": ["services"]})
    older = pd.DataFrame({"tender_no": ["b", "c"], "text": ["y", "z"]})
    proba = pd.DataFrame({"misc": [0.9, 0.2], "services": [0.1, 0.8]}, index=["c", "b"])
    texts, y = targets(labelled, older, proba, ["misc", "services"])
    assert texts == ["x", "y", "z"]
    assert y.tolist() == [[0, 1], [0.2, 0.8], [0.9, 0.1]]


def test_threshold_with_a_margin_is_stricter():
    conf = np.repeat([0.9, 0.5], 50)
    right = np.r_[np.ones(50), np.ones(40), np.zeros(10)].astype(bool)
    y, p = np.full(100, "a"), np.where(right, "a", "b")
    assert choose_threshold(y, p, conf)["threshold"] == 0
    assert choose_threshold(y, p, conf, z=0.84)["threshold"] == 0.51


def test_average_gives_both_models_half_the_say():
    a = pd.DataFrame({"tender_no": ["t"], "fold": "test", "pred": "x", "proba_x": [0.6], "proba_y": [0.4]})
    b = pd.DataFrame({"tender_no": ["t", "u"], "fold": "test", "pred": "y", "proba_y": [0.9, 1.0], "proba_x": [0.1, 0.0]})
    out = average(a, b)
    assert out.pred.tolist() == ["y"] and out.proba_y.round(6).tolist() == [0.65]


def test_labelled_tenders_stand_for_their_share_of_all_tenders():
    sure = pd.Series([True] * 8 + [False] * 2, index=list("abcdefghij"))
    w = stands_for(sure, pd.Series(list("abcd") + list("ij")))
    assert w.tolist() == [2, 2, 2, 2, 1, 1]
    # d is wrong and counts double, j is not automatic
    assert weighted_share(np.array([1, 1, 1, 0, 1, 0]), np.array([1, 1, 1, 1, 1, 0]), w.to_numpy()) == pytest.approx(7 / 9)


def test_shared_prompt_is_read_once_and_changes_nothing():
    torch, transformers = pytest.importorskip("torch"), pytest.importorskip("transformers")
    from teacher import next_token_probs
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8)).eval()
    shared, rests, options = torch.randint(0, 50, (1, 23)), [torch.randint(0, 50, (1, n)) for n in (5, 3, 7)], [4, 9, 30]
    got = list(next_token_probs(model, shared, rests, options, chunk=10))
    for rest, p in zip(rests, got):
        with torch.no_grad():
            want = model(torch.cat([shared, rest], dim=1)).logits[0, -1, options].softmax(-1)
        assert p == pytest.approx(want.tolist(), abs=1e-5)
