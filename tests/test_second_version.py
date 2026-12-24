import numpy as np
import pandas as pd
import pytest

import open_test
import second_version
from classify import assign
from metrics import choose_threshold
from second_version import average, score, stands_for, weighted_share
from student import lessons, targets
from teacher import merged, question, questions, rounds, shared_prompt


def tenders(dates, prefix, **more):
    n = range(len(dates))
    return pd.DataFrame({"tender_no": [f"{prefix}{i}" for i in n], "award_date": pd.to_datetime(dates), "agency": "Parks Board",
                         "tender_description": [f"Supply of {prefix}{i}" for i in n], "text": [f"supply of {prefix}{i}" for i in n], **more})


@pytest.fixture
def d():
    return tenders(["2021-05-01", "2021-06-01", "2022-05-01", "2023-05-01", "2024-05-01"], "L", label="services", category="services",
                   fiscal_year=[2021, 2021, 2022, 2023, 2024], split=["train"] * 4 + ["test"])


@pytest.fixture
def rest():
    return tenders(["2021-07-01"] * 3 + ["2022-07-01"] * 3 + ["2023-07-01"] * 3 + ["2024-07-01"] * 3, "U")


@pytest.fixture
def parts(d, rest):
    audit = rest[rest.tender_no == "U11"]
    return list(rounds(d, rest, audit, pd.Timestamp("2024-04-01"), n=2))


@pytest.fixture
def out(parts):
    return {name: part for name, *part in parts}


def test_every_round_learns_only_from_earlier_tenders(out):
    assert list(out) == ["2022", "2023", "final"]
    for name, start in (("2022", "2022-04-01"), ("2023", "2023-04-01"), ("final", "2024-04-01")):
        labelled, older, _ = out[name]
        assert max(labelled.award_date.max(), older.award_date.max()) < pd.Timestamp(start)


def test_every_round_gets_the_same_number_of_unlabelled_tenders(out):
    assert {len(older) for _, older, _ in out.values()} == {2}


def test_the_last_round_answers_the_test_and_the_audit(out):
    assert out["2022"][2].tender_no.tolist() == ["L2"]
    assert out["final"][2].tender_no.tolist() == ["L4", "U11"]


def test_the_last_prompt_is_used_for_every_tender_that_is_not_in_it(d, rest, parts):
    q = questions(parts, pd.concat([d, rest]))
    last = q[q["round"] == "final"]
    assert sorted(last.tender_no) == sorted({*d.tender_no, *rest.tender_no} - {"L0", "L1", "L2", "L3"})
    assert q.job.unique().tolist() == ["2022", "2023", "final", "rest1", "rest2"]
    assert abs((last.job == "rest1").sum() - (last.job == "rest2").sum()) <= 1


def test_the_small_model_is_never_shown_the_answer_to_a_tender_it_predicts(d, rest, parts):
    answers = {name: pd.DataFrame({"services": 0.7, "misc": 0.3}, index=rest.tender_no) for name, *_ in parts}
    newer = pd.concat([d[d.split == "test"].assign(fold="test"), rest[-3:].assign(fold="later")])
    t = lessons(parts, newer, answers)
    learn, ask = t[t.fold == "train"], t[t.fold != "train"]
    assert learn.groupby("round").size().to_dict() == {"2022": 4, "2023": 5, "final": 6}
    assert learn.services.isin([1, 0.7]).all()
    assert ask.tender_no.tolist() == ["L2", "L3", "L4", "U9", "U10", "U11"] and (ask.services == 0).all()
    assert "label" not in t and not set(learn[learn["round"] == "final"].tender_no) & set(newer.tender_no)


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
    labelled = pd.DataFrame({"tender_no": ["a"], "label": ["services"]})
    older = pd.DataFrame({"tender_no": ["b", "c"]})
    proba = pd.DataFrame({"misc": [0.9, 0.2], "services": [0.1, 0.8]}, index=["c", "b"])
    assert targets(labelled, older, proba).tolist() == [[0, 1], [0.2, 0.8], [0.9, 0.1]]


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


def test_llm_answers_are_laid_out_like_the_other_models(d, rest, tmp_path, monkeypatch):
    monkeypatch.setattr(second_version, "OUT", tmp_path)
    jobs = {"2022": ["L2", "U0"], "2023": ["L3"], "final": ["L4", "U11"], "rest1": ["U9"], "rest2": ["U10"]}
    for job, tender_no in jobs.items():
        pd.DataFrame({"tender_no": tender_no, "services": 0.9, "workshop": 0.1}).to_csv(tmp_path / f"answers_{job}.csv", index=False)
    d.loc[0, "label"] = "misc"
    p = second_version.llm(d, rest[-3:])
    assert dict(zip(p.tender_no, p.fold)) == {"L2": "2022", "L3": "2023", "L4": "test", "U9": "later", "U10": "later", "U11": "later"}
    assert (p.pred == "services").all() and (p.proba_misc == 0.1).all()


@pytest.fixture
def newer():
    """Ten newer tenders. The first version is sure about six of them, and four of those six have a label."""
    names = ["T1", "T2", "A1", "A2", "U1", "U2", "T3", "T4", "U3", "U4"]

    def preds(right, sure):
        proba = [0.9 if n in sure else 0.6 for n in names]
        return pd.DataFrame({"tender_no": names, "fold": ["test" if n[0] == "T" else "later" for n in names],
                             "pred": ["x" if n in right else "y" for n in names], "proba_x": proba, "proba_y": [1 - p for p in proba]})

    d = pd.DataFrame({"tender_no": ["T1", "T2", "T3", "T4"], "label": "x", "split": "test"})
    audit = pd.DataFrame({"tender_no": ["A1", "A2"], "category": "x"})
    return d, audit, {"first": preds({"T1", "A1"}, set(names[:6])), "small": preds({"T1", "T2", "A1", "A2"}, {"T1", "A1"}),
                      "main": preds({"T1", "A1", "A2", "T3"}, set(names) - {"T4", "U4"})}


def test_score_weighs_every_labelled_tender_and_reports_all_three(newer):
    choice = {"first": "first", "small": "small", "main": "main", "thresholds": {"small": {"threshold": 0.8}, "main": {"threshold": 0.8}}}
    out = score(*newer, choice, {"merged_into_misc": [], "threshold": {"threshold": 0.8}})
    assert (out["n_newer"], out["n_labelled"]) == (10, 6)
    # a labelled tender counts for 1.5 when the first version was sure of it and for 2 when it was not
    main = out["queue"]["main"]
    assert (main["coverage"], main["n_checked"], main["n_right"]) == (0.8, 5, 4)
    assert main["accuracy"] == pytest.approx((3 * 1.5 + 2) / (4 * 1.5 + 2))
    assert out["queue"]["first"]["accuracy"] == pytest.approx(0.5) and out["queue"]["small"]["accuracy"] == 1
    assert out["all"]["main"]["accuracy"] == pytest.approx(6.5 / 10)
    assert out["gain"]["main"]["accuracy"] == pytest.approx(3.5 / 10)
    assert out["audit_right"] == {"first": 1, "small": 2, "main": 2}
    assert [c["threshold"] for c in out["curve"]["main"]][:2] == [0, 0.01]
    assert out["curve"]["main"][80] == {"threshold": 0.8, "coverage": 0.8, "n_checked": 5, "accuracy": main["accuracy"]}


def test_a_refused_run_is_not_logged_as_an_opening(tmp_path, monkeypatch):
    choice = tmp_path / "frozen.json"  # outside the repo, so never committed
    choice.write_text('{"sha256": {}}')
    monkeypatch.setattr(second_version, "CHOICE", choice)
    monkeypatch.setattr(open_test, "LOG", tmp_path / "opened.log")
    with pytest.raises(SystemExit, match="committed"):
        second_version.score_once()
    assert not (tmp_path / "opened.log").exists()


def test_a_tender_keeps_its_label_and_an_unclear_one_goes_to_review():
    proba = pd.DataFrame({"a": [0.9, 0.9, 0.5], "misc": [0.1, 0.1, 0.5]}, index=["T2", "T3", "T4"])
    out = assign(proba, pd.Series({"T1": "misc", "T2": "unclear"}), threshold=0.8).set_index("tender_no")
    assert out.source.to_dict() == {"T1": "label", "T2": "review", "T3": "automatic", "T4": "review"}
    assert out.category.to_dict() == {"T1": "misc", "T2": "a", "T3": "a", "T4": "a"}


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
