import copy

import pandas as pd
import pytest

import report
import verify

MODEL = {"macro_f1": 0.612, "low": 0.5, "high": 0.71, "accuracy": 0.7}
RESULTS = {"n_test": 100, "n_unclear": 6, "models": {"majority": MODEL, "tfidf_plain": MODEL, "emb": {**MODEL, "macro_f1": 0.7}},
           "gain_over_rival": {"gain": 0.088, "low": 0.01, "high": 0.16},
           "queue": {"threshold": 0.62, "coverage": 0.55, "n_auto": 55, "accuracy": 0.9091,
                     "coverage_interval": [0.45, 0.65], "accuracy_interval": [0.83, 0.98]}}
FROZEN = {"main": "emb", "rival": "tfidf_plain", "threshold": {"reached": True}}
CURVE = [{"model": "emb", "size": n, "seed": 42, "macro_f1": 0.5} for n in (200, 299)]
CHOICE = {"first": "emb", "small": "student_10", "main": "llm"}
SECOND = {"n_newer": 2920, "n_labelled": 250,
          "queue": {n: {"coverage": c, "n_checked": 200, "n_right": 180, "accuracy": a, "interval": [a - 0.06, a + 0.04]}
                    for n, c, a in (("emb", 0.81, 0.83), ("student_10", 0.44, 0.93), ("llm", 0.92, 0.911))},
          "all": {n: {"accuracy": a, "interval": [a - 0.05, a + 0.05]} for n, a in (("emb", 0.75), ("student_10", 0.79), ("llm", 0.88))},
          "test": {n: {**MODEL, "macro_f1": f} for n, f in (("emb", 0.68), ("student_10", 0.7), ("llm", 0.84))},
          "audit_right": {"emb": 131, "student_10": 133, "llm": 139}}


def test_headline_has_both_intervals_and_the_count():
    s = report.headline(RESULTS, FROZEN)
    for part in ("55%", "45% to 65%", "91%", "83% to 98%", "55 of 100"):
        assert part in s
    assert "met" in s and "agreed with the label" in s


@pytest.mark.parametrize("accuracy, reached, say", [(0.80, True, "missed"), (0.80, False, "missed"), (0.95, False, "did not reach")])
def test_headline_admits_a_missed_target(accuracy, reached, say):
    r = copy.deepcopy(RESULTS)
    r["queue"]["accuracy"] = accuracy
    assert say in report.headline(r, {**FROZEN, "threshold": {"reached": reached}})


def test_labels_say_who_made_them_but_not_how_fast(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = {**RESULTS, "learning_curve": [{"model": "emb", "size": n, "seed": 42, "macro_f1": 0.5} for n in (50, 100)]}
    times = tmp_path / "data/labels/tenders_times.csv"
    times.parent.mkdir(parents=True)
    times.write_text("tender_no,seconds\n" + "".join(f"T{i},20\n" for i in range(400)))
    for text in report.blocks(r, FROZEN):
        assert "One person labelled the 400 tenders by hand" in text
        assert "seconds" not in text and "hours" not in text


def test_second_labels_are_reported_once_they_exist(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = {**RESULTS, "learning_curve": [{"model": "emb", "size": n, "seed": 42, "macro_f1": 0.5} for n in (50, 100)]}
    assert "second time" not in report.blocks(r, FROZEN)[0]
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/agreement.json").write_text('{"n": 40, "agreement": 0.85, "kappa": 0.81, "low": 0.68, "high": 0.93}')
    for text in report.blocks(r, FROZEN):
        assert "40 of the test tenders were labelled a second time" in text and "0.81" in text


def test_gain_is_only_claimed_when_the_interval_is_above_zero():
    assert "higher" in report.gain(RESULTS, FROZEN)
    r = copy.deepcopy(RESULTS)
    r["gain_over_rival"]["low"] = -0.02
    assert "not shown" in report.gain(r, FROZEN)


def test_fill_replaces_only_the_block_and_is_repeatable():
    text = f"top\n{report.START}\nold\n{report.END}\nbottom\n"
    once = report.fill(text, "new")
    assert once == f"top\n{report.START}\nnew\n{report.END}\nbottom\n" == report.fill(once, "new")
    with pytest.raises(SystemExit, match="marker"):
        report.fill("no markers", "new")


def test_verify_names_the_value_that_differs():
    assert verify.differences(RESULTS, copy.deepcopy(RESULTS)) == []
    other = copy.deepcopy(RESULTS)
    other["queue"]["accuracy"] = 0.95
    other["models"]["emb"]["low"] += 1e-12  # rounding noise is fine
    assert verify.differences(RESULTS, other) == ["queue.accuracy: 0.9091 became 0.95"]


def test_verify_stops_when_a_saved_result_does_not_reproduce(tmp_path, capsys):
    saved = tmp_path / "results.json"
    saved.write_text('{"accuracy": 0.9}')
    verify.check(saved, {"accuracy": 0.9})
    assert "reproduces" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="accuracy: 0.9 became 0.8"):
        verify.check(saved, {"accuracy": 0.8})


def test_both_versions_are_reported_with_the_second_one_first(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = {**RESULTS, "learning_curve": CURVE}
    readme, summary = report.blocks(r, FROZEN, SECOND, CHOICE)
    for text in (readme, summary):
        assert text.index("sorts 92% on its own") < text.index("On 100 test tenders")
        assert "2,920" in text and "85% to 95%" in text
    for part in ("| Sorted on its own | 81% | 44% | 92% |", "| Right, of those | 83% (77% to 87%) |", "139", "131", "299", "second time"):
        assert part in readme


@pytest.mark.parametrize("accuracy, low, say", [(0.88, 0.80, "misses the 90% target"), (0.92, 0.85, "but the interval"), (0.96, 0.91, "meets the 90% target.")])
def test_second_headline_says_if_the_target_was_met(accuracy, low, say):
    s = copy.deepcopy(SECOND)
    s["queue"]["llm"].update(accuracy=accuracy, interval=[low, 0.99])
    assert say in report.second_headline(s, CHOICE)


def test_a_near_miss_is_not_rounded_up_to_the_target():
    s = copy.deepcopy(SECOND)
    s["queue"]["llm"].update(accuracy=0.8991, interval=[0.85, 0.944])
    text = report.second_headline(s, CHOICE)
    assert "about 89.9% of those answers" in text and "just short of the 90% target" in text
    assert "89.9% (85% to 94%)" in report.second_table({"learning_curve": CURVE}, s, CHOICE)


def test_second_headline_says_what_both_versions_are():
    text = report.second_headline(SECOND, CHOICE)
    assert "open-weights LLM" in text and "a small model trained on the same labels" in text


def test_first_version_grew_surer_than_it_was_right():
    d = pd.DataFrame({"tender_no": list("abcdef"), "label": "x"})
    p = pd.DataFrame({"tender_no": list("abcdefg"), "fold": ["2022", "2022", "2023", "2023", "test", "test", "later"], "pred": list("xyxxxyx"),
                      "proba_x": [0.7, 0.3, 0.8, 0.8, 0.9, 0.1, 1.0], "proba_y": [0.3, 0.7, 0.2, 0.2, 0.1, 0.9, 0.0]})
    text = report.surer(d, p)
    assert "0.70 and 0.80 in the validation years and 0.90 on the test tenders" in text
    assert "50% and 100%, then 50%" in text


def test_misses_name_the_two_most_common_mix_ups():
    newer = pd.DataFrame({"tender_no": range(8), "label": list("aaabbcaa")})
    p = pd.DataFrame({"tender_no": range(8), "fold": "later", "pred": list("bbbaaaab"), "proba_a": [0.1] * 3 + [0.9] * 4 + [0.5], "proba_b": [0.9] * 3 + [0.1] * 4 + [0.5]})
    text = report.misses(newer, p, 0.8, {"a": "Construction", "b": "Services", "c": "Transportation"})
    # the last answer is wrong too, but not automatic
    assert "6 were wrong" in text
    assert "Construction taken for Services (3) and Services taken for Construction (2)" in text and "Transportation" not in text
