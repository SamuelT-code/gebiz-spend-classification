import json
import subprocess

import pandas as pd
import pytest

import open_test
from baseline import tfidf
from choose import sha256
from predictions import build


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny git repo with one frozen file."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "p.csv").write_text("a\n")
    open_test.FROZEN.write_text(json.dumps({"sha256": {"p.csv": sha256("p.csv")}}))

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)

    git("init")
    return git


def test_refuses_uncommitted_or_changed_files(repo, tmp_path):
    with pytest.raises(SystemExit, match="commit"):
        open_test.read_frozen()
    repo("add", "."), repo("commit", "-m", "x")
    assert "sha256" in open_test.read_frozen()
    (tmp_path / "p.csv").write_text("b\n")
    with pytest.raises(SystemExit, match="p.csv"):
        open_test.read_frozen()


def test_opens_once_unless_there_is_a_reason(repo):
    open_test.log_opening(None)
    with pytest.raises(SystemExit, match="--again"):
        open_test.log_opening(None)
    open_test.log_opening("plot labels were wrong")
    assert len(open_test.LOG.read_text().splitlines()) == 2


def test_scores_cover_every_model_and_count_unclear(labelled, tmp_path):
    later = pd.DataFrame({"tender_no": ["L1"], "text": ["road works"]})
    p = build(labelled, later, tfidf(None))
    test_rows = labelled.index[labelled.split == "test"]
    labelled.loc[test_rows[0], "label"] = "unclear"
    frozen = {"models": ["tfidf_plain", "copy"], "main": "copy", "rival": "tfidf_plain", "threshold": {"threshold": 0.0}}
    p[p.fold == "test"][["tender_no", "pred"]].to_csv(tmp_path / "copy__50__42.csv", index=False)
    r = open_test.score(labelled, {"tfidf_plain": p, "copy": p}, frozen, curves=tmp_path)
    assert [(c["model"], c["size"], c["macro_f1"]) for c in r["learning_curve"]] == [("copy", 50, 1.0)]
    n = len(test_rows)
    assert (r["n_test"], r["n_unclear"]) == (n, 1)
    assert r["models"]["copy"]["accuracy"] == 1 and r["gain_over_rival"]["gain"] == 0
    assert r["queue"]["coverage"] == 1 and r["queue"]["accuracy"] == pytest.approx((n - 1) / n)


def test_missing_prediction_is_an_error(labelled):
    p = pd.DataFrame({"tender_no": ["T007"], "fold": "test", "pred": "x", "proba_x": 1.0})
    frozen = {"models": ["m"], "main": "m", "rival": "m", "threshold": {"threshold": 0.5}}
    with pytest.raises(SystemExit, match="m"):
        open_test.score(labelled, {"m": p}, frozen)
