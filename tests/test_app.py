import json
import shutil

import pytest
from streamlit.testing.v1 import AppTest

FILES = ("reports/second/frozen.json", "reports/second/results.json", "app_data/summary.parquet")


@pytest.mark.filterwarnings("ignore")
def test_app_runs_with_or_without_a_model():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value in ("GeBIZ tender categories", "Which tenders still need a person?")


@pytest.fixture
def clone(tmp_path):
    """The app as it is right after cloning: the results are there, the model is not."""
    shutil.copy("app.py", tmp_path)
    shutil.copytree("src", tmp_path / "src")
    for f in FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(json.dumps({"small": "student_x"}))
    return tmp_path


@pytest.mark.filterwarnings("ignore")
def test_app_names_a_model_that_is_too_large_for_the_repo(clone):
    at = AppTest.from_file(str(clone / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert "models/student_x" in at.info[0].value


@pytest.mark.filterwarnings("ignore")
def test_app_names_the_packages_it_needs_instead_of_crashing(clone, monkeypatch):
    import importlib.util
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else find(name, *a))
    (clone / "models/student_x").mkdir(parents=True)
    at = AppTest.from_file(str(clone / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert "torch" in at.info[0].value


def open_page(name=None):
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    return at.switch_page(f"app_pages/{name}.py").run() if name else at


def text(at):
    return " ".join(e.value for kind in ("title", "header", "markdown", "caption") for e in getattr(at, kind)).replace("\u00a0", " ")


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("page, title", [(None, "Which tenders still need a person?"), ("overview", "What does the government tender for?"),
                                         ("accuracy", "How often is the model right?")])
def test_every_page_opens_without_the_model(page, title, monkeypatch):
    import importlib.util
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "torch" else find(name, *a))
    at = open_page(page)
    assert not at.exception
    assert at.title[0].value == title


@pytest.mark.filterwarnings("ignore")
def test_the_counts_follow_the_slider():
    at = open_page()
    assert "**16 of 40**" in text(at) and "**24**" in text(at)
    at.slider[0].set_value(0.79).run()
    assert not at.exception and "**27 of 40**" in text(at)


@pytest.mark.filterwarnings("ignore")
def test_the_setting_and_the_answers_survive_a_visit_to_another_page():
    at = open_page()
    at.slider[0].set_value(0.79).run()
    at.session_state["answers"]["example"][0] = "Services"
    at.switch_page("app_pages/overview.py").run()
    at.switch_page("app_pages/review.py").run()
    assert not at.exception and at.slider[0].value == 0.79 and "1 of" in text(at)


@pytest.mark.filterwarnings("ignore")
def test_an_upload_stays_until_it_is_put_away(monkeypatch):
    import view
    monkeypatch.setattr(view, "model_needs", lambda *a: [])
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.session_state["upload"] = ("mine.csv", b"text\n12\n\"\"\n")  # no usable words, so the model is not asked
    at.run()
    assert not at.exception and "mine.csv" in text(at) and "**0 of 2**" in text(at)
    next(b for b in at.button if b.label == "Back to the example").click().run()
    assert "**16 of 40**" in text(at)


@pytest.mark.filterwarnings("ignore")
def test_the_overview_can_count_money_and_one_agency():
    at = open_page("overview")
    at.segmented_control(key="measure").set_value("value").run()
    assert not at.exception
    at.selectbox(key="agency").set_value("Land Transport Authority").run()
    assert not at.exception and "of 578" in text(at)


@pytest.mark.filterwarnings("ignore")
def test_accuracy_page_does_not_claim_the_target():
    shown = text(open_page("accuracy"))
    assert "89.7%" in shown and "89.9%" in shown and "just short" in shown


@pytest.mark.filterwarnings("ignore")
def test_the_saved_example_answers_come_from_the_frozen_model():
    import pandas as pd
    pytest.importorskip("transformers")
    choice = json.loads(open("reports/second/frozen.json").read())
    from pathlib import Path
    if not Path("models", choice["small"]).is_dir():
        pytest.skip("the model is not here")
    from classifier import load_model
    from text_prep import clean
    d, saved = (pd.read_csv(f"app_data/{f}.csv", index_col="tender_no") for f in ("example", "example_answers"))
    now = load_model(choice["small"], choice["model_sha256"])(d.tender_description.map(clean).tolist())
    assert now[saved.columns].to_numpy() == pytest.approx(saved.to_numpy(), abs=1e-3)
