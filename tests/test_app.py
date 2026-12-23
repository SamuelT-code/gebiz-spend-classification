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
