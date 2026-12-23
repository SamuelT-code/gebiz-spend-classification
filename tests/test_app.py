import json
import shutil

import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.filterwarnings("ignore")
def test_app_runs_with_or_without_a_model():
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value in ("GeBIZ tender categories", "Which tenders still need a person?")


@pytest.mark.filterwarnings("ignore")
def test_app_names_a_model_that_is_too_large_for_the_repo(tmp_path):
    shutil.copy("app.py", tmp_path)
    shutil.copytree("src", tmp_path / "src")
    for f in ("reports/frozen.json", "reports/test_results.json", "app_data/summary.parquet"):
        (tmp_path / f).parent.mkdir(exist_ok=True)
        (tmp_path / f).write_text(json.dumps({"main": "setfit_x"}))
    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert "models/setfit_x" in at.info[0].value
