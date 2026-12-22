import pytest
from streamlit.testing.v1 import AppTest


@pytest.mark.filterwarnings("ignore")
def test_app_runs_with_or_without_a_model():
    at = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value in ("GeBIZ tender categories", "Which tenders still need a person?")
