"""Sort tenders into automatic answers and a review queue. Run with: make app"""
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from view import FILES, model_needs  # noqa: E402

st.set_page_config(page_title="GeBIZ tender categories", page_icon=":material/sailing:", layout="wide")

missing = [f for f in FILES if not (ROOT / f).exists()]
if missing:
    if FILES[0] not in missing:
        missing += model_needs(json.loads((ROOT / FILES[0]).read_text())["small"], ROOT)
    st.title("GeBIZ tender categories")
    st.info(f"The app is not ready yet. Missing: {', '.join(missing)}")
    st.stop()

st.html(ROOT / "app_data/style.css")
pages = [
    st.Page("app_pages/review.py", title="Review queue", default=True),
    st.Page("app_pages/overview.py", title="Overview"),
    st.Page("app_pages/accuracy.py", title="How often it is right"),
]
page = st.navigation(pages, position="hidden")
with st.container(horizontal=True, vertical_alignment="center", gap="small", key="nav"):
    with st.container(key="brand", width="content"):
        st.markdown("**Tender categories**", width="content")
    for p in pages:
        with st.container(key="here" if p.title == page.title else None, width="content"):
            st.page_link(p)
page.run()

accessed = json.loads((ROOT / "data/SOURCE.json").read_text())["accessed_at"][:10]
with st.container(key="foot"):
    st.caption(f"Contains information from Government Procurement via GeBIZ accessed on {accessed} from data.gov.sg which is made available "
               "under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence. "
               "Not affiliated with the Ministry of Finance or GeBIZ.")
