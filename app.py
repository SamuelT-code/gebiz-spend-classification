"""Sort tenders into automatic answers and a review queue. Run with: make app"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from classifier import load_model  # noqa: E402
from review_queue import read_upload, triage  # noqa: E402

st.set_page_config(page_title="GeBIZ tender categories", layout="wide")

NEEDED = ["reports/frozen.json", "reports/test_results.json", "app_data/summary.parquet"]
missing = [f for f in NEEDED if not (ROOT / f).exists()]
if not missing:
    # a SetFit model is too large for GitHub, so a fresh clone does not have it
    model_dir = f"models/{json.loads((ROOT / NEEDED[0]).read_text())['main']}"
    missing = [] if (ROOT / model_dir).is_dir() else [model_dir]
if missing:
    st.title("GeBIZ tender categories")
    st.info(f"The model is not ready yet. Missing: {', '.join(missing)}")
    st.stop()


@st.cache_data
def load():
    frozen, results = (json.loads((ROOT / f).read_text()) for f in NEEDED[:2])
    headings = pd.read_csv(ROOT / "docs/categories.csv").set_index("category").gebiz_heading
    return frozen, results, headings, pd.read_parquet(ROOT / NEEDED[2])


@st.cache_resource(show_spinner="Loading the model...")
def model():
    return load_model(frozen["main"], frozen["model_sha256"], ROOT / "models")


frozen, results, headings, summary = load()
primary = st.get_option("theme.primaryColor") or "#1f4bff"
START = frozen["threshold"]["threshold"]


def review():
    st.title("Which tenders still need a person?")
    left, right = st.columns([3, 2], gap="large")
    with left:
        file = st.file_uploader("Upload a CSV with one tender per row", type="csv")
        try:
            d = read_upload(file.getvalue()) if file else pd.read_csv(ROOT / "app_data/example.csv", dtype=str)
        except ValueError as e:
            st.error(str(e))
            return
        columns = list(d.columns)
        guess = max(columns, key=lambda c: d[c].fillna("").str.len().mean())
        column = st.selectbox("Column with the description", columns, index=columns.index(guess))
        if not file:
            st.caption("Showing 40 example tenders. The model was not trained on them.")
    with right:
        t = st.slider("How sure must the model be?", 0.0, 0.99, START, 0.01,
                      help="A tender is automatic when the model's highest probability reaches this value.")
        point = results["curve"][round(100 * t)]
        if point["n_auto"]:
            st.markdown(f"On {results['n_test']} test tenders, this setting answered **{point['coverage']:.0%}** automatically "
                        f"and **{point['accuracy']:.0%}** of those answers agreed with the label.")
        else:
            st.markdown("No test tender reached this setting.")
        low, high = results["queue"]["accuracy_interval"]
        st.caption(f"{START:.2f} was chosen before the test. Its 95% interval for accuracy is {low:.0%} to {high:.0%}."
                   + ("" if frozen["threshold"]["reached"] else " It did not reach the 90% target in cross-validation."))

    out = triage(d, column, model(), t)
    out["category"] = out.category.map(headings).fillna("")
    todo = out[out.decision == "check"].sort_values("confidence", na_position="first")
    done = out[out.decision == "automatic"].sort_values("confidence")
    a, b, c = st.columns(3)
    a.metric("Tenders", f"{len(out):,}")
    b.metric("Automatic", f"{len(done):,}")
    c.metric("To check", f"{len(todo):,}")

    show = {column: st.column_config.TextColumn("Description", width="large"),
            "category": st.column_config.TextColumn("Category"),
            "confidence": st.column_config.ProgressColumn("Confidence", format="%.0f%%", min_value=0, max_value=100)}
    first, second = st.tabs([f"To check ({len(todo)})", f"Automatic ({len(done)})"])
    for tab, rows, empty in ((first, todo, "Nothing to check at this setting."), (second, done, "Nothing is automatic at this setting.")):
        if rows.empty:
            tab.info(empty)
        else:
            tab.dataframe(rows.assign(confidence=100 * rows.confidence), column_config=show, column_order=list(show), hide_index=True, height=420)
    st.download_button("Download all rows as CSV", out.to_csv(index=False).encode("utf-8-sig"), "tenders_sorted.csv", "text/csv", type="primary")


def overview():
    st.title("What does the government tender for?")
    f1, f2, _ = st.columns([2, 3, 2])
    years = sorted(summary.fiscal_year.unique())
    year = f1.selectbox("Financial year", ["All years", *years], format_func=lambda y: y if y == "All years" else f"April {y} to March {y + 1}")
    agency = f2.selectbox("Agency", ["All agencies", *sorted(summary.agency.unique())])
    s = summary.assign(category=summary.category.map(headings))
    s = s[(s.fiscal_year == year) | (year == "All years")]
    s = s[(s.agency == agency) | (agency == "All agencies")]
    if s.empty:
        st.info("This agency awarded no tenders in that year.")
        return
    g = s.assign(sure=(s.source != "review") * s.tenders).groupby("category", as_index=False)[["tenders", "sure", "value_sgd"]].sum()
    g["unsure"] = g.tenders - g.sure
    g["text"] = g.tenders.map("{:,}".format)
    a, b, c = st.columns(3)
    a.metric("Tenders", f"{g.tenders.sum():,}")
    b.metric("Category not certain", f"{g.unsure.sum() / g.tenders.sum():.0%}")
    c.metric("Estimated value", f"S${g.value_sgd.sum() / 1e9:.1f} billion")

    g = g.sort_values("tenders", ascending=False)
    y = alt.Y("category:N", sort=g.category.tolist(), title=None,
              axis=alt.Axis(labelLimit=320, labelFontSize=13, labelOverlap=False, ticks=False, domain=False))
    long = g.melt(["category", "tenders"], ["sure", "unsure"], "kind", "n").replace({"kind": {"sure": "Automatic or labelled", "unsure": "Needs checking"}})
    bars = alt.Chart(long).mark_bar(height=18).encode(
        y=y, x=alt.X("n:Q", title="Tenders", axis=alt.Axis(tickCount=5)),
        color=alt.Color("kind:N", title=None, legend=alt.Legend(orient="top", labelLimit=300, labelFontSize=13), scale=alt.Scale(range=[primary, "#c3c6d1"])),
        order=alt.Order("kind:N"), tooltip=["category", "kind", alt.Tooltip("n", title="tenders", format=",")])
    total = alt.Chart(g).mark_text(align="left", dx=6, fontSize=13).encode(y=y, x="tenders:Q", text="text")
    st.altair_chart((bars + total).properties(height=alt.Step(30)))
    with st.expander("Table"):
        st.dataframe(g, hide_index=True, column_order=["category", "tenders", "unsure", "value_sgd"], column_config={
            "category": "Category", "tenders": "Tenders", "unsure": "Needs checking",
            "value_sgd": st.column_config.NumberColumn("Estimated value (S$)", format="localized")})
    st.caption("Value only counts tenders of S$90,000 or more, because many smaller totals are unit prices. Treat it as an estimate.")


st.navigation([st.Page(review, title="Review queue", default=True), st.Page(overview, title="Overview")], position="top").run()
accessed = json.loads((ROOT / "data/SOURCE.json").read_text())["accessed_at"][:10]
st.caption(f"Contains information from Government Procurement via GeBIZ accessed on {accessed} from data.gov.sg which is made available "
           "under the terms of the Singapore Open Data Licence version 1.0 https://data.gov.sg/open-data-licence. "
           "Not affiliated with the Ministry of Finance or GeBIZ.")
