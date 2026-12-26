import pandas as pd
import streamlit as st

from drawing import show_bars, show_city
from view import ROOT, amounts, label, lead, years

ORDER = ["transport", "admin_training", "it_telecom", "construction", "services", "facilities", "medical_lab", "misc"]
UNITS = {"tenders": "Number of tenders", "value": "Estimated value"}


@st.cache_data
def load():
    return pd.read_csv(ROOT / "docs/categories.csv").set_index("category").gebiz_heading, pd.read_parquet(ROOT / "app_data/summary.parquet")


def ranked(g, by, measure, key):
    show_bars(g.assign(name=g[by], text=g.amount.map(lambda v: label(v, measure))), key)


names, summary = load()
st.title("What does the government tender for?")
words = st.container(key="lead")
f1, f2, f3 = st.columns([2, 3, 3], vertical_alignment="bottom")
year = f1.selectbox("Financial year", ["All years", *sorted(summary.fiscal_year.unique())], key="year",
                    format_func=lambda y: y if y == "All years" else f"April {y} to March {y + 1}")
agency = f2.selectbox("Agency", ["All agencies", *sorted(summary.agency.unique())], key="agency")
measure = f3.segmented_control("A building is as tall as its", list(UNITS), default="tenders", required=True, format_func=UNITS.get, key="measure")
of_agency = summary[(summary.agency == agency) | (agency == "All agencies")]
s = of_agency[(of_agency.fiscal_year == year) | (year == "All years")]
if s.empty:
    words.markdown("This agency awarded no tenders in that year. Pick another year.")
else:
    n = amounts(s, "tenders")
    words.markdown(f"{lead(s, names)} The model was not certain about {1 - n.sure.sum() / n.amount.sum():.0%} of the tenders, the open part of each building.")
    g = amounts(s, measure).set_index("category").reindex(ORDER, fill_value=0).reset_index()
    show_city(g.assign(name=g.category.map(names).str.replace(" (with Others)", ""),
                       text=g.amount.map(lambda v: label(v, measure))), measure)

    st.caption("Filled is certain, open needs checking, in the town and in the bars below.")
    a, b = st.columns([3, 2], gap="large") if agency == "All agencies" else (None, st.container())
    if a:
        with a:
            st.header("Who buys the most")
            ranked(amounts(s, measure, "agency").head(8), "agency", measure, "agencies")
    with b:
        st.header("Year by year")
        per_year = amounts(of_agency, measure, "fiscal_year").sort_values("fiscal_year")
        ranked(per_year.assign(year=per_year.fiscal_year.map(years)), "year", measure, "years")
    with st.expander("Table"):
        t, v = amounts(s, "tenders"), amounts(s, "value").set_index("category").amount
        st.dataframe(t.assign(unsure=t.amount - t.sure, value=t.category.map(v), category=t.category.map(names)), hide_index=True,
                     column_order=["category", "amount", "unsure", "value"], column_config={
                         "category": "Category", "amount": st.column_config.NumberColumn("Tenders", format="localized"), "unsure": "Needs checking",
                         "value": st.column_config.NumberColumn("Estimated value (S$)", format="localized")})
    st.caption("These categories come from the larger LLM. The review page uses a small model that runs on a normal computer. "
               "Value only counts tenders of S$90,000 or more, because many smaller totals are unit prices. Treat it as an estimate.")
