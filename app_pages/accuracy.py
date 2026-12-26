import json

import altair as alt
import pandas as pd
import streamlit as st

from view import ROOT, TARGET, right

VERSIONS = {"first": "First version", "small": "Small model", "main": "LLM"}
COLOURS = ["#8d93ad", "#2f55cf", "#17286b"]


@st.cache_data
def load():
    choice, results = (json.loads((ROOT / f"reports/second/{f}.json").read_text()) for f in ("frozen", "results"))
    return choice, results, pd.read_csv(ROOT / "app_data/mixups.csv"), pd.read_csv(ROOT / "docs/categories.csv").set_index("category").gebiz_heading


choice, results, mixups, names = load()
queue = {k: results["queue"][choice[k]] for k in VERSIONS}
small, llm = queue["small"], queue["main"]
st.title("How often is the model right?")
short = small["accuracy"] < TARGET and llm["accuracy"] < TARGET
with st.container(key="lead"):
    st.markdown(f"The small model in this app sorts **{small['coverage']:.0%}** of newer tenders on its own, and **{right(small['accuracy'])}** of those answers are right. "
                f"The LLM it learned from needs a GPU. It sorts **{llm['coverage']:.0%}**, with **{right(llm['accuracy'])}** right. "
                + (f"The goal was {TARGET:.0%} right, so both are just short of it." if short else f"The goal was {TARGET:.0%} right."))

curves = pd.concat([pd.DataFrame(results["curve"][choice[k]]).assign(version=v) for k, v in VERSIONS.items()])
curves = curves[curves.n_checked >= 20]  # fewer labels than that make the line jump around
points = pd.DataFrame([{"version": VERSIONS[k], "coverage": q["coverage"], "accuracy": q["accuracy"], "low": q["interval"][0], "high": q["interval"][1],
                        "sorts": f"{q['coverage']:.0%}", "says": right(q["accuracy"]), "span": f"{q['interval'][0]:.0%} to {q['interval'][1]:.0%}"}
                       for k, q in queue.items()])
colour = alt.Color("version:N", title=None, sort=list(VERSIONS.values()), legend=alt.Legend(orient="top", labelFontSize=14, labelLimit=260, symbolType="stroke", symbolStrokeWidth=3),
                   scale=alt.Scale(domain=list(VERSIONS.values()), range=COLOURS))
x = alt.X("coverage:Q", title="Tenders sorted automatically", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", tickCount=5, grid=False, labelFontSize=13, titleFontSize=13))
y = alt.Y("accuracy:Q", title="Of those, right", scale=alt.Scale(domain=[0.7, 1]), axis=alt.Axis(format="%", tickCount=4, labelFontSize=13, titleFontSize=13))
tips = [alt.Tooltip("version", title="Model"), alt.Tooltip("sorts", title="Sorts on its own"), alt.Tooltip("says", title="Right"), alt.Tooltip("span", title="95% interval")]
goal = pd.DataFrame({"accuracy": [TARGET], "coverage": [0], "text": [f"{TARGET:.0%} goal"]})
st.altair_chart((
    alt.Chart(goal).mark_rule(strokeDash=[2, 5], color="#55607f").encode(y=y)
    + alt.Chart(goal).mark_text(align="left", dy=-8, dx=4, fontSize=13, color="#55607f").encode(x=x, y=y, text="text")
    + alt.Chart(curves).mark_line(strokeWidth=2.5, clip=True).encode(x=x, y=y, color=colour, order="coverage:Q")
    + alt.Chart(points).mark_rule(strokeWidth=1.5, opacity=0.6).encode(x=x, y=alt.Y("low:Q"), y2="high:Q", color=colour)
    + alt.Chart(points).mark_point(size=130, filled=True, opacity=1).encode(x=x, y=y, color=colour, tooltip=tips)
).properties(height=360).configure_view(stroke=None), alt="Share of right answers against the share of tenders sorted automatically, for three models")
st.caption(f"Each line shows what happens when a model has to be more or less sure. The dots are the settings chosen before the {results['n_labelled']} labelled tenders were scored, "
           "with their 95% interval.")

a, b = st.columns([3, 2], gap="large")
with a:
    st.header("Where the LLM goes wrong")
    st.markdown(f"{mixups.n.sum()} of its {llm['n_checked']} checked answers were wrong, mostly between two categories that lie close together.")
    say = lambda c: names.get(c, "Too unclear to say").replace(" (with Others)", "")
    st.dataframe(pd.DataFrame({"label": mixups.label.map(say), "pred": mixups.pred.map(say), "n": mixups.n}), hide_index=True, height=246, column_config={
        "label": "It was", "pred": "The LLM said", "n": st.column_config.ProgressColumn("Times", format="%d", min_value=0, max_value=int(mixups.n.max()), width=120)})
with b:
    st.header("What to keep in mind")
    st.markdown("- One person made all the labels, so right means that it agrees with that person's reading of the guide.\n"
                "- The second version was designed after seeing how the first one did on the same test tenders. A new sample would be a stricter check.\n"
                "- Few of the labelled tenders are hard ones, so the estimates are roughest there.")
