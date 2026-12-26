import hashlib
import json

import pandas as pd
import streamlit as st

from drawing import show_river
from review_queue import keep_edits, read_upload, settle, triage
from text_prep import clean
from view import ROOT, model_needs, right


@st.cache_data
def load():
    choice, results = (json.loads((ROOT / f"reports/second/{f}.json").read_text()) for f in ("frozen", "results"))
    example, saved = (pd.read_csv(ROOT / f"app_data/{f}.csv") for f in ("example", "example_answers"))
    saved = saved.drop(columns="tender_no").set_axis(example.tender_description.map(clean))
    return choice, results, pd.read_csv(ROOT / "docs/categories.csv").set_index("category"), example, saved


@st.cache_resource(show_spinner="Loading the model...")
def model():
    from classifier import load_model
    return load_model(SMALL, choice["model_sha256"], ROOT / "models")


@st.cache_data(max_entries=4, show_spinner="Sorting the tenders...")
def ask(texts):
    return model()(texts)


choice, results, categories, example, saved = load()
SMALL = choice["small"]
START, needs = choice["thresholds"][SMALL]["threshold"], model_needs(SMALL)
names = categories.gebiz_heading[saved.columns]


def remembered(name, default):
    """Streamlit forgets a widget when its page closes, so its value is kept next to it."""
    st.session_state.setdefault(name, st.session_state.get(f"kept {name}", default))
    return name


def put_away():
    if not st.session_state.get("file"):
        st.session_state.pop("upload", None)


def pick_tenders():
    file = st.file_uploader("Your own tenders, a CSV with one per row", type="csv", disabled=bool(needs), key="file", on_change=put_away)
    if file:
        st.session_state["upload"] = file.name, file.getvalue()
    if needs:
        st.info(f"This copy shows the example only. To sort a file of your own it needs {' and '.join(needs)}.")
    if "upload" not in st.session_state:
        st.caption("Now showing 40 newer tenders. The model did not learn from them.")
        return example, "tender_description", lambda texts: saved.loc[texts], "example"
    name, data = st.session_state["upload"]
    if not file:
        st.caption(f"Still showing {name}.")
        st.button("Back to the example", on_click=st.session_state.pop, args=("upload",))
    d = read_upload(data)
    source = hashlib.sha256(data).hexdigest()
    guess = max(d.columns, key=lambda c: d[c].fillna("").str.len().mean())
    column = st.selectbox("Column with the description", d.columns, key=remembered(f"column {source}", guess))
    st.session_state[f"kept column {source}"] = column
    return d, column, ask, f"{source} {column}"


def tall(rows):
    return min(420, 35 * len(rows) + 38)


def share_right(t):
    point, q = results["curve"][SMALL][round(100 * t)], results["queue"][SMALL]
    if not point["n_checked"]:
        return st.markdown("No labelled tender reaches this setting.")
    st.markdown(f"Of the {results['n_newer']:,} tenders awarded after the ones it learned from, the model sorts **{point['coverage']:.0%}** "
                f"on its own at this setting. About **{right(point['accuracy'])}** of those answers are right.")
    low, high = q["interval"]
    st.caption(f"Estimated from {results['n_labelled']} labelled tenders. {START:.2f} was chosen before they were scored, "
               f"and there the 95% interval is {low:.0%} to {high:.0%}.")


def save(answers, shown, key):
    if keep_edits(answers, shown, st.session_state[key]["edited_rows"]):
        st.session_state["fresh"] += 1


def review():
    st.title("Which tenders still need a person?")
    words, picture = st.container(key="lead"), st.container()
    left, side = st.columns([3, 2], gap="large")
    with left:
        t = st.slider("How sure must the model be?", 0.0, 0.99, step=0.01, key=remembered("sure", START),
                      help="A tender is sorted automatically when the model's highest probability reaches this value.")
        st.session_state["kept sure"] = t
        share_right(t)
    with side:
        try:
            d, column, predict, source = pick_tenders()
        except ValueError as e:
            return st.error(str(e))

    answers = st.session_state.setdefault("answers", {}).setdefault(source, {})
    out = triage(d, column, predict, t)
    out = out.assign(**{c: out[c].map(names).fillna("") for c in ("category", "next_guess")})
    out = settle(out, answers)
    done, queue = out[out.decision == "automatic"], out[out.decision != "automatic"]
    with picture:
        each = show_river(out, column)
    with words:
        st.markdown(f"GeBIZ is where Singapore's public agencies post their tenders. A model reads each description and sorts **{len(done):,}\u00a0of\u00a0{len(out):,}** "
                    f"on its own. **{len(queue):,}** {'goes' if len(queue) == 1 else 'go'} to a person. "
                    + ("Each boat is one tender." if each == 1 else f"Each boat stands for about {each} tenders."))

    rest = [c for c in d.columns if c != column]
    show = {column: st.column_config.TextColumn("Description", width=400), "next_guess": st.column_config.TextColumn("Second guess", width=190),
            "confidence": st.column_config.ProgressColumn("How sure", format="%.0f%%", min_value=0, max_value=100, width=130),
            "tender_no": "Tender no.", "agency": "Agency"}
    first, second = st.tabs([f"For a person ({len(queue):,})", f"Sorted automatically ({len(done):,})"])
    with first:
        if queue.empty:
            st.info("Nothing to check at this setting.")
        else:
            rows = queue.sort_values("confidence", na_position="first")
            st.markdown(f"Least certain first. Pick another category if it is wrong, tick the row if it is right. **{len(answers.keys() & set(rows.index))} of {len(rows):,}** checked.")
            if rows.category.eq("").any():
                st.caption("A row without a category has too few words for the model. Pick one for it.")
            fresh = st.session_state.setdefault("fresh", 0)
            key = f"queue {source} {t} {fresh}"
            shown = list(zip(rows.index, rows.category))
            st.data_editor(rows.assign(checked=rows.decision == "checked", confidence=100 * rows.confidence), key=key, hide_index=True, height=tall(rows),
                           column_order=["checked", column, "category", "next_guess", "confidence", *rest],
                           disabled=[c for c in rows.columns if c != "category"],
                           column_config={**show, "checked": st.column_config.CheckboxColumn("Checked", width=105),
                                          "category": st.column_config.SelectboxColumn("Category", options=sorted(names), required=True, width=190)},
                           on_change=save, args=(answers, shown, key))
    with second:
        if done.empty:
            st.info("Nothing is automatic at this setting.")
        else:
            rows = done.sort_values("confidence")
            st.markdown("Least certain first, so a quick look at the top finds most mistakes.")
            st.dataframe(rows.assign(confidence=100 * rows.confidence), hide_index=True, height=tall(rows), column_order=[column, "category", "confidence", *rest],
                         column_config={**show, "category": st.column_config.TextColumn("Category", width=190)})
    st.download_button("Download all rows as CSV", out.to_csv(index=False).encode("utf-8-sig"), "tenders_sorted.csv", "text/csv", type="primary")
    with st.expander("What belongs in each category"):
        guide = categories.loc[names.index].sort_values("gebiz_heading")
        st.dataframe(guide, hide_index=True, row_height=64, column_order=["gebiz_heading", "gebiz_subcategories"], column_config={
            "gebiz_heading": st.column_config.TextColumn("Category", width=220), "gebiz_subcategories": st.column_config.TextColumn("What GeBIZ lists under it", width=820)})
        merged = categories.gebiz_heading[~categories.index.isin(names.index)]
        st.caption(f"Miscellaneous also holds {', '.join(merged[:-1])} and {merged.iloc[-1]}, because too few tenders were labelled with those.")


review()
