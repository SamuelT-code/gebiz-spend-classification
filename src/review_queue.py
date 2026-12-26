"""Split a list of descriptions into automatic answers and rows a person has to check."""
import io

import pandas as pd

from text_prep import clean

MAX_ROWS = 2000
ADDED = ["category", "next_guess", "confidence", "decision"]


def read_upload(data):
    if not data.strip():
        raise ValueError("The file is empty.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")  # what older Excel versions write
    try:
        d = pd.read_csv(io.StringIO(text), dtype=str)
    except pd.errors.ParserError as e:
        raise ValueError("This does not look like a CSV file.") from e
    if d.empty:
        raise ValueError("The file has a header but no rows.")
    if len(d) > MAX_ROWS:
        raise ValueError(f"The file has {len(d):,} rows. The limit here is {MAX_ROWS:,}.")
    names = []
    for c in d.columns:
        name = c
        while name in [*ADDED, "checked", *names] or (name != c and name in d.columns):
            name += "_original"
        names.append(name)
    return d.set_axis(names, axis=1)


def triage(d, column, predict, threshold):
    text = d[column].fillna("").map(clean)
    usable = text.str.split().str.len() >= 2
    out = d.assign(category="", next_guess="", confidence=float("nan"), decision="check")
    if usable.any():
        proba = predict(text[usable].tolist())
        order = proba.columns.to_numpy()[proba.to_numpy().argsort(axis=1, kind="stable")[:, ::-1][:, :2]]
        out.loc[usable, "category"], out.loc[usable, "next_guess"] = order[:, 0], order[:, 1]
        out.loc[usable, "confidence"] = proba.max(axis=1).to_numpy()
        out.loc[out.confidence >= threshold, "decision"] = "automatic"
    return out


def keep_edits(answers, shown, edits):
    """Move the edits of the table into answers, by row of the file. shown holds the (row, category) pairs of the table.
    True when the table has to start afresh, because it would go on showing an edit that does not count."""
    stale = False
    for at, change in edits.items():
        row, category = shown[at]
        if change.get("checked") is False:
            answers.pop(row, None)
            stale = True
        elif change.get("category", category):
            answers[row] = change.get("category", category)
        else:
            stale = True
    return stale


def settle(out, answers):
    """A person's answer replaces the model's, whatever the threshold is."""
    out = out.copy()
    out.loc[list(answers), "category"] = list(answers.values())
    out.loc[list(answers), "decision"] = "checked"
    return out
