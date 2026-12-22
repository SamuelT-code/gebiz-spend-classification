"""Split a list of descriptions into automatic answers and rows a person has to check."""
import io

import pandas as pd

from text_prep import clean

MAX_ROWS = 2000
ADDED = ["category", "confidence", "decision"]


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
    return d.rename(columns={c: f"{c}_original" for c in ADDED})


def triage(d, column, predict, threshold):
    text = d[column].fillna("").map(clean)
    usable = text.str.split().str.len() >= 2
    out = d.assign(category="", confidence=float("nan"), decision="check")
    if usable.any():
        proba = predict(text[usable].tolist())
        out.loc[usable, "category"] = proba.idxmax(axis=1).to_numpy()
        out.loc[usable, "confidence"] = proba.max(axis=1).to_numpy()
        out.loc[out.confidence >= threshold, "decision"] = "automatic"
    return out
