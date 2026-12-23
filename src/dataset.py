"""The labelled tenders with their split, financial year and cleaned text."""
import json

import pandas as pd

from text_prep import clean

SHEET, SPLIT = "data/labels/tenders.csv", "data/labels/split.json"
CATEGORIES = "docs/categories.csv"
MIN_LABELS = 15


def small_classes(labels, min_labels=MIN_LABELS):
    n = labels[labels != "unclear"].value_counts()
    return sorted(set(n.index[n < min_labels]) - {"misc"})


def merge_small(labels, min_labels=MIN_LABELS):
    return labels.where(~labels.isin(small_classes(labels, min_labels)), "misc")


def cutoff(split=SPLIT):
    with open(split) as f:
        return pd.Timestamp(json.load(f)["test_from"])


def read_labels(sheet):
    d = pd.read_csv(sheet, dtype=str, parse_dates=["award_date"])
    known = set(pd.read_csv(CATEGORIES).category) | {"unclear"}
    bad = ~d.category.isin(known)
    if bad.any():
        raise SystemExit(f"{bad.sum()} rows in {sheet} have no valid category, first: {d.tender_no[bad].iloc[0]}")
    return d


def load(sheet=SHEET, split=SPLIT):
    d = read_labels(sheet)
    d["label"] = merge_small(d.category)
    d["text"] = d.tender_description.map(clean)
    d["fiscal_year"] = d.award_date.dt.year - (d.award_date.dt.month < 4)
    d["split"] = (d.award_date >= cutoff(split)).map({True: "test", False: "train"})
    return d


def folds(d):
    """Expanding window: each year is predicted by a model trained on the years before it."""
    train = d[d.split == "train"]
    for year in sorted(train.fiscal_year.unique())[1:]:
        before = train[(train.fiscal_year < year) & (train.label != "unclear")]
        yield str(year), before, train[train.fiscal_year == year]


def unlabelled(raw="data/raw/gebiz.csv", sheet=SHEET):
    """Every tender that was not drawn for labelling."""
    d = pd.read_csv(raw, dtype=str).drop_duplicates("tender_no")
    d["award_date"] = pd.to_datetime(d.award_date, format="%d/%m/%Y")
    d = d[~d.tender_no.isin(pd.read_csv(sheet, dtype=str).tender_no)].sort_values("tender_no")
    return d.assign(text=d.tender_description.map(clean))[["tender_no", "award_date", "agency", "tender_description", "text"]]


def later_tenders(raw="data/raw/gebiz.csv", sheet=SHEET, split=SPLIT):
    """The unlabelled tenders awarded since the cutoff."""
    d = unlabelled(raw, sheet)
    return d[d.award_date >= cutoff(split)]
