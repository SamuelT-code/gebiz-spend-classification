"""Draw the tenders to label, the same number from each financial year."""
import argparse

import duckdb

from text_prep import clean


def draw_sample(tenders, n, seed, min_words):
    enough = tenders.tender_description.map(clean).str.split().str.len() >= min_words
    pool = tenders[enough].sort_values("tender_no")
    per_year = n // pool.fiscal_year.nunique()
    picked = pool.groupby("fiscal_year").sample(per_year, random_state=seed)
    # shuffled, so labelling habits do not follow the calendar
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    return picked[["tender_no", "award_date", "agency", "tender_description"]].assign(
        category=None, unclear=None, note=None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--min-words", type=int, required=True)
    a = ap.parse_args()
    with duckdb.connect("data/gebiz.duckdb", read_only=True) as con:
        tenders = con.execute("SELECT * FROM tenders").df()
    # mode x: never replace a sheet that may already hold labels
    draw_sample(tenders, a.n, 42, a.min_words).to_csv("data/labels/tenders_to_label.csv", index=False, mode="x")
