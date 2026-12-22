"""Fix the test cutoff as a date before any tender has a label."""
import json

import pandas as pd


def choose_cutoff(dates, share):
    """The date that puts closest to `share` of the rows in the test set."""
    later = dates.value_counts().sort_index(ascending=False).cumsum()
    later = later[later < len(dates)]
    if later.empty:
        raise ValueError("need at least two different dates")
    gap = (later - share * len(dates)).abs()
    return gap[gap == gap.min()].index.min()


if __name__ == "__main__":
    d = pd.read_csv("data/labels/tenders_to_label.csv", parse_dates=["award_date"])
    if d.category.notna().any():
        raise SystemExit("Some tenders already have a label. The cutoff has to come first.")
    cut = choose_cutoff(d.award_date, share=0.25)
    test = int((d.award_date >= cut).sum())
    with open("data/labels/split.json", "x") as f:
        json.dump({"test_from": str(cut.date()), "rule": "award_date >= test_from is test",
                   "n_train": len(d) - test, "n_test": test, "seed": 42}, f, indent=2)
    print(f"test from {cut.date()}: {test} of {len(d)}")
