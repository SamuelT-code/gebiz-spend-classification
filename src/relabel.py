"""Label test tenders a second time without seeing the first label, and measure the agreement.

    python src/relabel.py draw
    python src/relabel.py score
"""
import json
import sys
from pathlib import Path

import pandas as pd

from dataset import SHEET, cutoff, read_labels
from metrics import kappa

SECOND = "data/labels/relabel.csv"


def blank_sheet(d, test_from, seed):
    return d[d.award_date >= test_from].sample(frac=1, random_state=seed).assign(category=None, note=None)


def agreement(first, second):
    second = second.dropna(subset="category")
    m = first.merge(second[["tender_no", "category"]], on="tender_no", suffixes=("_first", "_second"), validate="1:1")
    diff = m[m.category_first != m.category_second]
    return kappa(m.category_first, m.category_second), diff[["tender_no", "tender_description", "category_first", "category_second"]]


if __name__ == "__main__":
    first = read_labels(SHEET)
    if sys.argv[1] == "draw":
        blank_sheet(first, cutoff(), 42).to_csv(SECOND, index=False, mode="x")
        raise SystemExit
    second = pd.read_csv(SECOND, dtype=str)
    if second.category.isna().all():
        raise SystemExit(f"Nothing in {SECOND} is labelled yet.")
    out, diff = agreement(first, second)
    print(diff.to_string(index=False))
    Path("reports/agreement.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
