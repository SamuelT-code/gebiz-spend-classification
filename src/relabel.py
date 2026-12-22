"""Label 40 tenders again, once by me and once by someone else, and measure the agreement.

    python src/relabel.py draw
    python src/relabel.py score
"""
import json
import sys
from pathlib import Path

import pandas as pd

from dataset import SHEET, read_labels
from metrics import kappa

SHEETS = {"same person, two days later": "data/labels/relabel_me.csv", "second person": "data/labels/relabel_other.csv"}


def blank_sheet(d, n, seed):
    return d.sample(n, random_state=seed).assign(category=None, note=None)


def finished(path):
    return Path(path).exists() and pd.read_csv(path).category.notna().all()


def agreement(first, second):
    m = first.merge(second[["tender_no", "category"]], on="tender_no", suffixes=("_first", "_second"), validate="1:1")
    diff = m[m.category_first != m.category_second]
    return kappa(m.category_first, m.category_second), diff[["tender_no", "tender_description", "category_first", "category_second"]]


if __name__ == "__main__":
    first = read_labels(SHEET)
    if sys.argv[1] == "draw":
        for path in SHEETS.values():
            blank_sheet(first, 40, 42).to_csv(path, index=False, mode="x")
        raise SystemExit
    out = {}
    for who, path in SHEETS.items():
        if not finished(path):
            print(f"{path} is not finished, left out")
        else:
            out[who], diff = agreement(first, read_labels(path))
            print(f"\n{who}\n{diff.to_string(index=False)}")
    if not out:
        raise SystemExit(1)
    Path("reports/agreement.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
