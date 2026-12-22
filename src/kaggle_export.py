"""Collect what a Kaggle GPU run needs in one flat folder, without the labels of the test tenders.

    python src/kaggle_export.py "llm" "train setfit_mpnet_20" "curve setfit_mpnet_20"
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

from dataset import CATEGORIES, SHEET, later_tenders, load

OUT = Path("data/kaggle/data")
CODE = ["src/dataset.py", "src/predictions.py", "src/text_prep.py", "src/neural.py", "src/llm.py", CATEGORIES, "requirements-models.txt"]


def hide_test_labels(d):
    d = d.assign(label=d.label.where(d.split != "test", ""))
    return d[["tender_no", "tender_description", "text", "label", "fiscal_year", "split"]]


if __name__ == "__main__":
    jobs = sys.argv[1:]
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for f in CODE:
        shutil.copy(f, OUT)
    pd.read_csv(SHEET, dtype=str)[["tender_no", "tender_description"]].to_csv(OUT / "descriptions.csv", index=False)
    if any(j != "llm" for j in jobs):
        hide_test_labels(load()).to_csv(OUT / "tenders.csv", index=False)
        later_tenders()[["tender_no", "text"]].to_csv(OUT / "later.csv", index=False)
    (OUT / "jobs.txt").write_text("\n".join(jobs) + "\n")
    print("\n".join(f"{f.name}  {f.stat().st_size / 1e3:.0f} kB" for f in sorted(OUT.iterdir())))
