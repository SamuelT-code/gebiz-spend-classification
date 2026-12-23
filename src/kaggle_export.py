"""Collect what a Kaggle GPU run needs in one flat folder, without the labels of the test tenders.

    python src/kaggle_export.py "llm" "train setfit_mpnet_20" "curve setfit_mpnet_20"
    python src/kaggle_export.py "second final" "second 2024" "second 2023" "second 2022"
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

import teacher
from dataset import CATEGORIES, SHEET, cutoff, later_tenders, load, unlabelled
from text_prep import clean

OUT = Path("data/kaggle/data")
CODE = ["src/dataset.py", "src/predictions.py", "src/text_prep.py", "src/neural.py", "src/llm.py",
        "src/teacher.py", "src/student.py", CATEGORIES, "requirements-models.txt"]


def hide_test_labels(d):
    d = d.assign(label=d.label.where(d.split != "test", ""))
    return d[["tender_no", "tender_description", "text", "label", "fiscal_year", "split"]]



def write_questions(d, rest, audit, folder):
    guide, categories, parts = Path("docs/labelling_guide.md").read_text(), pd.read_csv(CATEGORIES), []
    for name, labelled, older, ask in teacher.rounds(d, rest, audit, cutoff()):
        (folder / f"prompt_{name}.txt").write_text(teacher.shared_prompt(guide, categories, labelled))
        both = pd.concat([older.assign(kind="older"), ask.assign(kind="ask")])
        parts.append(both[["kind", "tender_no", "text"]].assign(round=name, question=[teacher.question(t) for t in both.itertuples()]))
    pd.concat(parts).to_csv(folder / "questions.csv", index=False)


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
    if any(j.startswith("second") for j in jobs):
        audit = pd.read_csv("data/labels/audit.csv", dtype=str)
        write_questions(load(), unlabelled(), audit.assign(text=audit.tender_description.map(clean)), OUT)
    (OUT / "jobs.txt").write_text("\n".join(jobs) + "\n")
    print("\n".join(f"{f.name}  {f.stat().st_size / 1e3:.0f} kB" for f in sorted(OUT.iterdir())))
