"""Collect what a Kaggle GPU run needs in one flat folder, without the labels of the test tenders.

    python src/kaggle_export.py "llm" "train setfit_mpnet_20" "curve setfit_mpnet_20"
    python src/kaggle_export.py "answers 2022" "answers 2023" "answers 2024" "answers final" "answers rest1" "answers rest2"
    python src/kaggle_export.py "student 5" "student 10" "student 20"
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

import student
import teacher
from dataset import CATEGORIES, SHEET, cutoff, later_tenders, load, unlabelled

OUT = Path("data/kaggle/data")
CODE = ["src/dataset.py", "src/predictions.py", "src/text_prep.py", "src/neural.py", "src/llm.py",
        "src/teacher.py", "src/student.py", CATEGORIES, "requirements-models.txt"]


def hide_test_labels(d):
    d = d.assign(label=d.label.where(d.split != "test", ""))
    return d[["tender_no", "tender_description", "text", "label", "fiscal_year", "split"]]


def write_questions(parts, everything, folder):
    guide, categories = Path("docs/labelling_guide.md").read_text(), pd.read_csv(CATEGORIES)
    for name, labelled, *_ in parts:
        (folder / f"prompt_{name}.txt").write_text(teacher.shared_prompt(guide, categories, labelled))
    teacher.questions(parts, everything).to_csv(folder / "questions.csv", index=False)


def write_lessons(d, parts, folder):
    answers = {name: pd.read_csv(teacher.OUT / f"answers_{name}.csv", index_col="tender_no") for name, *_ in parts}
    newer = pd.concat([d[d.split == "test"].assign(fold="test"), later_tenders().assign(fold="later")])
    student.lessons(parts, newer, answers).to_csv(folder / "lessons.csv", index=False)


if __name__ == "__main__":
    jobs = sys.argv[1:]
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for f in CODE:
        shutil.copy(f, OUT)
    pd.read_csv(SHEET, dtype=str)[["tender_no", "tender_description"]].to_csv(OUT / "descriptions.csv", index=False)
    if any(j.startswith(("train", "curve")) for j in jobs):
        hide_test_labels(load()).to_csv(OUT / "tenders.csv", index=False)
        later_tenders()[["tender_no", "text"]].to_csv(OUT / "later.csv", index=False)
    if any(j.startswith(("answers", "student")) for j in jobs):
        d, rest = load(), unlabelled()
        audit = rest[rest.tender_no.isin(pd.read_csv("data/labels/audit.csv").tender_no)]
        parts = list(teacher.rounds(d, rest, audit, cutoff()))
        write_questions(parts, pd.concat([d, rest]), OUT)
        if any(j.startswith("student") for j in jobs):
            write_lessons(d, parts, OUT)
    (OUT / "jobs.txt").write_text("\n".join(jobs) + "\n")
    print("\n".join(f"{f.name}  {f.stat().st_size / 1e3:.0f} kB" for f in sorted(OUT.iterdir())))
