"""Give every tender its final category: the hand label if it has one, else the answer of the second version."""
import pandas as pd

from dataset import load
from open_test import read_frozen
from predictions import final_train
from second_version import CHOICE, read_answers


def assign(proba, labels, threshold):
    known = labels[labels != "unclear"]
    p = proba[~proba.index.isin(known.index)]
    out = pd.DataFrame({"category": p.idxmax(axis=1), "confidence": p.max(axis=1), "source": "review"})
    out.loc[(out.confidence >= threshold) & ~out.index.isin(labels.index), "source"] = "automatic"
    hand = pd.DataFrame({"category": known, "source": "label"})
    return pd.concat([out, hand]).rename_axis("tender_no").sort_index().reset_index()


if __name__ == "__main__":
    choice, d = read_frozen(CHOICE), load()
    if choice["main"] != "llm":
        raise SystemExit(f"This script reads the LLM's saved answers, but {choice['main']} was chosen.")
    proba = read_answers(sorted(final_train(d).label.unique()), "final", "rest1", "rest2")
    out = assign(proba, d.set_index("tender_no").label, choice["thresholds"]["llm"]["threshold"])
    missing = set(pd.read_csv("data/raw/gebiz.csv", dtype=str).tender_no) ^ set(out.tender_no)
    if missing:
        raise SystemExit(f"{len(missing)} tenders have no category or are not in the data.")
    out.to_csv("reports/all_tenders.csv", index=False, float_format="%.4f")
    print(out.source.value_counts().to_string())
