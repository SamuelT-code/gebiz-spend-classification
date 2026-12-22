"""Give every tender its final category with the frozen model."""
import pandas as pd

from classifier import load_model
from dataset import load
from open_test import read_frozen
from predictions import PREDS
from text_prep import clean


def assign(tender_no, proba, labels, threshold):
    out = pd.DataFrame({"tender_no": list(tender_no), "pred": proba.idxmax(axis=1), "confidence": proba.max(axis=1)})
    label = out.tender_no.map(labels)
    known = label.notna() & (label != "unclear")
    out["category"] = label.where(known, out.pred)
    out["source"] = "review"
    out.loc[out.confidence >= threshold, "source"] = "automatic"
    out.loc[label == "unclear", "source"] = "review"
    out.loc[known, "source"] = "label"
    return out


def check_same(out, frozen_preds):
    m = out.merge(frozen_preds, on="tender_no", suffixes=("", "_frozen"), validate="1:1")
    wrong = int((m.pred != m.pred_frozen).sum())
    if wrong:
        raise SystemExit(f"{wrong} predictions differ from the frozen file, so this is not the model that was tested.")


if __name__ == "__main__":
    frozen = read_frozen()
    d = pd.read_csv("data/raw/gebiz.csv", dtype=str).drop_duplicates("tender_no").sort_values("tender_no")
    predict = load_model(frozen["main"], frozen["model_sha256"])
    proba = predict(d.tender_description.map(clean).tolist())
    out = assign(d.tender_no, proba, load().set_index("tender_no").label, frozen["threshold"]["threshold"])
    preds = pd.read_csv(PREDS / f"{frozen['main']}.csv", dtype={"fold": str})
    check_same(out, preds.loc[preds.fold.isin(["test", "later"]), ["tender_no", "pred"]])
    out[["tender_no", "category", "confidence", "source"]].to_csv("reports/all_tenders.csv", index=False, float_format="%.4f")
    print(out.source.value_counts().to_string())
