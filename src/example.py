"""A small file to try the app with: newer tenders without a label, which no model was trained on.
With "answers" as argument it also saves what the small model says about them, so the app can show them without the model."""
import json
import sys

import pandas as pd

from dataset import later_tenders
from text_prep import clean


def answers(d):
    from classifier import load_model
    choice = json.load(open("reports/second/frozen.json"))
    proba = load_model(choice["small"], choice["model_sha256"])(d.tender_description.map(clean).tolist())
    proba.set_axis(d.index).round(6).to_csv("app_data/example_answers.csv")


if __name__ == "__main__":
    if sys.argv[1:] == ["answers"]:
        answers(pd.read_csv("app_data/example.csv", index_col="tender_no"))
        sys.exit()
    d = later_tenders()
    d = d[~d.tender_no.isin(pd.read_csv("data/labels/audit.csv").tender_no)]
    d.sample(40, random_state=42)[["tender_no", "agency", "tender_description"]].to_csv("app_data/example.csv", index=False)
