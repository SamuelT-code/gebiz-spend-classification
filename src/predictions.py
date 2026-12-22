"""Every model writes the same file: one row per tender with fold, prediction and class probabilities.

fold is the validation year for cross-validation rows, "test" for the test set and "later" for the
other tenders awarded since the cutoff. No scores are computed here.
"""
from pathlib import Path

import pandas as pd

from dataset import folds

PREDS = Path("reports/preds")
SIZES, SEEDS = [50, 100, 200, None], [42, 43, 44]


def rows(tenders, fold, proba):
    out = proba.add_prefix("proba_").reset_index(drop=True)
    out.insert(0, "pred", proba.idxmax(axis=1).to_numpy())
    out.insert(0, "fold", fold)
    out.insert(0, "tender_no", tenders.tender_no.to_numpy())
    return out


def final_train(d):
    return d[(d.split == "train") & (d.label != "unclear")]


def build(d, later, fit_predict):
    parts = [rows(val, name, fit_predict(train.text, train.label, val.text)) for name, train, val in folds(d)]
    train, test = final_train(d), d[d.split == "test"]
    # the model trained on everything comes last, so fit_predict.model is the one to keep
    proba = fit_predict(train.text, train.label, pd.concat([test.text, later.text]))
    parts += [rows(test, "test", proba.iloc[:len(test)]), rows(later, "later", proba.iloc[len(test):])]
    out = pd.concat(parts, ignore_index=True)
    probas = [c for c in out if c.startswith("proba_")]
    return out.fillna({c: 0 for c in probas})


def fixed(d, answers, merged):
    """Answers that needed no training, laid out like the other models but without probabilities."""
    out = pd.concat([*(val.assign(fold=name) for name, _, val in folds(d)), d[d.split == "test"].assign(fold="test")], ignore_index=True)
    pred = out.tender_no.map(answers)
    if pred.isna().any():
        raise SystemExit(f"{pred.isna().sum()} tenders have no answer.")
    return out[["tender_no", "fold"]].assign(pred=pred.where(~pred.isin(merged), "misc"))


def learning_curve(d, fit_predict):
    """Test predictions of models trained on 50, 100, 200 and all training tenders."""
    train, test = final_train(d), d[d.split == "test"]
    for seed in SEEDS:
        order = train.sample(frac=1, random_state=seed)
        for size in SIZES:
            part = order.iloc[:size]
            pred = fit_predict(part.text, part.label, test.text).idxmax(axis=1)
            yield size or len(train), seed, pd.DataFrame({"tender_no": test.tender_no.to_numpy(), "pred": pred.to_numpy()})


def write(name, d, later, fit_predict):
    PREDS.mkdir(parents=True, exist_ok=True)
    build(d, later, fit_predict).to_csv(PREDS / f"{name}.csv", index=False, float_format="%.6f")


def write_curve(name, d, fit_predict):
    (PREDS / "curve").mkdir(parents=True, exist_ok=True)
    for size, seed, p in learning_curve(d, fit_predict):
        p.to_csv(PREDS / "curve" / f"{name}__{size}__{seed}.csv", index=False)
