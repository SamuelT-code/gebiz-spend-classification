"""Second version: choose it with cross-validation, freeze it, then score it once on the newer tenders.

    python src/second_version.py choose
    python src/second_version.py score
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from choose import FROZEN, confidence, cv_scores, markdown, pick_main, pick_setting, pick_threshold, sha256
from classifier import dir_sha256
from dataset import folds, later_tenders, load, read_labels
from metrics import accuracy, bootstrap, interval, macro_f1, paired_gain
from open_test import log_opening, read_frozen, test_rows
from predictions import PREDS, final_train, rows
from student import EPOCHS
from teacher import OUT, merged

CHOICE, RESULTS = OUT / "frozen.json", OUT / "results.json"
YEARS = ["2022", "2023", "2024"]
ONE_SIDED_80 = 0.8416


def average(a, b):
    """Half the say for each model, on the tenders of the first."""
    a, b = (x.set_index(["tender_no", "fold"]).filter(like="proba_") for x in (a, b))
    p = (a + b.reindex(index=a.index, columns=a.columns)) / 2
    out = p.reset_index()
    out.insert(2, "pred", p.idxmax(axis=1).str.removeprefix("proba_").to_numpy())
    return out


def read_answers(classes, *jobs):
    return merged(pd.concat([pd.read_csv(OUT / f"answers_{j}.csv", index_col="tender_no") for j in jobs]), classes)


def llm(d, later):
    """The LLM's answers, laid out like the predictions of the other models."""
    classes = sorted(final_train(d).label.unique())
    last = read_answers(classes, "final", "rest1", "rest2")
    parts = [(year, val, read_answers(classes, year)) for year, _, val in folds(d)]
    parts += [("test", d[d.split == "test"], last), ("later", later, last)]
    return pd.concat([rows(t, fold, p.loc[t.tender_no]) for fold, t, p in parts], ignore_index=True)


def versions(d, first):
    """Every candidate, simplest first."""
    files = {first: PREDS / f"{first}.csv", **{f"student_{e}": OUT / f"student_{e}.csv" for e in EPOCHS}}
    preds = {n: pd.read_csv(f, dtype={"fold": str}) for n, f in files.items()}
    student = pick_setting(cv_scores(d, preds, macro_f1), "student")
    return {**preds, "both": average(preds[student], preds[first]), "llm": llm(d, later_tenders())}


def choose():
    d, first = load(), json.loads(FROZEN.read_text())["main"]
    preds = versions(d, first)
    f1, acc = cv_scores(d, preds, macro_f1), cv_scores(d, preds, accuracy)
    candidates = [first, pick_setting(f1, "student"), "both"]
    small, main = pick_main(f1, candidates), pick_main(f1, [*candidates, "llm"])
    if not (Path("models") / small).is_dir():
        raise SystemExit(f"Not frozen, models/{small} is missing.")
    limits = {n: pick_threshold(d, p, YEARS, z=ONE_SIDED_80) for n, p in preds.items()}
    lines = [f"- {n}: threshold {t['threshold']:.2f}, {t['coverage']:.0%} automatic, {t['accuracy']:.1%} of those right"
             + ("" if t["reached"] else ", target not reached") for n, t in limits.items()]
    (OUT / "cv.md").write_text("# Cross-validation of the second version\n\nMacro-F1 per validation year. No newer tender is used here.\n\n"
                               + markdown(f1, acc) + "\n\nAll three years together:\n\n" + "\n".join(lines)
                               + f"\n\nChosen: {main}. Small model for the app: {small}.\n")
    print((OUT / "cv.md").read_text())
    files = [PREDS / f"{first}.csv", OUT / f"{small}.csv", *sorted(OUT.glob("answers_*.csv"))]
    CHOICE.write_text(json.dumps({"first": first, "small": small, "main": main, "thresholds": {n: limits[n] for n in (small, main)},
                                  "model_sha256": dir_sha256(Path("models") / small),
                                  "sha256": {str(f): sha256(f) for f in files}}, indent=2) + "\n")
    print(f"Froze {len(files)} files in {CHOICE}. Commit them before scoring.")


def newer_tenders(d, audit, small):
    """The 100 test tenders and the 150 of the audit, with their labels."""
    audit = audit.assign(label=audit.category.where(~audit.category.isin(small), "misc"))
    return pd.concat([d[d.split == "test"], audit], ignore_index=True)[["tender_no", "label"]]


def stands_for(sure, tender_no):
    """How many tenders each labelled one represents. The audit only holds tenders the first version was sure about."""
    s = tender_no.map(sure)
    return s.map(sure.value_counts() / s.value_counts())


def weighted_share(hits, among, w):
    return float((w * hits * among).sum() / (w * among).sum()) if among.any() else float("nan")


def draws(strata, n=1000, seed=42):
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(strata == s) for s in np.unique(strata)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n)]


def score(d, audit, preds, choice, frozen):
    """The first version, the small model and the chosen one, all on the same labelled tenders."""
    first, small, main = (choice[k] for k in ("first", "small", "main"))
    limits = {first: frozen["threshold"]["threshold"], small: choice["thresholds"][small]["threshold"], main: choice["thresholds"][main]["threshold"]}
    newer = newer_tenders(d, audit, frozen["merged_into_misc"])
    since = {n: preds[n][preds[n].fold.isin(["test", "later"])].set_index("tender_no") for n in limits}
    conf, checked = {n: confidence(p) for n, p in since.items()}, {n: p.loc[newer.tender_no] for n, p in since.items()}
    right = {n: (m.pred.to_numpy() == newer.label.to_numpy()).astype(float) for n, m in checked.items()}
    sure = conf[first] >= limits[first]
    w, strata = stands_for(sure, newer.tender_no).to_numpy(), newer.tender_no.map(sure).to_numpy()
    samples, everything = draws(strata), np.ones(len(newer))

    def at(n, limit):
        auto = (confidence(checked[n]) >= limit).to_numpy()
        return auto, {"threshold": limit, "coverage": float((conf[n] >= limit).mean()), "n_checked": int(auto.sum()),
                      "accuracy": weighted_share(right[n], auto, w)}

    def estimate(hits, among):
        return {"accuracy": weighted_share(hits, among, w), "interval": interval([weighted_share(hits[i], among[i], w[i]) for i in samples])}

    out = {"n_newer": len(sure), "n_labelled": len(newer), "queue": {}, "all": {}, "gain": {}, "audit_right": {}, "curve": {}, "test": {}}
    for n, limit in limits.items():
        auto, point = at(n, limit)
        out["queue"][n] = {**point, "n_right": int(right[n][auto].sum()), **estimate(right[n], auto)}
        out["all"][n] = estimate(right[n], everything)
        out["audit_right"][n] = int(right[n][-len(audit):].sum())
        out["curve"][n] = [at(n, i / 100)[1] for i in range(100)]
        if n != first:
            out["gain"][n] = estimate(right[n] - right[first], everything)

    clear = {n: m[m.label != "unclear"] for n, m in ((n, test_rows(d, preds[n], n)) for n in limits)}
    for n, m in clear.items():
        low, high = bootstrap(macro_f1, m.label, m.pred)
        out["test"][n] = {"macro_f1": macro_f1(m.label, m.pred), "low": low, "high": high, "accuracy": accuracy(m.label, m.pred)}
    out["test_gain"] = paired_gain(clear[main].label, clear[main].pred, clear[first].pred)
    return out


def recompute():
    choice, frozen, d = read_frozen(CHOICE), read_frozen(), load()
    return score(d, read_labels("data/labels/audit.csv"), versions(d, choice["first"]), choice, frozen)


def score_once():
    # refused runs score nothing, so they come before the log
    read_frozen(CHOICE), read_frozen()
    log_opening("second version, scored once after it was frozen")
    RESULTS.write_text(json.dumps(recompute(), indent=2) + "\n")
    print(json.dumps({k: v for k, v in json.loads(RESULTS.read_text()).items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    choose() if sys.argv[1] == "choose" else score_once()
