"""Second version: choose it with cross-validation, freeze it, then score it once on the newer tenders.

    python src/second_version.py choose
    python src/second_version.py score
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from choose import FROZEN, confidence, cv_scores, markdown, pick_main, pick_threshold, sha256
from classifier import dir_sha256
from dataset import load, read_labels
from metrics import accuracy, bootstrap, interval, macro_f1, paired_gain
from open_test import log_opening, read_frozen, test_rows
from predictions import PREDS

SECOND = Path("reports/second")
CHOICE, RESULTS = SECOND / "frozen.json", SECOND / "results.json"
YEARS = ["2022", "2023", "2024"]
ONE_SIDED_80 = 0.8416


def read(name):
    return pd.concat([pd.read_csv(f, dtype={"fold": str}) for f in sorted(SECOND.glob(f"{name}_*.csv"))], ignore_index=True)


def average(a, b):
    """Half the say for each model, on the tenders of the first."""
    a, b = (x.set_index(["tender_no", "fold"]).filter(like="proba_") for x in (a, b))
    p = (a + b.reindex(index=a.index, columns=a.columns)) / 2
    out = p.reset_index()
    out.insert(2, "pred", p.idxmax(axis=1).str.removeprefix("proba_").to_numpy())
    return out


def versions(first):
    p, student = pd.read_csv(PREDS / f"{first}.csv", dtype={"fold": str}), read("student")
    return {first: p, "student": student, "both": average(student, p), "llm": read("llm")}


def choose():
    d, first = load(), json.loads(FROZEN.read_text())["main"]
    preds = versions(first)
    f1, acc = cv_scores(d, preds, macro_f1), cv_scores(d, preds, accuracy)
    main = pick_main(f1, [first, "student", "both"])
    limits = {n: pick_threshold(d, p, YEARS, z=ONE_SIDED_80) for n, p in preds.items()}
    lines = [f"- {n}: threshold {t['threshold']:.2f}, {t['coverage']:.0%} automatic, {t['accuracy']:.1%} of those right"
             + ("" if t["reached"] else ", target not reached") for n, t in limits.items()]
    (SECOND / "cv.md").write_text("# Cross-validation of the second version\n\nMacro-F1 per validation year. No newer tender is used here.\n\n"
                                  + markdown(f1, acc) + "\n\nAll three years together:\n\n" + "\n".join(lines) + f"\n\nChosen: {main}.\n")
    print((SECOND / "cv.md").read_text())
    files = [PREDS / f"{first}.csv", *sorted(SECOND.glob("student_*.csv")), *sorted(SECOND.glob("llm_*.csv"))]
    CHOICE.write_text(json.dumps({"first": first, "main": main, "threshold": limits[main], "model_sha256": dir_sha256("models/student"),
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
    return float((w * hits * among).sum() / (w * among).sum())


def draws(strata, n=1000, seed=42):
    rng, groups = np.random.default_rng(seed), [np.flatnonzero(strata == s) for s in np.unique(strata)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n)]


def score(d, audit, preds, choice, frozen):
    first, main = choice["first"], choice["main"]
    newer = newer_tenders(d, audit, frozen["merged_into_misc"])
    since = {n: preds[n][preds[n].fold.isin(["test", "later"])].set_index("tender_no") for n in (first, main)}
    sure = confidence(since[first]) >= frozen["threshold"]["threshold"]
    w, strata = stands_for(sure, newer.tender_no).to_numpy(), newer.tender_no.map(sure).to_numpy()
    samples, everything = draws(strata), np.ones(len(newer))

    def estimate(hits, among):
        return {"accuracy": weighted_share(hits, among, w), "interval": interval([weighted_share(hits[i], among[i], w[i]) for i in samples])}

    out, right = {"n_newer": len(sure), "n_labelled": len(newer), "queue": {}, "all": {}, "audit_right": {}, "test": {}}, {}
    for n, limit in ((first, frozen["threshold"]["threshold"]), (main, choice["threshold"]["threshold"])):
        m = since[n].loc[newer.tender_no]
        auto, right[n] = (confidence(m) >= limit).to_numpy(), (m.pred.to_numpy() == newer.label.to_numpy()).astype(float)
        out["queue"][n] = {"threshold": limit, "coverage": float((confidence(since[n]) >= limit).mean()), "n_checked": int(auto.sum()),
                           "n_right": int(right[n][auto].sum()), **estimate(right[n], auto)}
        out["all"][n] = estimate(right[n], everything)
        out["audit_right"][n] = int(right[n][-len(audit):].sum())
    better = right[main] - right[first]
    out["all"]["gain"] = estimate(better, everything)

    clear = {n: m[m.label != "unclear"] for n, m in ((n, test_rows(d, preds[n], n)) for n in dict.fromkeys([first, main, "llm"]))}
    for n, m in clear.items():
        low, high = bootstrap(macro_f1, m.label, m.pred)
        out["test"][n] = {"macro_f1": macro_f1(m.label, m.pred), "low": low, "high": high, "accuracy": accuracy(m.label, m.pred)}
    out["test_gain"] = paired_gain(clear[main].label, clear[main].pred, clear[first].pred)
    return out


def recompute():
    choice, frozen = read_frozen(CHOICE), read_frozen()
    return score(load(), read_labels("data/labels/audit.csv"), versions(choice["first"]), choice, frozen)


if __name__ == "__main__":
    if sys.argv[1] == "choose":
        choose()
    else:
        log_opening("second version, scored once after it was frozen")
        RESULTS.write_text(json.dumps(recompute(), indent=2) + "\n")
        print(RESULTS.read_text())
