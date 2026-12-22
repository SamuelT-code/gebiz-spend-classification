"""After the freeze, label 150 more automatic tenders to narrow the accuracy interval.

    python src/audit.py draw
    python src/audit.py score
"""
import json
import sys
from pathlib import Path

import pandas as pd

from choose import confidence
from dataset import later_tenders, read_labels
from metrics import wilson
from open_test import RESULTS, read_frozen
from predictions import PREDS

AUDIT = "data/labels/audit.csv"


def draw_audit(later, p, threshold, n, seed):
    auto = p[(p.fold == "later") & (confidence(p) >= threshold)].tender_no
    pool = later[later.tender_no.isin(auto)].sort_values("tender_no")
    return pool.sample(min(n, len(pool)), random_state=seed)[
        ["tender_no", "award_date", "agency", "tender_description"]].assign(category=None, note=None)


def share(hits, n):
    low, high = wilson(hits, n)
    return {"n": n, "accuracy": hits / n, "low": low, "high": high}


def audit_score(sheet, p, merged, queue):
    m = sheet.merge(p[["tender_no", "pred"]], on="tender_no", validate="1:1")
    hits = int((m.category.where(~m.category.isin(merged), "misc") == m.pred).sum())
    test_hits = round(queue["n_auto"] * queue["accuracy"]) if queue["n_auto"] else 0
    return {"audit": share(hits, len(m)), "pooled": share(hits + test_hits, len(m) + queue["n_auto"])}


if __name__ == "__main__":
    frozen = read_frozen()
    p = pd.read_csv(PREDS / f"{frozen['main']}.csv", dtype={"fold": str})
    if sys.argv[1] == "draw":
        draw_audit(later_tenders(), p, frozen["threshold"]["threshold"], 150, 42).to_csv(AUDIT, index=False, mode="x")
    else:
        queue = json.loads(RESULTS.read_text())["queue"]
        out = audit_score(read_labels(AUDIT), p[p.fold == "later"], frozen["merged_into_misc"], queue)
        Path("reports/audit.json").write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))
