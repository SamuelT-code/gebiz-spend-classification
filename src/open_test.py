"""Open the test set once, for every frozen model at the same time.

    python src/open_test.py --open-test
"""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

import figures
from choose import FROZEN, confidence, sha256
from dataset import load
from metrics import accuracy, bootstrap, coverage, macro_f1, paired_gain
from predictions import PREDS

LOG, RESULTS = Path("reports/test_opened.log"), Path("reports/test_results.json")


def read_frozen():
    frozen = json.loads(FROZEN.read_text())
    for f, want in frozen["sha256"].items():
        if sha256(f) != want:
            raise SystemExit(f"{f} changed after it was frozen.")
    for f in [str(FROZEN), *frozen["sha256"]]:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", f], capture_output=True).returncode == 0
        if not tracked or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", f], capture_output=True).returncode:
            raise SystemExit(f"{f} has to be committed before the test set is opened.")
    return frozen


def read_preds(frozen):
    return {n: pd.read_csv(PREDS / f"{n}.csv", dtype={"fold": str}) for n in frozen["models"]}


def log_opening(reason):
    if LOG.exists() and not reason:
        raise SystemExit("The test set was already opened. A second run needs --again with the reason.")
    with LOG.open("a") as f:
        f.write(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {reason or 'first opening'}\n")


def test_rows(d, p, name):
    test = d[d.split == "test"][["tender_no", "label"]]
    m = test.merge(p[p.fold == "test"] if "fold" in p else p, on="tender_no", validate="1:1")
    if len(m) != len(test):
        raise SystemExit(f"{name} has predictions for {len(m)} of {len(test)} test tenders.")
    return m


def with_interval(fn, *arrays):
    low, high = bootstrap(fn, *arrays)
    return {"value": fn(*arrays), "low": low, "high": high}


def score(d, preds, frozen, curves=PREDS / "curve"):
    rows = {n: test_rows(d, preds[n], n) for n in frozen["models"]}
    clear = {n: m[m.label != "unclear"] for n, m in rows.items()}
    out = {"n_test": int((d.split == "test").sum()), "n_unclear": int(((d.split == "test") & (d.label == "unclear")).sum()),
           "n_per_class": next(iter(rows.values())).label.value_counts().to_dict(), "models": {}}
    for n, m in clear.items():
        low, high = bootstrap(macro_f1, m.label, m.pred)
        out["models"][n] = {"macro_f1": macro_f1(m.label, m.pred), "low": low, "high": high, "accuracy": accuracy(m.label, m.pred)}
    main, rival = clear[frozen["main"]], clear[frozen["rival"]]
    out["gain_over_rival"] = paired_gain(main.label, main.pred, rival.pred)

    m, t = rows[frozen["main"]], frozen["threshold"]["threshold"]
    auto = (confidence(m) >= t).astype(int)
    right = (m.pred == m.label).astype(int)
    out["queue"] = {"threshold": t, **coverage(m.label, m.pred, confidence(m), t),
                    "coverage_interval": bootstrap(lambda a: a.mean(), auto),
                    "accuracy_interval": bootstrap(lambda a, r: r[a == 1].mean() if a.any() else float("nan"), auto, right)}
    out["curve"] = [{"threshold": i / 100, **coverage(m.label, m.pred, confidence(m), i / 100)} for i in range(100)]
    out["learning_curve"] = score_learning_curve(d, sorted({frozen["main"], frozen["rival"]}), curves)
    return out


def score_learning_curve(d, names, folder):
    out = []
    for name in names:
        for f in sorted(folder.glob(f"{name}__*.csv")):
            _, size, seed = f.stem.split("__")
            m = test_rows(d, pd.read_csv(f), f.name)
            m = m[m.label != "unclear"]
            out.append({"model": name, "size": int(size), "seed": int(seed), "macro_f1": macro_f1(m.label, m.pred)})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--open-test", action="store_true", required=True)
    ap.add_argument("--again", metavar="REASON")
    a = ap.parse_args()
    frozen, d = read_frozen(), load()
    preds = read_preds(frozen)
    # a run that fails halfway still counts as an opening
    log_opening(a.again)
    results = score(d, preds, frozen)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n")
    figures.draw(results)
    print(json.dumps({k: results[k] for k in ("models", "gain_over_rival", "queue")}, indent=2))
