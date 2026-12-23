"""Pick settings, main model and threshold from cross-validation, then freeze them with checksums."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from classifier import dir_sha256
from dataset import SHEET, load, small_classes
from metrics import accuracy, choose_threshold, macro_f1
from predictions import PREDS

# simplest first, a tie goes to the earlier one
ORDER = ["majority", "keyword", "tfidf_plain", "tfidf_tender", "tfidf_english", "emb",
         "setfit_bge_10", "setfit_bge_20", "setfit_mpnet_10", "setfit_mpnet_20", "llm"]
FAMILIES = ["tfidf", "emb", "setfit"]
MIN_GAIN = 0.02
FROZEN = Path("reports/frozen.json")


def pick_setting(f1, family):
    return f1[f1.index.str.startswith(family)].mean(axis=1).idxmax()


def pick_main(f1, candidates):
    main = candidates[0]
    for c in candidates[1:]:
        gain = f1.loc[c] - f1.loc[main]
        if round(gain.mean(), 9) >= MIN_GAIN and (gain > 0).sum() >= 2:
            main = c
    return main


def cv_scores(d, preds, fn):
    truth = d.set_index("tender_no").label
    out = {}
    for name, p in preds.items():
        p = p.assign(y=p.tender_no.map(truth))
        p = p[~p.fold.isin(["test", "later"]) & (p.y != "unclear")]
        out[name] = {fold: fn(g.y, g.pred) for fold, g in p.groupby("fold")}
    return pd.DataFrame(out).T


def confidence(p):
    return p.filter(like="proba_").max(axis=1)


def pick_threshold(d, p, years, z=0):
    p = p[p.fold.isin(years)]
    y = p.tender_no.map(d.set_index("tender_no").label)
    return choose_threshold(y.to_numpy(), p.pred.to_numpy(), confidence(p).to_numpy(), z=z)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown(f1, acc):
    head = ["Model", *f1.columns, "Mean macro-F1", "Mean accuracy"]
    body = [[n, *(f"{v:.3f}" for v in f1.loc[n]), f"{f1.loc[n].mean():.3f}", f"{acc.loc[n].mean():.3f}"] for n in f1.index]
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *body])


if __name__ == "__main__":
    d = load()
    preds = {n: pd.read_csv(PREDS / f"{n}.csv", dtype={"fold": str}) for n in ORDER if (PREDS / f"{n}.csv").exists()}
    missing = [n for n in ORDER if n not in preds]
    f1, acc = cv_scores(d, preds, macro_f1), cv_scores(d, preds, accuracy)
    picked = [pick_setting(f1, fam) for fam in FAMILIES if f1.index.str.startswith(fam).any()]
    main = pick_main(f1, picked)
    neural = [n for n in picked if not n.startswith("tfidf")]
    rival = picked[0] if main != picked[0] else max(neural, key=lambda n: f1.loc[n].mean(), default=picked[0])
    threshold = pick_threshold(d, preds[main], ["2023", "2024"])

    Path("reports/cv.md").write_text(
        "# Cross-validation\n\nMacro-F1 per validation year. The test set is not used here.\n\n" + markdown(f1, acc)
        + f"\n\nMain model: {main}. Compared with: {rival}. Threshold: {threshold['threshold']:.2f}"
        + ("" if threshold["reached"] else ", and the 90% target was not reached") + ".\n")
    print(Path("reports/cv.md").read_text())
    if missing:
        raise SystemExit(f"Not frozen, still missing: {', '.join(missing)}")
    for name in sorted({main, rival}):
        if len(list((PREDS / "curve").glob(f"{name}__*.csv"))) != 12:
            raise SystemExit(f"Not frozen, run first: python src/neural.py curve {name}")
    if not (Path("models") / main).is_dir():
        raise SystemExit(f"Not frozen, models/{main} is missing.")
    models = ["majority", "keyword", *picked, "llm"]
    files = [SHEET, *(PREDS / f"{n}.csv" for n in models),
             *sorted(f for n in {main, rival} for f in (PREDS / "curve").glob(f"{n}__*.csv"))]
    FROZEN.write_text(json.dumps({
        "models": models, "main": main, "rival": rival, "threshold": threshold, "merged_into_misc": small_classes(d.category),
        "model_sha256": dir_sha256(Path("models") / main),
        "sha256": {str(f): sha256(f) for f in files}}, indent=2) + "\n")
    print(f"Froze {len(files)} files in {FROZEN}. Commit them before opening the test set.")
