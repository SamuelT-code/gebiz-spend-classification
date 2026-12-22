"""Sentence embeddings with logistic regression, and SetFit. Needs requirements-models.txt.

    python src/neural.py                  # every setting that has no prediction file yet
    python src/neural.py setfit_bge_10    # one setting
    python src/neural.py curve emb        # learning curve of one setting
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from datasets import Dataset  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from setfit import SetFitModel, Trainer, TrainingArguments  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from dataset import later_tenders, load  # noqa: E402
from predictions import PREDS, write, write_curve  # noqa: E402

ENCODERS = {
    "bge": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "mpnet": ("sentence-transformers/paraphrase-mpnet-base-v2", "6cc9279c672dc57f94445ef259b28a1b736fec8f"),
}


def embeddings():
    name, revision = ENCODERS["bge"]
    encoder, cache = SentenceTransformer(name, revision=revision), {}

    def encode(texts):
        new = sorted(set(texts) - cache.keys())
        if new:
            cache.update(zip(new, encoder.encode(new, normalize_embeddings=True, batch_size=64)))
        return [cache[t] for t in texts]

    def fit_predict(texts, labels, new):
        fit_predict.model = LogisticRegression(class_weight="balanced", max_iter=2000).fit(encode(texts), labels)
        return pd.DataFrame(fit_predict.model.predict_proba(encode(new)), columns=fit_predict.model.classes_)

    return fit_predict


def setfit(encoder, iterations):
    name, revision = ENCODERS[encoder]

    def fit_predict(texts, labels, new):
        classes = sorted(set(labels))
        model = SetFitModel.from_pretrained(name, revision=revision, labels=classes)
        args = TrainingArguments(output_dir="models/tmp", batch_size=16, num_epochs=1, num_iterations=iterations,
                                 seed=42, report_to="none", save_strategy="no")
        data = Dataset.from_dict({"text": list(texts), "label": [classes.index(y) for y in labels]})
        Trainer(model=model, args=args, train_dataset=data).train()
        fit_predict.model = model
        return pd.DataFrame(model.predict_proba(list(new), as_numpy=True), columns=classes)

    return fit_predict


SETTINGS = {"emb": embeddings, "setfit_bge_10": lambda: setfit("bge", 10), "setfit_bge_20": lambda: setfit("bge", 20),
            "setfit_mpnet_10": lambda: setfit("mpnet", 10), "setfit_mpnet_20": lambda: setfit("mpnet", 20)}


def train(name, d, later):
    fit_predict = SETTINGS[name]()
    write(name, d, later, fit_predict)
    model, folder = fit_predict.model, Path("models") / name
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder) if name.startswith("setfit") else joblib.dump({"encoder": ENCODERS["bge"], "head": model}, folder / "model.joblib")


def curve(name, d):
    write_curve(name, d, SETTINGS[name]())


if __name__ == "__main__":
    d = load()
    if sys.argv[1:2] == ["curve"]:
        curve(sys.argv[2], d)
    else:
        for name in sys.argv[1:] or [n for n in SETTINGS if not (PREDS / f"{n}.csv").exists()]:
            start = time.time()
            train(name, d, later_tenders())
            print(f"{name}: {(time.time() - start) / 60:.1f} min", flush=True)
