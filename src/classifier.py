"""Load a frozen model for use outside training."""
import hashlib
from pathlib import Path

import joblib
import pandas as pd


def dir_sha256(folder):
    folder = Path(folder)
    lines = [f"{f.relative_to(folder).as_posix()} {hashlib.sha256(f.read_bytes()).hexdigest()}"
             for f in sorted(folder.rglob("*")) if f.is_file()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def load_model(name, sha256, folder=Path("models")):
    """Returns a function from cleaned texts to class probabilities."""
    path = Path(folder) / name
    # joblib runs code while loading, so the checksum comes first
    if dir_sha256(path) != sha256:
        raise SystemExit(f"{path} does not match its frozen checksum.")
    if name.startswith("setfit"):
        from setfit import SetFitModel
        model = SetFitModel.from_pretrained(path)
        return lambda texts: pd.DataFrame(model.predict_proba(list(texts), as_numpy=True), columns=model.labels)
    if name.startswith("student"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from student import predict
        model, tok = AutoModelForSequenceClassification.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)
        return lambda texts: predict(model, tok, list(texts))
    model = joblib.load(path / "model.joblib")
    if name.startswith("tfidf"):
        return lambda texts: pd.DataFrame(model.predict_proba(texts), columns=model.classes_)
    from sentence_transformers import SentenceTransformer
    (name, revision), head = model["encoder"], model["head"]
    encoder = SentenceTransformer(name, revision=revision)
    return lambda texts: pd.DataFrame(head.predict_proba(encoder.encode(list(texts), normalize_embeddings=True)), columns=head.classes_)
