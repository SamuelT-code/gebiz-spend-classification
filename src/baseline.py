"""Majority class, keyword rules and TF-IDF with logistic regression."""
import re
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dataset import CATEGORIES, later_tenders, load, small_classes
from llm import ANSWERS
from predictions import PREDS, fixed, write, write_curve


def majority(texts, labels, new):
    share = labels.value_counts(normalize=True)
    return pd.DataFrame([share] * len(new)).reset_index(drop=True)


def words(text):
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower())}


def keyword_rules(categories, merged=()):
    """Match the official GeBIZ subcategory names. Words used by two categories say nothing, so they are out."""
    vocab = {r.category: words(r.gebiz_subcategories) for r in categories.itertuples()}
    seen = Counter(w for v in vocab.values() for w in v)
    vocab = {c: {w for w in v if seen[w] == 1} for c, v in vocab.items()}

    def fit_predict(texts, labels, new):
        hits = pd.DataFrame([{c: len(words(t) & v) for c, v in vocab.items()} for t in new], dtype=float)
        hits["misc"] += 0.5  # nothing matched
        for c in merged:
            hits["misc"] += hits.pop(c)
        return hits.div(hits.sum(axis=1), axis=0)

    return fit_predict


def tfidf(stop_words):
    def fit_predict(texts, labels, new):
        fit_predict.model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=stop_words),
            LogisticRegression(class_weight="balanced", max_iter=2000)).fit(texts, labels)
        return pd.DataFrame(fit_predict.model.predict_proba(new), columns=fit_predict.model.classes_)

    return fit_predict


if __name__ == "__main__":
    d, later = load(), later_tenders()
    merged = small_classes(d.category)
    write("majority", d, later, majority)
    write("keyword", d, later, keyword_rules(pd.read_csv(CATEGORIES), merged))
    if ANSWERS.exists():
        fixed(d, pd.read_csv(ANSWERS).set_index("tender_no").category, merged).to_csv(PREDS / "llm.csv", index=False)
    settings = {"tfidf_plain": None, "tfidf_tender": Path("stopwords_tender.txt").read_text().split(), "tfidf_english": "english"}
    for name, stop in settings.items():
        fit_predict = tfidf(stop)
        write(name, d, later, fit_predict)
        folder = Path("models") / name
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(fit_predict.model, folder / "model.joblib")
        write_curve(name, d, tfidf(stop))
