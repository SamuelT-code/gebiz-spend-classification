"""Second version: a small encoder that learns from the hand labels and from the LLM's answers on older tenders.

Runs on a GPU through src/kaggle_run.py. Needs requirements-models.txt.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

import teacher
from dataset import folds
from predictions import final_train, rows

OUT = Path("reports/second")
EPOCHS, BATCH, RATE = 5, 32, 2e-5


def merged(proba, classes):
    """Small categories were folded into misc, so their probability goes there too."""
    return proba.T.groupby(lambda c: c if c in classes else "misc").sum().T[classes]


def targets(labelled, older, proba, classes):
    """Hand labels count as certain, the other tenders keep the LLM's probabilities."""
    hand = pd.get_dummies(labelled.label).reindex(columns=classes, fill_value=0)
    return [*labelled.text, *older.text], np.vstack([hand, proba.loc[older.tender_no]]).astype(float)


def fit(texts, y, classes):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    from neural import ENCODERS
    name, revision = ENCODERS["mpnet"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id={c: i for i, c in enumerate(classes)}).to(device).train()
    y = torch.tensor(y, dtype=torch.float32, device=device)
    steps = EPOCHS * math.ceil(len(texts) / BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(texts)).split(BATCH):
            x = tok([texts[j] for j in i], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            torch.nn.functional.cross_entropy(model(**x).logits, y[i.to(device)]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return model.eval(), tok


def predict(model, tok, texts, batch=64):
    import torch
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch):
            x = tok(texts[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt").to(model.device)
            out.append(model(**x).logits.softmax(-1).cpu().numpy())
    return pd.DataFrame(np.concatenate(out), columns=[model.config.id2label[i] for i in range(model.config.num_labels)])


def run(name, files):
    d = pd.read_csv(files / "tenders.csv", keep_default_na=False)
    classes = sorted(set(d.label) - {"", "unclear"})
    q = pd.read_csv(files / "questions.csv", dtype=str, keep_default_na=False)
    q = q[q["round"] == name]
    answers = teacher.answer(q, (files / f"prompt_{name}.txt").read_text(), pd.read_csv(files / "categories.csv").category.tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    answers.to_csv(OUT / f"answers_{name}.csv", float_format="%.6f")

    if name == "final":
        labelled = final_train(d)
        ask = {"test": d[d.split == "test"], "later": pd.read_csv(files / "later.csv", keep_default_na=False)}
    else:
        labelled, val = next((train, val) for year, train, val in folds(d) if year == name)
        ask = {name: val}
    proba = merged(answers, classes)
    model, tok = fit(*targets(labelled, q[q.kind == "older"], proba, classes), classes)
    student, llm = [], []
    for fold, t in ask.items():
        student.append(rows(t, fold, predict(model, tok, t.text.tolist())))
        # of the later tenders the LLM only sees the ones in the audit
        t = t[t.tender_no.isin(proba.index)]
        llm.append(rows(t, fold, proba.loc[t.tender_no]))
    pd.concat(student).to_csv(OUT / f"student_{name}.csv", index=False, float_format="%.6f")
    pd.concat(llm).to_csv(OUT / f"llm_{name}.csv", index=False, float_format="%.6f")
    if name == "final":
        model.save_pretrained("models/student")
        tok.save_pretrained("models/student")
