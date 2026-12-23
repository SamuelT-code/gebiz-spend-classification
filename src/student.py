"""Second version: a small encoder that learns from the hand labels and from the LLM's answers on older tenders.

Runs on a GPU through src/kaggle_run.py. Needs requirements-models.txt.
"""
import math

import numpy as np
import pandas as pd

from predictions import rows
from teacher import OUT, merged

EPOCHS, BATCH, RATE = [5, 10, 20], 32, 2e-5


def targets(labelled, older, proba):
    """Hand labels count as certain, the other tenders keep the LLM's probabilities."""
    hand = pd.get_dummies(labelled.label).reindex(columns=proba.columns, fill_value=0)
    return np.vstack([hand, proba.loc[older.tender_no]]).astype(float)


def lessons(parts, newer, answers):
    """What the small model learns from and what it predicts, per round. Rows to predict carry no target."""
    classes, out = sorted(parts[-1][1].label.unique()), []
    for name, labelled, older, ask in parts:
        y = targets(labelled, older, merged(answers[name], classes))
        learn = pd.concat([labelled, older], ignore_index=True).assign(fold="train", **dict(zip(classes, y.T)))
        out += [t.assign(round=name) for t in (learn, newer if name == "final" else ask.assign(fold=name))]
    return pd.concat(out)[["round", "fold", "tender_no", "text", *classes]].fillna(dict.fromkeys(classes, 0))


def fit(texts, y, classes, epochs):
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
    steps = epochs * math.ceil(len(texts) / BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    for _ in range(epochs):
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


def run(epochs, files):
    t = pd.read_csv(files / "lessons.csv", dtype={"round": str, "fold": str}, keep_default_na=False)
    classes, out = list(t.columns[4:]), []
    # "final" sorts after the years, so the model that is kept has learned from everything
    for _, g in t.groupby("round"):
        learn, ask = g[g.fold == "train"], g[g.fold != "train"]
        model, tok = fit(learn.text.tolist(), learn[classes].to_numpy(float), classes, epochs)
        out.append(rows(ask, ask.fold.to_numpy(), predict(model, tok, ask.text.tolist())))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_csv(OUT / f"student_{epochs}.csv", index=False, float_format="%.6f")
    for part in (model, tok):
        part.save_pretrained(f"models/student_{epochs}")
