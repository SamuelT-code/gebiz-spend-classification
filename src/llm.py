"""Ask an open-weights LLM for the category, without any training. Needs requirements-models.txt."""
import re

import pandas as pd

from dataset import CATEGORIES, folds, load, small_classes
from predictions import PREDS

MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def prompt(description, categories):
    options = "\n".join(f"- {c.category}: {c.gebiz_heading} ({c.gebiz_subcategories})" for c in categories.itertuples())
    return (f"Singapore government tenders are sorted into these categories:\n{options}\n\n"
            f"Tender: {description}\n\nWhat is mainly being bought? Answer with one category name from the list and nothing else.")


def parse(answer, names):
    found = re.search("|".join(sorted(map(re.escape, names), key=len, reverse=True)), answer.lower())
    return found.group() if found else "invalid"


def ask(prompts, batch=8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).to(device)
    for i in range(0, len(prompts), batch):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in prompts[i:i + batch]]
        x = tok(chats, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=12, do_sample=False)
        yield from tok.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)


if __name__ == "__main__":
    d, cats = load(), pd.read_csv(CATEGORIES)
    d = pd.concat([*(val.assign(fold=name) for name, _, val in folds(d)), d[d.split == "test"].assign(fold="test")])
    answers = list(ask([prompt(t, cats) for t in d.tender_description]))
    pred = pd.Series([parse(a, list(cats.category)) for a in answers])
    pred = pred.where(~pred.isin(small_classes(d.category)), "misc")
    PREDS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tender_no": d.tender_no.to_numpy(), "fold": d.fold.to_numpy(), "pred": pred}).to_csv(PREDS / "llm.csv", index=False)
