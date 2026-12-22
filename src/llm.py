"""Ask an open-weights LLM for the category, without any training. Needs requirements-models.txt.

It only reads the descriptions, never the labels. src/baseline.py turns the answers into a prediction file.
"""
import re
from pathlib import Path

import pandas as pd

from dataset import CATEGORIES, SHEET

ANSWERS = Path("reports/llm_answers.csv")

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


def main(tenders, categories):
    said = list(ask([prompt(t, categories) for t in tenders.tender_description]))
    ANSWERS.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame({"tender_no": tenders.tender_no, "category": [parse(a, list(categories.category)) for a in said], "answer": said})
    out.to_csv(ANSWERS, index=False)


if __name__ == "__main__":
    main(pd.read_csv(SHEET, dtype=str), pd.read_csv(CATEGORIES))
