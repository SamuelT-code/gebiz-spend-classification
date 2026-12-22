"""Ask an open-weights LLM for the category, without any training. Needs requirements-models.txt.

It only reads the descriptions, never the labels. src/baseline.py turns the answers into a prediction file.
"""
from pathlib import Path

import pandas as pd

from dataset import CATEGORIES, SHEET

ANSWERS = Path("reports/llm_answers.csv")

MODEL, REVISION = "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"


def prompt(description, categories):
    options = "\n".join(f"- {c.category}: {c.gebiz_heading} ({c.gebiz_subcategories})" for c in categories.itertuples())
    return (f"Singapore government tenders are sorted into these categories:\n{options}\n\n"
            f"Tender: {description}\n\nWhat is mainly being bought? Answer with one category name from the list and nothing else.")


def next_tokens(options, so_far, end):
    """What may come next if the answer has to spell one of the options."""
    if end in so_far:
        return [end]
    n = len(so_far)
    fits = [o for o in options if o[:n] == so_far]
    if not fits:
        raise ValueError(f"{so_far} does not start any option")
    return sorted({o[n] if len(o) > n else end for o in fits})


def ask(prompts, names, batch=8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).to(device)
    # left alone it often answers with a name of its own, such as "consultancy"
    options = [tok(n, add_special_tokens=False)["input_ids"] for n in names]
    for i in range(0, len(prompts), batch):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for p in prompts[i:i + batch]]
        x = tok(chats, return_tensors="pt", padding=True).to(device)
        start = x["input_ids"].shape[1]
        with torch.no_grad():
            y = model.generate(**x, max_new_tokens=max(map(len, options)) + 1, do_sample=False,
                               prefix_allowed_tokens_fn=lambda _, ids: next_tokens(options, ids[start:].tolist(), tok.eos_token_id))
        yield from tok.batch_decode(y[:, start:], skip_special_tokens=True)


def main(tenders, categories):
    names = list(categories.category)
    answers = list(ask([prompt(t, categories) for t in tenders.tender_description], names))
    assert set(answers) <= set(names)
    ANSWERS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"tender_no": tenders.tender_no, "category": answers}).to_csv(ANSWERS, index=False)


if __name__ == "__main__":
    main(pd.read_csv(SHEET, dtype=str), pd.read_csv(CATEGORIES))
