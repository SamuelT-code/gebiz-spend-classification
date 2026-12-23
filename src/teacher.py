"""Let a larger open-weights LLM sort tenders after reading the labelling guide and the tenders labelled by hand.

src/kaggle_export.py writes the prompts and src/kaggle_run.py runs it on a GPU. Needs requirements-models.txt.
"""
import functools
from pathlib import Path

import pandas as pd

from dataset import folds
from predictions import final_train

MODEL, REVISION = "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"
OLDER = 2000
OUT = Path("reports/second")
MARK = "<<question>>"


def rounds(d, rest, audit, test_from, n=OLDER):
    """For each fold and for the final model: labelled tenders, unlabelled older ones, and the ones to predict.

    The number of unlabelled tenders never changes, so that every model is about equally sure of itself.
    """
    parts = [(year, train, pd.Timestamp(int(year), 4, 1), val) for year, train, val in folds(d)]
    parts.append(("final", final_train(d), test_from, pd.concat([d[d.split == "test"], audit])))
    for name, labelled, until, ask in parts:
        yield name, labelled, rest[rest.award_date < until].sample(n, random_state=42), ask


def line(t):
    # capitals cost about twice the tokens
    text = t.tender_description.lower() if t.tender_description.isupper() else t.tender_description
    return f"{' '.join(text.split())} (buyer: {t.agency})"


def shared_prompt(guide, categories, labelled):
    """The part all tenders of a round have in common, so the LLM only has to read it once."""
    options = "\n".join(f"- {c.category}: {c.gebiz_heading} ({c.gebiz_subcategories})" for c in categories.itertuples())
    examples = "\n".join(f"{line(t)} -> {t.category}" for t in labelled.sample(frac=1, random_state=42).itertuples())
    return (f"Singapore government tenders are sorted into these categories:\n{options}\n\n{guide}\n\n"
            f"Tenders that are already sorted:\n{examples}\n\n")


def question(t):
    return f"Sort this tender the same way:\n{line(t)}\n\nAnswer with one category name from the list and nothing else."


def questions(parts, everything):
    """What the LLM is asked, by job. The last prompt also gets every tender that is left, split over two GPUs."""
    out = [pd.concat([older, ask]).assign(round=name, job=name) for name, _, older, ask in parts]
    name, labelled, *_ = parts[-1]
    left = everything[~everything.tender_no.isin([*labelled.tender_no, *out[-1].tender_no])]
    q = pd.concat(out + [left[i::2].assign(round=name, job=f"rest{i + 1}") for i in range(2)])
    return q.assign(question=[question(t) for t in q.itertuples()])[["job", "round", "tender_no", "question"]]


@functools.lru_cache
def llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    four_bit = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                  bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, quantization_config=four_bit, dtype=torch.float16, device_map={"": 0})
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION), model.eval()


def next_token_probs(model, shared, rests, options, chunk=1024):
    """How likely each option is as the next token after shared + rest."""
    import torch
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        for part in shared.split(chunk, dim=1):
            model(input_ids=part, past_key_values=cache, logits_to_keep=1)
        for rest in rests:
            logits = model(input_ids=rest, past_key_values=cache, logits_to_keep=1).logits[0, -1, options]
            cache.crop(shared.shape[1])
            yield logits.float().softmax(-1).tolist()


def answer(questions, shared, names):
    """A probability per category for every question, read off the first token of the answer."""
    tok, model = llm()
    first = [tok(n, add_special_tokens=False)["input_ids"][0] for n in names]
    if len(set(first)) < len(names):
        raise ValueError("Two categories start with the same token.")
    before, after = tok.apply_chat_template([{"role": "user", "content": shared + MARK}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False).split(MARK)

    def ids(text):
        return tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)

    print(f"{ids(before).shape[1]} shared tokens, {len(questions)} questions", flush=True)
    proba = pd.DataFrame(next_token_probs(model, ids(before), (ids(q + after) for q in questions.question), first),
                         columns=names, index=pd.Index(questions.tender_no, name="tender_no"))
    if proba.isna().any().any():
        raise ValueError("The LLM gave no valid probabilities for some tenders.")
    return proba


def merged(proba, classes):
    """Small categories were folded into misc, so their probability goes there too."""
    return proba.T.groupby(lambda c: c if c in classes else "misc").sum().T[classes]


def run(job, files):
    q = pd.read_csv(files / "questions.csv", dtype=str, keep_default_na=False)
    q = q[q.job == job]
    prompt = (files / f"prompt_{q['round'].iloc[0]}.txt").read_text()
    OUT.mkdir(parents=True, exist_ok=True)
    answer(q, prompt, pd.read_csv(files / "categories.csv").category.tolist()).to_csv(OUT / f"answers_{job}.csv", float_format="%.6f")
