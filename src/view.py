"""What the app shows, without any Streamlit in it."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
FILES = ["reports/second/frozen.json", "reports/second/results.json", "app_data/summary.parquet", "app_data/mixups.csv",
         "app_data/example.csv", "app_data/example_answers.csv", "docs/categories.csv", "data/SOURCE.json"]
TARGET = 0.9


def model_needs(small, root=ROOT):
    """What is missing before a file of your own can be sorted. The model is too large for GitHub."""
    return (([] if (root / f"models/{small}").is_dir() else [f"models/{small}"])
            + [f"the {p} package" for p in ("torch", "transformers") if importlib.util.find_spec(p) is None])


def right(v):
    # 89.9% must not round up to the target
    return f"{v:.1%}" if v < TARGET <= round(v, 2) else f"{v:.0%}"


def years(start):
    return f"{start}/{(start + 1) % 100:02d}"


def money(v):
    return f"S${v / 1e9:.1f} billion" if v >= 1e9 else f"S${v / 1e6:.0f} million" if v >= 1e6 else f"S${v:,.0f}"


def label(v, measure):
    return f"{v:,}" if measure == "tenders" else money(v).replace(" billion", "bn").replace(" million", "m")


def amounts(s, measure, by="category"):
    """Per category, or per another column: the total and the part with a certain category."""
    column = {"tenders": "tenders", "value": "value_sgd"}[measure]
    s = s.assign(amount=s[column], sure=s[column].where(s.source != "review", 0))
    return s.groupby(by, as_index=False)[["amount", "sure"]].sum().sort_values("amount", ascending=False, ignore_index=True)


def lead(s, names):
    n, v = amounts(s, "tenders"), amounts(s, "value")
    most, richest = n.iloc[0], v.iloc[0]
    line = f"**{names[most.category]}** has the most tenders, {most.amount:,} of {n.amount.sum():,}"
    of = f"{money(richest.amount)} of {money(v.amount.sum())}"
    if v.amount.sum() == 0:
        return line + "."
    if most.category == richest.category:
        return f"{line}, and the most money, about {of}."
    return f"{line}. **{names[richest.category]}** has the most money, about {of}."
