"""Label tenders in the terminal, one key each. Saves after every answer, so quitting is safe.

The award date stays hidden, otherwise it would show which tenders are in the test set.
"""
import sys
from pathlib import Path

import pandas as pd

SHEET, SPLIT, CATEGORIES = "data/labels/tenders.csv", Path("data/labels/split.json"), Path("docs/categories.csv")


def load_keys(path):
    d = pd.read_csv(path, dtype=str)
    if d.key.duplicated().any() or d.key.isin(["q", "u", "x"]).any():
        raise SystemExit(f"Keys in {path} must be unique and cannot be q, u or x.")
    return dict(zip(d.key, d.category)) | {"x": "unclear"}


def run(path, keys, ask=input, show=print):
    d = pd.read_csv(path, dtype=str)
    d[["category", "note"]] = d[["category", "note"]].astype(object)
    menu = "  ".join(f"[{k}] {v}" for k, v in keys.items())
    done = []
    while d.category.isna().any():
        i = d.index[d.category.isna()][0]
        show(f"\n{d.category.notna().sum() + 1}/{len(d)}  {d.at[i, 'tender_description']}\n  {d.at[i, 'agency']}\n")
        key, _, note = ask(f"{menu}  [u] undo  [q] quit\n> ").strip().partition(" ")
        if key == "q":
            break
        if key == "u" and done:
            d.loc[done.pop(), ["category", "note"]] = None
        elif key in keys:
            d.at[i, "category"], d.at[i, "note"] = keys[key], note or None
            done.append(i)
        else:
            show("Unknown key.")
            continue
        d.to_csv(path, index=False)


if __name__ == "__main__":
    for needed in (SPLIT, CATEGORIES):
        if not needed.exists():
            raise SystemExit(f"{needed} is missing.")
    run(sys.argv[1] if len(sys.argv) > 1 else SHEET, load_keys(CATEGORIES))
