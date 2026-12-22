"""Label tenders in the terminal, one key each. Saves after every answer, so quitting is safe.

The award date stays hidden, otherwise it would show which tenders are in the test set.
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd

SHEET, SPLIT, CATEGORIES = "data/labels/tenders.csv", Path("data/labels/split.json"), Path("docs/categories.csv")


def load_keys(path):
    d = pd.read_csv(path, dtype=str)
    if d.key.duplicated().any() or d.key.isin(["q", "u", "x", "?"]).any():
        raise SystemExit(f"Keys in {path} must be unique and cannot be q, u, x or ?.")
    return dict(zip(d.key, d.category)) | {"x": "unclear"}


def save(d, path):
    # a full copy first, so a crash cannot leave half a file
    d.to_csv(f"{path}.tmp", index=False)
    os.replace(f"{path}.tmp", path)


def explain(path):
    d = pd.read_csv(path, dtype=str)
    return "\n".join(f"[{r.key}] {r.gebiz_heading}: {r.gebiz_subcategories}" for r in d.itertuples())


def run(path, keys, ask=input, show=print, clock=time.monotonic, explain=""):
    d = pd.read_csv(path, dtype=str)
    d[["category", "note"]] = d[["category", "note"]].astype(object)
    menu = "  ".join(f"[{k}] {v}" for k, v in keys.items())
    done, times = [], Path(path).with_name(Path(path).stem + "_times.csv")
    if not times.exists():
        times.write_text("tender_no,seconds\n")
    while d.category.isna().any():
        i = d.index[d.category.isna()][0]
        show(f"\n{d.category.notna().sum() + 1}/{len(d)}  {d.at[i, 'tender_description']}\n  {d.at[i, 'agency']}\n")
        start = clock()
        key, _, note = ask(f"{menu}  [u] undo  [q] quit  [?] what is in each category\n> ").strip().partition(" ")
        if key == "q":
            break
        if key == "?":
            show(explain)
            continue
        if key == "u" and done:
            d.loc[done.pop(), ["category", "note"]] = None
        elif key in keys:
            d.at[i, "category"], d.at[i, "note"] = keys[key], note or None
            done.append(i)
            with times.open("a") as f:
                f.write(f"{d.at[i, 'tender_no']},{clock() - start:.0f}\n")
        else:
            show("Unknown key.")
            continue
        save(d, path)


if __name__ == "__main__":
    for needed in (SPLIT, CATEGORIES):
        if not needed.exists():
            raise SystemExit(f"{needed} is missing.")
    run(sys.argv[1] if len(sys.argv) > 1 else SHEET, load_keys(CATEGORIES), explain=explain(CATEGORIES))
