"""Label a sheet in the terminal, one key per row. Saves after every answer.

    python src/label_cli.py pairs
"""
import sys

import pandas as pd


def run(path, target, columns, keys, ask=input, show=print):
    d = pd.read_csv(path, dtype=str)
    d[[target, "note"]] = d[[target, "note"]].astype(object)
    menu = "  ".join(f"[{k}] {v}" for k, v in keys.items())
    done = []
    while d[target].isna().any():
        i = d.index[d[target].isna()][0]
        show(f"\n{d[target].notna().sum() + 1}/{len(d)}\n" + "\n".join(f"  {d.at[i, c]}" for c in columns))
        key, _, note = ask(f"{menu}  [u] undo  [q] quit > ").strip().partition(" ")
        if key == "q":
            break
        if key == "u" and done:
            d.loc[done.pop(), [target, "note"]] = None
        elif key in keys:
            d.at[i, target], d.at[i, "note"] = keys[key], note or None
            done.append(i)
        else:
            show("Unknown key.")
            continue
        d.to_csv(path, index=False)


SHEETS = {
    "pairs": ("data/labels/supplier_pairs_to_label.csv", "same_supplier", ["a", "b"], {"1": "1", "0": "0"}),
}

if __name__ == "__main__":
    run(*SHEETS[sys.argv[1]])
