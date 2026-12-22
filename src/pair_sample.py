"""Draw supplier pairs to label by hand, the same number from each score band."""
import sys

import pandas as pd

BANDS = [80, 90, 101]
NAMES = ["80-90", "90-100"]


def bands(pairs):
    return pd.cut(pairs.score, BANDS, right=False, labels=NAMES).astype(str)


def band_counts(pairs):
    return bands(pairs).value_counts().sort_index()


def draw_pairs(pairs, n, seed):
    picked = pairs.groupby(bands(pairs), group_keys=False)[["a", "b"]].apply(
        lambda g: g.sample(min(n, len(g)), random_state=seed))
    # the score stays out of the sheet so it cannot steer the answer
    picked = picked.sample(frac=1, random_state=seed).reset_index(drop=True)
    picked.insert(0, "pair_id", range(1, len(picked) + 1))
    return picked.assign(same_supplier=None, note=None)


if __name__ == "__main__":
    pairs = pd.read_csv(sys.argv[1], keep_default_na=False)
    draw_pairs(pairs, n=50, seed=42).to_csv("data/labels/supplier_pairs_to_label.csv", index=False, mode="x")
    counts = band_counts(pairs)
    counts.rename_axis("band").rename("n_pairs").to_csv("data/labels/supplier_pair_band_counts.csv")
    print(counts.to_string())
