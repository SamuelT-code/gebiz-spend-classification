"""Clean supplier names with rules, then list the pairs that still look alike."""
import re
import sys

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

LEGAL = {"PTE", "LTD", "PRIVATE", "LIMITED", "LLP"}


def normalise(name):
    name = name.upper().replace("&", " AND ").replace(".", "").replace("'", "")
    words = re.sub(r"[^A-Z0-9]+", " ", name).split()
    core = words[:]
    while core and core[-1] in LEGAL:
        core.pop()
    return " ".join(core or words)


def candidate_pairs(names, min_score=80):
    names = sorted(set(names))
    scores = process.cdist(names, names, scorer=fuzz.token_sort_ratio, score_cutoff=min_score,
                           dtype=np.float32, workers=-1)
    i, j = np.nonzero(np.triu(scores, k=1))
    pairs = pd.DataFrame({"a": np.array(names)[i], "b": np.array(names)[j], "score": scores[i, j]})
    return pairs.sort_values(["score", "a", "b"], ascending=[False, True, True], ignore_index=True)


def cluster_keys(pairs, threshold):
    """Union-find. Merging is transitive, so check the largest clusters by eye."""
    parent = {}

    def root(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for a, b in pairs.loc[pairs.score >= threshold, ["a", "b"]].itertuples(index=False):
        ra, rb = sorted((root(a), root(b)))
        parent[rb] = ra
    return {x: root(x) for x in list(parent)}


if __name__ == "__main__":
    raw = pd.read_csv("data/raw/gebiz.csv", dtype=str).supplier_name
    raw = raw[raw != "Unknown"]
    clean = raw.map(normalise)
    pairs = candidate_pairs(clean)
    pairs.to_csv(sys.argv[1], index=False)
    print(f"raw names {raw.nunique()}, after rules {clean.nunique()}, pairs scoring 80+ {len(pairs)}")
