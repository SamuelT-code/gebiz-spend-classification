import numpy as np
import pandas as pd
import pytest

WORDS = {"construction": "road works", "it_telecom": "software licences", "facilities": "cleaning services"}


@pytest.fixture
def labelled():
    """300 easy tenders over four financial years, the shape dataset.load returns."""
    rng, rows = np.random.default_rng(0), []
    for i in range(300):
        label = list(WORDS)[i % 3]
        fy = 2021 + i % 4
        split = "test" if fy == 2024 and i % 8 == 7 else "train"
        rows.append((f"T{i:03d}", pd.Timestamp(fy, 5, 1), f"{WORDS[label]} {'abcdefgh'[rng.integers(8)]}{'xyz'[i % 3]}", label, fy, split))
    d = pd.DataFrame(rows, columns=["tender_no", "award_date", "text", "label", "fiscal_year", "split"])
    d.loc[[0, 1, 7], "label"] = "unclear"
    return d
