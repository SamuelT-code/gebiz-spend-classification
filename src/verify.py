"""Recompute the test results from the frozen predictions and compare. Does not touch the opening log."""
import json
import math

from dataset import load
from open_test import RESULTS, read_frozen, read_preds, score


def differences(want, got, path=""):
    if isinstance(want, dict) and isinstance(got, dict) and want.keys() == got.keys():
        return [x for k in want for x in differences(want[k], got[k], f"{path}.{k}" if path else k)]
    if isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        return [x for i, (a, b) in enumerate(zip(want, got)) for x in differences(a, b, f"{path}[{i}]")]
    numbers = all(isinstance(v, (int, float)) for v in (want, got))
    same = want == got or numbers and (math.isclose(want, got, abs_tol=1e-9) or math.isnan(want) and math.isnan(got))
    return [] if same else [f"{path}: {want} became {got}"]


if __name__ == "__main__":
    frozen = read_frozen()
    bad = differences(json.loads(RESULTS.read_text()), json.loads(json.dumps(score(load(), read_preds(frozen), frozen))))
    if bad:
        raise SystemExit("The results do not reproduce:\n" + "\n".join(bad[:10]))
    print(f"{RESULTS} reproduces from the frozen predictions.")
