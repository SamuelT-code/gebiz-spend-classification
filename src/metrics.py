import numpy as np

Z = 1.96


def macro_f1(y, p):
    """Averaged over the classes that occur in y, so a class missing from a resample is not a zero."""
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean([2 * np.sum((y == c) & (p == c)) / (np.sum(y == c) + np.sum(p == c)) for c in np.unique(y)]))


def accuracy(y, p):
    return float(np.mean(np.asarray(y) == np.asarray(p)))


def resamples(size, n=1000, seed=42):
    return np.random.default_rng(seed).integers(0, size, (n, size))


def interval(values):
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def bootstrap(fn, *arrays):
    arrays = [np.asarray(a) for a in arrays]
    if arrays[0].dtype.kind not in "biuf":
        # numbers compare much faster than strings
        codes = np.unique(np.concatenate(arrays), return_inverse=True)[1]
        arrays = codes.reshape(len(arrays), -1)
    return interval([fn(*(a[i] for a in arrays)) for i in resamples(len(arrays[0]))])


def paired_gain(y, a, b):
    """Macro-F1 of a minus b, with both scored on the same resamples."""
    low, high = bootstrap(lambda y, a, b: macro_f1(y, a) - macro_f1(y, b), y, a, b)
    return {"gain": macro_f1(y, a) - macro_f1(y, b), "low": low, "high": high}


def coverage(y, p, conf, threshold):
    auto = np.asarray(conf) >= threshold
    n = int(auto.sum())
    return {"coverage": n / len(auto), "n_auto": n,
            "accuracy": accuracy(np.asarray(y)[auto], np.asarray(p)[auto]) if n else float("nan")}


def choose_threshold(y, p, conf, target=0.9, min_auto=20, z=0):
    """Lowest threshold that keeps the target there and at every higher one covering min_auto tenders.

    With z above 0 the lower end of the interval at that threshold has to reach the target too.
    """
    grid = [(t / 100, coverage(y, p, conf, t / 100)) for t in range(100)]
    grid = [(t, c) for t, c in grid if c["n_auto"] >= min_auto]
    best = None
    for t, c in reversed(grid):
        if c["accuracy"] < target:
            break
        if wilson(c["accuracy"] * c["n_auto"], c["n_auto"], z)[0] >= target - 1e-9:
            best = {"threshold": t, "reached": True, **c}
    if best is None:
        t, c = max(grid, key=lambda g: g[1]["accuracy"])
        best = {"threshold": t, "reached": False, **c}
    return best


def cohen(a, b):
    chance = sum(np.mean(a == c) * np.mean(b == c) for c in np.unique(a))
    return float((np.mean(a == b) - chance) / (1 - chance)) if chance < 1 else float("nan")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    low, high = bootstrap(cohen, a, b)
    return {"n": len(a), "agreement": accuracy(a, b), "kappa": cohen(a, b), "low": low, "high": high}


def wilson(hits, n, z=Z):
    p, d = hits / n, 1 + z**2 / n
    mid, half = p + z**2 / (2 * n), z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    return float((mid - half) / d), float((mid + half) / d)
