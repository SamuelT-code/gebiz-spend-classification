"""Precision of supplier matching, weighted back to how many pairs each band really has."""
from math import sqrt

Z = 1.96


def wilson(hits, n):
    p, d = hits / n, 1 + Z**2 / n
    mid, half = p + Z**2 / (2 * n), Z * sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return (mid - half) / d, (mid + half) / d


def weighted_precision(labels, population):
    """`labels` maps band to a list of 0/1 answers, `population` maps band to its pair count."""
    total = sum(population.values())
    out, mean, var = {}, 0, 0
    for band, y in labels.items():
        p, w = sum(y) / len(y), population[band] / total
        low, high = wilson(sum(y), len(y))
        out[band] = {"n": len(y), "precision": p, "low": low, "high": high}
        mean += w * p
        var += w**2 * p * (1 - p) / len(y)
    half = Z * sqrt(var)
    return {"bands": out, "precision_80": mean, "low_80": max(0, mean - half), "high_80": min(1, mean + half)}
