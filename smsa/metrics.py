"""Metrics from confusion matrices, so the bootstrap stays fast."""

from __future__ import annotations

import numpy as np


def confusion(y: np.ndarray, p: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def _prf(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    pred = cm.sum(0)
    gold = cm.sum(1)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, gold, out=np.zeros_like(tp), where=gold > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1


def from_cm(cm: np.ndarray, metric: str) -> float:
    prec, rec, f1 = _prf(cm)
    if metric == "macro_recall":
        return float(rec.mean())
    if metric == "macro_f1":
        return float(f1.mean())
    if metric == "f1_pos":
        return float(f1[1])
    if metric == "accuracy":
        return float(np.trace(cm) / cm.sum())
    raise ValueError(metric)


def score(y, p, metric: str, k: int | None = None) -> float:
    y, p = np.asarray(y), np.asarray(p)
    k = k or int(max(y.max(), p.max()) + 1)
    return from_cm(confusion(y, p, k), metric)


def paired_bootstrap(y, p_a, p_b, metric: str, n: int = 1000, seed: int = 0, k: int | None = None):
    """Difference score(b) - score(a) with a 95% percentile interval.

    Both systems are scored on the same resampled test items each round.
    Returns (delta, lo, hi, p) where p is the share of rounds in which the sign
    flips (a rough two-sided p-value)."""
    y, p_a, p_b = map(np.asarray, (y, p_a, p_b))
    k = k or int(max(y.max(), p_a.max(), p_b.max()) + 1)
    rng = np.random.default_rng(seed)
    m = len(y)
    delta = score(y, p_b, metric, k) - score(y, p_a, metric, k)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        diffs[i] = from_cm(confusion(y[idx], p_b[idx], k), metric) - from_cm(confusion(y[idx], p_a[idx], k), metric)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pval = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(delta), float(lo), float(hi), float(min(pval, 1.0))
