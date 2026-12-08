import numpy as np
import pytest
from sklearn.metrics import f1_score, recall_score

from smsa.metrics import paired_bootstrap, score

rng = np.random.default_rng(0)
Y = rng.integers(0, 3, 500)
P = np.where(rng.random(500) < 0.7, Y, rng.integers(0, 3, 500))


def test_macro_metrics_match_sklearn():
    assert score(Y, P, "macro_f1") == pytest.approx(f1_score(Y, P, average="macro"))
    assert score(Y, P, "macro_recall") == pytest.approx(recall_score(Y, P, average="macro"))


def test_f1_pos_matches_sklearn():
    y, p = (Y > 1).astype(int), (P > 1).astype(int)
    assert score(y, p, "f1_pos") == pytest.approx(f1_score(y, p))


def test_bootstrap_same_system_is_zero():
    d, lo, hi, p = paired_bootstrap(Y, P, P, "macro_f1", n=200)
    assert d == 0 and lo == 0 and hi == 0


def test_bootstrap_detects_clear_gain():
    better = np.where(rng.random(500) < 0.5, Y, P)
    d, lo, hi, p = paired_bootstrap(Y, P, better, "macro_f1", n=300)
    assert d > 0 and lo > 0 and p < 0.05
