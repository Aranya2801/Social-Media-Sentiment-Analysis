"""Tiny synthetic data, so the tests run without downloading anything."""

import numpy as np

from smsa.models import Vader, make_model, top_features
from smsa.normalize import normalize

POS = ["love this so much", "great game tonight", "best day ever", "so happy for you", "amazing show"]
NEG = ["hate this so much", "awful game tonight", "worst day ever", "so sad for you", "terrible show"]


def _data():
    X = [normalize(t) for t in POS * 4 + NEG * 4]
    y = np.array([1] * 20 + [0] * 20)
    return X, y


def test_word_and_char_models_fit_toy_data():
    X, y = _data()
    for kind in ("word", "char"):
        m = make_model(kind, C=10).fit(X, y)
        assert (m.predict(X) == y).mean() == 1.0


def test_top_features_point_the_right_way():
    X, y = _data()
    m = make_model("word", C=10).fit(X, y)
    pos = [f for f, _ in top_features(m, 1, 5)]
    neg = [f for f, _ in top_features(m, 0, 5)]
    assert any(w in pos for w in ("love", "great", "best", "happy", "amazing"))
    assert any(w in neg for w in ("hate", "awful", "worst", "sad", "terrible"))


def test_vader_three_way():
    v = Vader(3)
    assert list(v.predict(["I love it!", "It is a table.", "I hate it."])) == [2, 1, 0]
