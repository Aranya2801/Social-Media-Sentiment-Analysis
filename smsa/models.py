"""The models: two linear baselines that are hard to beat on small tweet sets,
plus VADER as a no-training reference for sentiment."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .normalize import tokenize

C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def _identity(x):
    return x


def make_model(kind: str, C: float = 1.0, seed: int = 0) -> Pipeline:
    if kind == "word":
        vec = TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            lowercase=False,  # the normaliser decides
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
        )
    elif kind == "char":
        vec = TfidfVectorizer(
            analyzer="char_wb",
            lowercase=False,
            ngram_range=(2, 5),
            min_df=2,
            sublinear_tf=True,
            max_features=300_000,
        )
    else:
        raise ValueError(kind)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed)
    return Pipeline([("vec", vec), ("clf", clf)])


class Vader:
    """VADER compound score with the usual +-0.05 cut-offs.

    3 classes for TweetEval sentiment (0 neg, 1 neu, 2 pos); for binary data
    the neutral band is split at zero.
    """

    def __init__(self, n_classes: int = 3):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.sia = SentimentIntensityAnalyzer()
        self.n_classes = n_classes

    def scores(self, texts: list[str]) -> np.ndarray:
        return np.array([self.sia.polarity_scores(t)["compound"] for t in texts])

    def predict(self, texts: list[str]) -> np.ndarray:
        s = self.scores(texts)
        if self.n_classes == 2:
            return (s >= 0).astype(int)
        return np.where(s >= 0.05, 2, np.where(s <= -0.05, 0, 1))


def top_features(model: Pipeline, label: int, k: int = 15) -> list[tuple[str, float]]:
    vec, clf = model.named_steps["vec"], model.named_steps["clf"]
    names = vec.get_feature_names_out()
    coef = clf.coef_[0] if clf.coef_.shape[0] == 1 else clf.coef_[label]
    if clf.coef_.shape[0] == 1 and label == 0:
        coef = -coef
    idx = np.argsort(-coef)[:k]
    return [(names[i], float(coef[i])) for i in idx]
