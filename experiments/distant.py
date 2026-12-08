"""Experiment 2: how much are emoticon-labelled tweets worth?

Human labels: TweetEval sentiment train, positive and negative tweets only.
Distant labels: NLTK twitter_samples (labelled by :) / :( ), emoticons removed.
Test: TweetEval sentiment test, positive and negative only.

For a range of human-label budgets we train on human labels alone and on
human + all distant tweets, 5 random draws each. C is fixed at 1.0 because
there is no fair way to tune it on 100 examples.

Also checks what happens if the emoticons are left in the distant data.

Writes results/distant_curve.csv and results/distant_emoticons.csv
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from smsa.data import RAW, load_distant, load_task
from smsa.metrics import score
from smsa.models import Vader, make_model
from smsa.normalize import normalize

OUT = Path(__file__).resolve().parent.parent / "results"
BUDGETS = [100, 300, 1000, 3000, 10000]
SEEDS = range(5)


def binary(split):
    keep = [i for i, y in enumerate(split.labels) if y != 1]
    return [split.texts[i] for i in keep], np.array([1 if split.labels[i] == 2 else 0 for i in keep])


def distant_with_emoticons():
    z = zipfile.ZipFile(RAW / "twitter_samples.zip")
    texts, labels = [], []
    for name, y in (("positive_tweets.json", 1), ("negative_tweets.json", 0)):
        for line in io.StringIO(z.read(f"twitter_samples/{name}").decode("utf-8")):
            t = json.loads(line)["text"]
            t = re.sub(r"https?://\S+", "http", t)
            t = re.sub(r"@\w+", "@user", t)
            texts.append(t)
            labels.append(y)
    return texts, np.array(labels)


def main():
    task = load_task("sentiment")
    h_text, h_y = binary(task.train)
    te_text, te_y = binary(task.test)
    d = load_distant()
    d_text, d_y = d.texts, np.array(d.labels)

    norm = lambda xs: [normalize(t) for t in xs]  # noqa: E731
    h_n, te_n, d_n = norm(h_text), norm(te_text), norm(d_text)
    print(f"human {len(h_n)} ({h_y.mean():.1%} pos)  distant {len(d_n)}  test {len(te_n)} ({te_y.mean():.1%} pos)")

    rows = []

    def run(kind, X, y, cond, n, seed):
        m = make_model(kind, 1.0).fit(X, y)
        p = m.predict(te_n)
        rows.append(dict(model=kind, condition=cond, n_human=n, seed=seed,
                         macro_f1=score(te_y, p, "macro_f1", 2), accuracy=score(te_y, p, "accuracy", 2)))

    rng_all = np.arange(len(h_n))
    for kind in ("word", "char"):
        run(kind, d_n, d_y, "distant only", 0, 0)
        for n in BUDGETS + [len(h_n)]:
            for seed in SEEDS if n < len(h_n) else [0]:
                idx = rng_all if n == len(h_n) else np.random.default_rng(seed).choice(rng_all, n, replace=False)
                X = [h_n[i] for i in idx]
                y = h_y[idx]
                run(kind, X, y, "human", n, seed)
                run(kind, X + d_n, np.concatenate([y, d_y]), "human + distant", n, seed)
            print(kind, n, "done", flush=True)

    vp = Vader(2).predict(te_text)
    rows.append(dict(model="vader", condition="no training", n_human=0, seed=0,
                     macro_f1=score(te_y, vp, "macro_f1", 2), accuracy=score(te_y, vp, "accuracy", 2)))
    pd.DataFrame(rows).to_csv(OUT / "distant_curve.csv", index=False, float_format="%.4f")

    # emoticons left in: great on a held-out slice of the same data, useless elsewhere
    e_text, e_y = distant_with_emoticons()
    rows = []
    for variant, X, y in (("emoticons kept", e_text, e_y), ("emoticons removed", d_text, d_y)):
        Xn = norm(X)
        tr, ho, ytr, yho = train_test_split(Xn, y, test_size=0.1, random_state=13, stratify=y)
        m = make_model("word", 1.0).fit(tr, ytr)
        rows.append(dict(variant=variant,
                         heldout_distant_acc=score(yho, m.predict(ho), "accuracy", 2),
                         semeval_macro_f1=score(te_y, m.predict(te_n), "macro_f1", 2),
                         semeval_acc=score(te_y, m.predict(te_n), "accuracy", 2)))
    pd.DataFrame(rows).to_csv(OUT / "distant_emoticons.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
