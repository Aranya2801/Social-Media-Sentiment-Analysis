"""Classify your own tweets with the char model trained on TweetEval.

    python -m smsa.predict "can't believe how good this was 😍"
    python -m smsa.predict --task emotion --file tweets.txt

The first run for a task trains the model (sentiment takes about half a
minute on a laptop) and caches it under models/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .data import ROOT, load_task
from .models import make_model
from .normalize import normalize

CACHE = ROOT / "models"


def get_model(task: str):
    CACHE.mkdir(exist_ok=True)
    p = CACHE / f"{task}_char.joblib"
    if p.exists():
        return joblib.load(p)
    chosen = ROOT / "results" / "chosen_c.json"
    C = json.loads(chosen.read_text()).get(f"{task}/char", 1.0) if chosen.exists() else 1.0
    t = load_task(task)
    m = make_model("char", C).fit([normalize(x) for x in t.train.texts], t.train.labels)
    joblib.dump((m, t.label_names), p)
    return m, t.label_names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--task", default="sentiment", choices=["sentiment", "emotion", "irony", "offensive", "hate"])
    ap.add_argument("--file", type=Path, help="one tweet per line")
    args = ap.parse_args()
    texts = list(args.text)
    if args.file:
        texts += [x for x in args.file.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not texts:
        ap.error("give some text or --file")
    model, names = get_model(args.task)
    probs = model.predict_proba([normalize(t) for t in texts])
    for t, pr in zip(texts, probs):
        top = pr.argmax()
        print(f"{names[top]:>14s} {pr[top]:.2f}  {t}")


if __name__ == "__main__":
    main()
