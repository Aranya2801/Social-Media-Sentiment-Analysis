"""Download and load the datasets.

TweetEval (Barbieri et al., 2020) keeps every task as three plain text files
per split. Users are already replaced with "@user" and links with "http".

The NLTK twitter_samples corpus is 5k positive / 5k negative tweets that were
collected by searching for :) and :( . The emoticons are still in the text,
so they have to be stripped before the labels mean anything.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

TWEETEVAL_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/{task}/{file}"
PREDICTIONS_URL = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/predictions/{task}.txt"
TWITTER_SAMPLES_URL = (
    "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/twitter_samples.zip"
)

TASKS = ["sentiment", "emotion", "irony", "offensive", "hate"]
SPLITS = ["train", "val", "test"]

# Official TweetEval metric for each task.
#   sentiment: macro recall (SemEval-2017 4A)
#   irony:     F1 of the ironic class
#   others:    macro F1
METRIC = {
    "sentiment": "macro_recall",
    "emotion": "macro_f1",
    "irony": "f1_pos",
    "offensive": "macro_f1",
    "hate": "macro_f1",
}


@dataclass
class Split:
    texts: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.texts)


@dataclass
class Task:
    name: str
    label_names: list[str]
    train: Split
    val: Split
    test: Split


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def download(force: bool = False) -> None:
    for task in TASKS:
        out = RAW / "tweeteval" / task
        out.mkdir(parents=True, exist_ok=True)
        files = ["mapping.txt"] + [f"{s}_{k}.txt" for s in SPLITS for k in ("text", "labels")]
        for f in files:
            p = out / f
            if p.exists() and not force:
                continue
            print("get", task, f)
            p.write_bytes(_fetch(TWEETEVAL_URL.format(task=task, file=f)))

    # test predictions of the TweetEval authors' Twitter-retrained RoBERTa,
    # used as a strong reference in the slice analyses
    out = RAW / "tweeteval_predictions"
    out.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        p = out / f"{task}.txt"
        if not p.exists() or force:
            print("get predictions", task)
            p.write_bytes(_fetch(PREDICTIONS_URL.format(task=task)))

    p = RAW / "twitter_samples.zip"
    if not p.exists() or force:
        print("get twitter_samples.zip")
        p.write_bytes(_fetch(TWITTER_SAMPLES_URL))


def _read_lines(p: Path) -> list[str]:
    # TweetEval text files end every line with a space; keep the text otherwise untouched
    return [line.rstrip("\n").strip() for line in p.read_text(encoding="utf-8").splitlines()]


def load_task(task: str) -> Task:
    d = RAW / "tweeteval" / task
    if not d.exists():
        raise FileNotFoundError(f"{d} missing, run `python -m smsa.data` first")
    names = []
    for line in _read_lines(d / "mapping.txt"):
        if line:
            names.append(line.split("\t")[1])
    splits = {}
    for s in SPLITS:
        texts = _read_lines(d / f"{s}_text.txt")
        labels = [int(x) for x in _read_lines(d / f"{s}_labels.txt") if x != ""]
        assert len(texts) == len(labels), (task, s, len(texts), len(labels))
        splits[s] = Split(texts, labels)
    return Task(task, names, splits["train"], splits["val"], splits["test"])


def load_roberta_predictions(task: str) -> list[int]:
    p = RAW / "tweeteval_predictions" / f"{task}.txt"
    return [int(x) for x in p.read_text().split()]


# :) :-) :D :( :-( ;) :P <3 and friends, in either direction
EMOTICON_RE = re.compile(
    r"(?:(?<=\s)|^)(?:[:;=8xX][\-o\*']?[\)\]\(\[dDpP/\\:\}\{@\|3]+|[\)\]\(\[dDpP/\\\{\}@\|]+[\-o\*']?[:;=8]|<3+|</3+)(?=\s|$)"
)


def strip_emoticons(text: str) -> str:
    text = EMOTICON_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_distant() -> Split:
    """NLTK emoticon-labelled tweets, emoticons removed. 1 = positive, 0 = negative.

    Mentions and links are rewritten the same way TweetEval does it so the two
    sources look alike to a model.
    """
    z = zipfile.ZipFile(RAW / "twitter_samples.zip")
    texts, labels = [], []
    for name, y in (("positive_tweets.json", 1), ("negative_tweets.json", 0)):
        raw = z.read(f"twitter_samples/{name}").decode("utf-8")
        for line in io.StringIO(raw):
            t = json.loads(line)["text"]
            t = re.sub(r"https?://\S+", "http", t)
            t = re.sub(r"@\w+", "@user", t)
            t = strip_emoticons(t)
            if len(t.split()) < 2:
                continue
            texts.append(t)
            labels.append(y)
    return Split(texts, labels)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="download TweetEval + NLTK twitter_samples")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    download(args.force)
    for t in TASKS:
        task = load_task(t)
        print(f"{t:10s} train {len(task.train):6d}  val {len(task.val):5d}  test {len(task.test):6d}  {task.label_names}")
    d = load_distant()
    print(f"distant    {len(d)} tweets, {sum(d.labels)} positive")
