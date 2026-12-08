"""Experiment 1: which normalisation steps matter, on every TweetEval task.

For each task and model, C is picked on the validation set with the full
pipeline and then kept fixed, so the ablations only change the text.

Writes
  results/ablation_scores.csv   one row per task/model/config/split
  results/ablation_preds.csv.gz predictions, for the bootstrap in analyze.py
  results/chosen_c.json
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smsa.data import METRIC, TASKS, load_task
from smsa.metrics import score
from smsa.models import C_GRID, Vader, make_model
from smsa.normalize import ABLATIONS, FULL, normalize

OUT = Path(__file__).resolve().parent.parent / "results"
MODELS = ["word", "char"]


def main():
    OUT.mkdir(exist_ok=True)
    rows, preds, chosen = [], [], {}
    for task_name in TASKS:
        task = load_task(task_name)
        metric = METRIC[task_name]
        k = len(task.label_names)
        cache = {}

        def texts(split, cfg_name):
            key = (split, cfg_name)
            if key not in cache:
                cache[key] = [normalize(t, ABLATIONS[cfg_name]) for t in getattr(task, split).texts]
            return cache[key]

        y = {s: np.array(getattr(task, s).labels) for s in ("train", "val", "test")}

        for kind in MODELS:
            t0 = time.time()
            best = None
            for C in C_GRID:
                m = make_model(kind, C).fit(texts("train", "full"), y["train"])
                v = score(y["val"], m.predict(texts("val", "full")), metric, k)
                if best is None or v > best[1]:
                    best = (C, v)
            C = best[0]
            chosen[f"{task_name}/{kind}"] = C
            for cfg_name in ABLATIONS:
                m = make_model(kind, C).fit(texts("train", cfg_name), y["train"])
                for split in ("val", "test"):
                    p = m.predict(texts(split, cfg_name))
                    rows.append(dict(task=task_name, model=kind, config=cfg_name, split=split,
                                     metric=metric, score=score(y[split], p, metric, k),
                                     accuracy=score(y[split], p, "accuracy", k), C=C))
                    if split == "test":
                        preds.append(pd.DataFrame(dict(task=task_name, model=kind, config=cfg_name,
                                                       idx=np.arange(len(p)), pred=p)))
            print(f"{task_name:10s} {kind:5s} C={C:<5} full test "
                  f"{[r['score'] for r in rows if r['task']==task_name and r['model']==kind and r['config']=='full' and r['split']=='test'][0]:.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

        if task_name == "sentiment":
            vader = Vader(3)
            for cfg_name in ("raw", "full"):
                # VADER wants the original casing and emoji, so only repair/hashtags differ here
                cfg = ABLATIONS["raw"] if cfg_name == "raw" else FULL.changed(emoji="keep", lowercase=False, elongation=False)
                for split in ("val", "test"):
                    p = vader.predict([normalize(t, cfg) for t in getattr(task, split).texts])
                    rows.append(dict(task=task_name, model="vader", config=cfg_name, split=split, metric=metric,
                                     score=score(y[split], p, metric, k), accuracy=score(y[split], p, "accuracy", k), C=np.nan))
                    if split == "test":
                        preds.append(pd.DataFrame(dict(task=task_name, model="vader", config=cfg_name,
                                                       idx=np.arange(len(p)), pred=p)))

    pd.DataFrame(rows).to_csv(OUT / "ablation_scores.csv", index=False, float_format="%.4f")
    with gzip.open(OUT / "ablation_preds.csv.gz", "wt") as f:
        pd.concat(preds).to_csv(f, index=False)
    (OUT / "chosen_c.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    main()
