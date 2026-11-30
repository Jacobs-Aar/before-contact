"""Development harness for the streaming pipeline.

Ideas are compared with subject-wise cross-validation inside the training subjects, so the test
subjects are never used to make a choice. Every experiment is appended to a JSON-lines log.

    dev set     recordings of the non-test subjects, excluding their `test_seen` recordings
    folds       the eight training subjects in four pairs; train on six, predict the other two
    layout      a layout-only model run through the same folds labels each dev sample as
                "predictable" (it picks the target) or "hard" (it does not)
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from . import stream
from .stream import PROGRESS, ReachSet

FOLDS = ((1, 5), (2, 6), (3, 7), (4, 10))
DEVICE = os.environ.get("BC_DEVICE", "cuda")
SCENE_HP = dict(groups=("scene",), sides="concat", epochs=30, noise=0.0)


def cached(name: str, build, cache_dir: str = "data/cache"):
    path = Path(cache_dir) / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    obj = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")   # atomic: a killed or requeued job never leaves a half-written cache
    tmp.write_bytes(pickle.dumps(obj, protocol=4))
    os.replace(tmp, path)
    return obj


def dev_part(ds: ReachSet) -> ReachSet:
    return ds.subset(np.isin(ds.split, ("train", "val")))


def cv_predict(ds: ReachSet, hp: dict, seeds=(0,), bias: np.ndarray | None = None, weights: np.ndarray | None = None,
               teacher: np.ndarray | None = None, tta: bool = False, folds=FOLDS) -> np.ndarray:
    """Out-of-fold probabilities [seeds, M, T, 5] for a dev set."""
    out = np.zeros((len(seeds), ds.M, ds.T, stream.MAX_OBJ), np.float32)
    for held in folds:
        te = np.isin(ds.subject, held)
        tr = ~te
        for si, seed in enumerate(seeds):
            m = stream.train_model(ds.subset(tr), hp, seed, device=DEVICE, bias=None if bias is None else bias[tr],
                                   weights=None if weights is None else weights[tr],
                                   teacher=None if teacher is None else teacher[tr])
            out[si, te] = stream.predict(m, ds.subset(te), device=DEVICE, tta=tta)
    return out


def layout_groups(ds: ReachSet, seeds=(0, 1, 2)) -> tuple[np.ndarray, np.ndarray]:
    """(predictable mask [M], out-of-fold layout log-probabilities [M, 5]) from the layout-only model."""
    prob = cv_predict(ds, SCENE_HP, seeds)[:, :, 0]            # constant over time
    votes = (prob.argmax(-1) == ds.y).mean(0)
    logp = np.log(prob.mean(0).clip(1e-6))
    return votes > 0.5, logp


def curves(prob: np.ndarray, ds: ReachSet, predictable: np.ndarray | None) -> dict:
    """Mean accuracy at each reach completion over seeds, for all / predictable / hard samples."""
    corr = np.stack([stream.correct_at_progress(p, ds) for p in prob])        # [seeds, M, 9]
    out = {"all": corr.mean((0, 1)), "seed_std": corr.mean(1).std(0)}
    if predictable is not None:
        out["predictable"] = corr[:, predictable].mean((0, 1))
        out["hard"] = corr[:, ~predictable].mean((0, 1))
    return {k: [round(float(x), 4) for x in v] for k, v in out.items()}


def fmt(c: dict, keys=("all", "predictable", "hard")) -> str:
    return "\n".join(f"    {k:12s}" + " ".join(f"{100 * x:5.1f}" for x in c[k]) for k in keys if k in c)


def log(name: str, record: dict, path: str = "results/dev/log.jsonl") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}) + "\n")


def experiment(name: str, ds: ReachSet, hp: dict, predictable: np.ndarray | None, seeds=(0, 1), **kw) -> dict:
    t0 = time.time()
    prob = cv_predict(ds, hp, seeds, **kw)
    c = curves(prob, ds, predictable)
    print(f"{name}  ({time.time() - t0:.0f}s, n={ds.M})\n    {'progress':12s}" + " ".join(f"{100 * q:5.0f}" for q in PROGRESS) + "\n" + fmt(c), flush=True)
    log(name, {"hp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()}, "seeds": list(seeds), "n": ds.M, **c})
    return {"prob": prob, "curves": c}
