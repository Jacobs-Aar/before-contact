"""Training-free baselines. Each returns a probability over the candidates of one sample.

    chance            uniform over candidates
    nearest           candidate whose centre is closest to the hand in the last observed frame
    nearest_surface   candidate whose surface is closest to any hand joint (needs 3D, an oracle)
    extrapolate       move the hand along its last observed velocity for `horizon` frames,
                      then pick the nearest candidate centre

When the hand has not been observed at all, every baseline falls back to chance.
"""
from __future__ import annotations

import numpy as np

BASELINES = ("chance", "nearest", "nearest_surface", "extrapolate")


def _hand_and_objects(rec: dict, t: int, dim: int) -> tuple[np.ndarray, np.ndarray]:
    if dim == 2:
        return rec["joint_2d"][t].mean(0), rec["obj_center_2d"][t]
    return rec["joint_3d"][t].mean(0), rec["obj_center_3d"][t]


def _one_hot(n: int, i: int) -> np.ndarray:
    p = np.zeros(n)
    p[i] = 1.0
    return p


def predict(rec: dict, frames: np.ndarray, kind: str, dim: int, horizon: int) -> np.ndarray:
    N = len(rec["ycb_ids"])
    seen = [int(t) for t in frames if t >= 0 and rec["hand_valid"][t]]
    if kind == "chance" or not seen:
        return np.full(N, 1.0 / N)
    last = seen[-1]
    if kind == "nearest_surface":
        return _one_hot(N, int(np.argmin(rec["obj_dist"][last])))
    hand, objects = _hand_and_objects(rec, last, dim)
    if kind == "extrapolate" and len(seen) >= 2:
        prev, _ = _hand_and_objects(rec, seen[-2], dim)
        hand = hand + (hand - prev) / (last - seen[-2]) * horizon
    elif kind not in ("nearest", "extrapolate"):
        raise ValueError(f"unknown baseline {kind!r}")
    return _one_hot(N, int(np.argmin(np.linalg.norm(objects - hand, axis=-1))))
