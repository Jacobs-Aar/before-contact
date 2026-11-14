"""Training-free baselines. Each returns a probability over the candidates of one sample.

    chance      uniform over candidates
    nearest     the candidate whose centre is closest to the hand (or wrist) in the last observed frame
    heading     the candidate the hand (or wrist) is moving most directly toward, from its
                displacement between the last two observed frames

Sources: `hand` uses the dataset's hand annotation (2D or 3D); `arm` uses the
wrists found by the body-pose detector (2D) without knowing which arm reaches.
When the source has not been observed, a baseline falls back to chance; when
there is no motion to take a heading from, it falls back to nearest.
"""
from __future__ import annotations

import numpy as np

from .data import L_WRI, R_WRI

BASELINES = ("chance", "nearest_hand_2d", "nearest_hand_3d", "heading_hand_2d", "heading_hand_3d",
             "nearest_arm", "heading_arm")


def _one_hot(n: int, i: int) -> np.ndarray:
    p = np.zeros(n)
    p[i] = 1.0
    return p


def _points(rec: dict, t: int, source: str) -> tuple[np.ndarray, np.ndarray]:
    """Tracked point(s) [P, D] and candidate centres [N, D] at frame t."""
    if source == "hand_2d":
        return rec["joint_2d"][t].mean(0, keepdims=True), rec["obj_center_2d"][t]
    if source == "hand_3d":
        return rec["joint_3d"][t].mean(0, keepdims=True), rec["obj_center_3d"][t]
    return rec["arm"][t, [L_WRI, R_WRI], :2], rec["obj_center_2d"][t]


def predict(rec: dict, frames: np.ndarray, kind: str) -> np.ndarray:
    N = len(rec["ycb_ids"])
    if kind == "chance":
        return np.full(N, 1.0 / N)
    rule, source = kind.split("_", 1)
    valid = rec["arm_valid"] if source == "arm" else rec["hand_valid"]
    seen = sorted({int(t) for t in frames if valid[t]})
    if not seen:
        return np.full(N, 1.0 / N)
    pts, objects = _points(rec, seen[-1], source)
    if rule == "heading" and len(seen) >= 2:
        move = pts - _points(rec, seen[-2], source)[0]
        p = int(np.argmax(np.linalg.norm(move, axis=-1)))  # the point that moved the most
        speed = np.linalg.norm(move[p])
        if speed > 1e-6:
            to_obj = objects - pts[p]
            cos = to_obj @ move[p] / (np.linalg.norm(to_obj, axis=-1) * speed + 1e-9)
            return _one_hot(N, int(np.argmax(cos)))
    elif rule not in ("nearest", "heading"):
        raise ValueError(f"unknown baseline {kind!r}")
    d = np.linalg.norm(objects[None] - pts[:, None], axis=-1)  # [P, N]
    return _one_hot(N, int(np.argmin(d.min(axis=0))))
