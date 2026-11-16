"""Evaluation helpers shared by the final run and the figure scripts.

Everything here works on saved per-frame probabilities, so tables and figures can be rebuilt
without retraining:

    results/<gen>/probs_<input>_<method>.npz   {split: [seeds, M, T, 5]}
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import dataset
from final import layout_test_groups
from g11_onset import onset_frames
from before_contact.stream import PROGRESS

SPLITS = {"test": "Unseen subjects", "test_seen": "Seen subjects, unseen recordings"}
METHODS = {"resample": "distractors resampled from target positions",
           "loss": "layout-only model added to the logits in training",
           "weights": "loss weighted by 1 / layout probability",
           "none": "no debiasing"}
HEADLINE, ALTERNATIVE = "loss", "resample"       # the bias remedy of the main tables and figures, and the one it is compared with
INPUTS = ("rgb2d", "lift3d", "depth3d", "tri3d", "gt2d", "gt3d")

gm = lambda *ps: np.exp(np.mean([np.log(np.clip(p, 1e-6, None)) for p in ps], 0))


def recording_of(ds) -> np.ndarray:
    """subject/sequence for every sample (the two cameras of a recording share it)."""
    return np.array(["/".join(k.split("/")[1:]) for k in ds.key])


class Context:
    """Test samples of one split: per-camera set, per-recording set, layout groups, motion onset."""

    def __init__(self, split: str):
        wb = dataset("wb2d"); self.cam = wb.subset(wb.split == split)
        tri = dataset("tri3d"); self.rec = tri.subset(tri.split == split)
        self.g_cam, self.g_rec = layout_test_groups("wb2d")[split], layout_test_groups("tri3d")[split]
        self.rec_cam, self.rec_rec = recording_of(self.cam), recording_of(self.rec)
        self.on_cam = onset_frames(self.cam)
        self.on_rec = np.array([int(np.round(self.on_cam[self.rec_cam == r].mean())) for r in self.rec_rec])
        _, self.cluster_cam = np.unique(self.rec_cam, return_inverse=True)
        _, self.cluster_rec = np.unique(self.rec_rec, return_inverse=True)

    def per_rec(self, p: np.ndarray) -> np.ndarray:
        """Per-camera probabilities [seeds, M, T, 5] -> the two cameras of each recording combined [seeds, R, T, 5]."""
        return np.stack([np.stack([gm(*ps[self.rec_cam == r]) for r in self.rec_rec]) for ps in p])

    def view(self, level: str):
        """(dataset, predictable mask, onset frames, bootstrap clusters) for 'cam' or 'rec' rows."""
        if level == "cam":
            return self.cam, self.g_cam, self.on_cam, self.cluster_cam
        return self.rec, self.g_rec, self.on_rec, self.cluster_rec


def load_probs(gen: str, method: str, split: str, inputs=INPUTS) -> dict:
    out = {}
    for k in inputs:
        with np.load(Path("results") / gen / f"probs_{k}_{method}.npz") as z:
            out[k] = z[split]
    return out


def rows(P: dict, ctx: Context) -> list[tuple]:
    """(row id, sensors, input, probabilities [seeds, M, T, 5], level) for one bias method."""
    r = ctx.per_rec
    return [
        ("rgb_2d", "one RGB camera", "estimated 2D keypoints", P["rgb2d"], "cam"),
        ("rgb_lift", "one RGB camera", "learned 3D lift of the hand", P["lift3d"], "cam"),
        ("rgb_2d_lift", "one RGB camera", "2D + learned 3D lift (combined)", gm(P["rgb2d"], P["lift3d"]), "cam"),
        ("rgbd_depth", "one RGB-D camera", "keypoints lifted with the depth image", P["depth3d"], "cam"),
        ("rgbd_all", "one RGB-D camera", "depth lift + 2D + learned lift (combined)", gm(P["depth3d"], P["rgb2d"], P["lift3d"]), "cam"),
        ("two_tri", "two RGB cameras", "triangulated 3D keypoints", P["tri3d"], "rec"),
        ("two_tri_2d", "two RGB cameras", "triangulated 3D + both cameras' 2D (combined)", gm(P["tri3d"], r(P["rgb2d"])), "rec"),
        ("two_all", "two RGB cameras", "triangulated 3D + both cameras' 2D and lifts (combined)", gm(P["tri3d"], r(P["rgb2d"]), r(P["lift3d"])), "rec"),
        ("gt_2d", "ceiling: dataset hand annotation", "2D", P["gt2d"], "cam"),
        ("gt_3d", "ceiling: dataset hand annotation", "3D", P["gt3d"], "cam"),
    ]


# --------------------------------------------------------------------------- scoring
def credit_at(prob: np.ndarray, y: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """prob [M, T, 5], frames [M, K] -> credit [M, K] for the target being the top candidate (ties share it)."""
    idx = np.arange(len(y))
    out = []
    for j in range(frames.shape[1]):
        p = prob[idx, frames[:, j]]
        top = p >= p.max(-1, keepdims=True) - 1e-6
        out.append(top[idx, y] / top.sum(-1))
    return np.stack(out, 1)


def cut_recording(length: np.ndarray, qs=PROGRESS) -> np.ndarray:
    """0% = first recorded frame, 100% = contact."""
    return np.stack([np.minimum(np.floor(q * length).astype(int), length - 1) for q in qs], 1)


def cut_onset(length: np.ndarray, onset: np.ndarray, qs=PROGRESS) -> np.ndarray:
    """0% = the reaching hand starts to move, 100% = contact."""
    return np.stack([np.minimum(onset + np.floor(q * (length - onset)).astype(int), length - 1) for q in qs], 1)


def credit(prob_seeds: np.ndarray, ds, frames: np.ndarray) -> np.ndarray:
    """[seeds, M, K]"""
    return np.stack([credit_at(p, ds.y, frames) for p in prob_seeds])


def bootstrap(values: np.ndarray, mask: np.ndarray, cluster: np.ndarray, n: int = 2000, seed: int = 0) -> np.ndarray:
    """95% interval [2, K] of the mean of values [M, K] over mask, resampling whole recordings.

    Both cameras of a recording are kept or dropped together, since they show the same reach.
    """
    rng = np.random.default_rng(seed)
    R = cluster.max() + 1
    counts = rng.multinomial(R, np.full(R, 1 / R), size=n)             # [n, R]
    w = counts[:, cluster] * mask[None]                                 # [n, M]
    means = (w @ values) / np.clip(w.sum(1, keepdims=True), 1, None)
    return np.percentile(means, [2.5, 97.5], axis=0)


def bootstrap_diff(a: np.ndarray, b: np.ndarray, mask: np.ndarray, cluster: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean and 95% interval of the paired difference a - b over mask."""
    lo_hi = bootstrap(a - b, mask, cluster, n, seed)
    return (a - b)[mask].mean(0), lo_hi


def bootstrap_gap(values: np.ndarray, predictable: np.ndarray, cluster: np.ndarray, n: int = 2000, seed: int = 0):
    """Mean and 95% interval [2, K] of (accuracy on predictable samples) - (accuracy on hard samples)."""
    rng = np.random.default_rng(seed)
    R = cluster.max() + 1
    counts = rng.multinomial(R, np.full(R, 1 / R), size=n)[:, cluster]
    part = lambda m: ((counts * m[None]) @ values) / np.clip((counts * m[None]).sum(1, keepdims=True), 1, None)
    return values[predictable].mean(0) - values[~predictable].mean(0), np.percentile(part(predictable) - part(~predictable), [2.5, 97.5], axis=0)
