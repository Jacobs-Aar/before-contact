"""Samples for early target prediction.

A sample is built from one sequence record, a frame budget K and a horizon:

    contact frame c  ->  cutoff t_end = c - horizon  ->  K frames spread evenly
    over the observation period [t_end - window + 1, t_end].

Everything a model or baseline sees is indexed by those K frames, all of which
are <= t_end. Later frames are only used to derive c and the label.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import dexycb
from .preprocess import contact_from_distance, contact_from_motion

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- labels / splits
def contact_frame(rec: dict, ccfg: dict) -> int:
    """Contact frame of the target object, or -1 if it cannot be determined."""
    n = rec["target"]
    if ccfg["method"] == "distance":
        return contact_from_distance(rec["obj_dist"][:, n], rec["hand_valid"], ccfg["distance_threshold"])
    if ccfg["method"] == "motion":
        return contact_from_motion(rec["obj_center_3d"][:, n], ccfg["motion_threshold"])
    raise ValueError(f"unknown contact method {ccfg['method']!r}")


def horizon_frames(horizon_ms: float) -> int:
    return round(horizon_ms * dexycb.FPS / 1000)


def assign_split(rec: dict, protocol: str) -> str:
    s, i = rec["subject_index"], rec["seq_index"]
    if protocol == "unseen_subjects":  # DexYCB s1
        return "val" if s == 6 else "test" if s in (7, 8) else "train"
    if protocol == "seen_subjects":  # 5 consecutive trials per grasped object
        return {3: "val", 4: "test"}.get(i % 5, "train")
    if protocol == "unseen_objects":  # DexYCB s3
        g = i // 5
        return "val" if g in (3, 19) else "test" if g in (7, 11, 15) else "train"
    raise ValueError(f"unknown split protocol {protocol!r}")


def usable_records(records: list[dict], cfg: dict) -> list[dict]:
    """Attach the contact frame and keep sequences with enough pre-contact footage."""
    hf = horizon_frames(cfg["sample"]["max_horizon_ms"])
    out = []
    for rec in records:
        c = contact_frame(rec, cfg["contact"])
        if c - hf >= 0:
            out.append({**rec, "contact": c})
    return out


def split_records(records: list[dict], protocol: str) -> dict[str, list[dict]]:
    out = {s: [] for s in SPLITS}
    for rec in records:
        out[assign_split(rec, protocol)].append(rec)
    return out


# --------------------------------------------------------------------------- frame selection
def sample_frames(t_end: int, window: int, k: int) -> np.ndarray:
    """K frame indices spread evenly over the observation period, always ending at t_end.

    Indices before the start of the recording come back negative and are treated
    as "nothing observed" by the feature builders.
    """
    if k == 1:
        return np.array([t_end])
    return np.round(np.linspace(t_end - window + 1, t_end, k)).astype(int)


# --------------------------------------------------------------------------- features
def _norm_px(uv: np.ndarray) -> np.ndarray:
    return (uv - np.array([dexycb.IMG_W / 2, dexycb.IMG_H / 2], np.float32)) / (dexycb.IMG_W / 2)


def kp_feature_dim(dim: int) -> int:
    return 2 * dexycb.NUM_JOINTS * dim + 2 * dim + 7


def kp_features(rec: dict, frames: np.ndarray, t_end: int, window: int, dim: int, noise: float = 0.0,
                rng: np.random.Generator | None = None) -> np.ndarray:
    """Per-frame, per-candidate keypoint tokens [K, N, kp_feature_dim(dim)].

    Each token describes the hand (joints relative to the wrist, wrist position)
    and its geometric relation to one candidate (object centre, offset from every
    joint to the centre, distances, object size). Unobserved frames are all-zero.
    """
    N = len(rec["ycb_ids"])
    out = np.zeros((len(frames), N, kp_feature_dim(dim)), np.float32)
    for k, t in enumerate(frames):
        if t < 0 or not rec["hand_valid"][t]:
            continue
        if dim == 2:
            joints = rec["joint_2d"][t].copy()
            if noise > 0:
                joints += rng.normal(0, noise, joints.shape).astype(np.float32)
            joints, centers = _norm_px(joints), _norm_px(rec["obj_center_2d"][t])
        else:
            joints = rec["joint_3d"][t].copy()
            if noise > 0:
                joints += rng.normal(0, noise, joints.shape).astype(np.float32)
            centers = rec["obj_center_3d"][t]
        box = rec["obj_box"][t]
        size = (box[:, 2:] - box[:, :2]) / (dexycb.IMG_W / 2)  # [N, 2]
        wrist = joints[0]
        rel = centers[:, None] - joints[None]  # [N, 21, dim]
        d = np.linalg.norm(rel, axis=-1)  # [N, 21]
        for n in range(N):
            out[k, n] = np.concatenate([
                (joints - wrist).ravel(), wrist, centers[n], rel[n].ravel(),
                [d[n].min(), d[n].mean()], size[n],
                [(t - t_end) / window, float(rec["is_right"]), 1.0],
            ])
    return out


BOX_DIM = 10


def box_features(rec: dict, frames: np.ndarray, t_end: int, window: int) -> np.ndarray:
    """Crop locations for the RGB stream [K, N, 10]: hand box, object box, time, hand-visible flag."""
    N = len(rec["ycb_ids"])
    out = np.zeros((len(frames), N, BOX_DIM), np.float32)
    for k, t in enumerate(frames):
        if t < 0:
            continue
        out[k, :, 4:8] = np.concatenate([_norm_px(rec["obj_box"][t, :, :2]), _norm_px(rec["obj_box"][t, :, 2:])], -1)
        out[k, :, 8] = (t - t_end) / window
        if rec["hand_valid"][t]:
            j = rec["joint_2d"][t]
            out[k, :, :4] = np.concatenate([_norm_px(j.min(0)), _norm_px(j.max(0))])
            out[k, :, 9] = 1.0
    return out


def feature_path(feature_dir: str | Path, encoder: str, rec: dict) -> Path:
    return Path(feature_dir) / encoder / rec["serial"] / f"{rec['subject']}__{rec['sequence']}.npz"


# --------------------------------------------------------------------------- dataset
class ReachDataset(Dataset):
    """One item per sequence record: padded-free tensors for N candidates and K frames."""

    def __init__(self, records: list[dict], cfg: dict, train: bool):
        self.records = records
        self.cfg = cfg
        self.train = train
        self.k = cfg["sample"]["num_frames"]
        self.window = cfg["sample"]["window_frames"]
        self.hf = horizon_frames(cfg["sample"]["horizon_ms"])
        self.modality = cfg["model"]["modality"]
        self.dim = cfg["model"]["kp_dim"]
        self.rng = np.random.default_rng(cfg["train"]["seed"])
        self.feats = None
        if "rgb" in self.modality:
            self.feats = []
            for rec in records:
                path = feature_path(cfg["data"]["feature_dir"], cfg["rgb"]["encoder"], rec)
                if not path.exists():
                    raise FileNotFoundError(f"{path} missing; run scripts/extract_features.py")
                with np.load(path) as z:
                    self.feats.append((z["hand"], z["obj"]))

    def __len__(self) -> int:
        return len(self.records)

    def cutoff(self, rec: dict) -> int:
        t_end = rec["contact"] - self.hf
        if self.train and self.cfg["train"]["cutoff_jitter"] > 0:
            j = self.cfg["train"]["cutoff_jitter"]
            t_end = int(np.clip(t_end + self.rng.integers(-j, j + 1), 0, rec["contact"] - 1))
        return t_end

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        t_end = self.cutoff(rec)
        frames = sample_frames(t_end, self.window, self.k)
        assert frames.max() <= t_end < rec["contact"], "observation must end before contact"
        item = {
            "label": rec["target"],
            "index": i,
            "hand_seen": bool(rec["hand_valid"][t_end]),
        }
        if "kp" in self.modality:
            noise = 0.0
            if self.train:
                noise = self.cfg["train"]["kp_noise_px"] if self.dim == 2 else self.cfg["train"]["kp_noise_m"]
            item["kp"] = torch.from_numpy(kp_features(rec, frames, t_end, self.window, self.dim, noise, self.rng))
        if "rgb" in self.modality:
            hand, obj = self.feats[i]
            safe = np.clip(frames, 0, None)
            seen = (frames >= 0)[:, None]
            item["rgb_hand"] = torch.from_numpy(hand[safe].astype(np.float32) * seen)
            item["rgb_obj"] = torch.from_numpy(obj[safe].astype(np.float32) * seen[..., None])
            item["box"] = torch.from_numpy(box_features(rec, frames, t_end, self.window))
        return item


def collate(items: list[dict]) -> dict:
    """Pad the candidate axis to the largest scene in the batch."""
    B = len(items)
    n = [len(it["kp"][0]) if "kp" in it else len(it["box"][0]) for it in items]
    N = max(n)
    batch = {
        "label": torch.tensor([it["label"] for it in items]),
        "index": torch.tensor([it["index"] for it in items]),
        "hand_seen": torch.tensor([it["hand_seen"] for it in items]),
        "mask": torch.arange(N)[None] < torch.tensor(n)[:, None],  # [B, N] True for real candidates
    }
    for key in ("kp", "rgb_obj", "box"):
        if key in items[0]:
            x = items[0][key]
            out = x.new_zeros((B, x.shape[0], N, x.shape[2]))
            for b, it in enumerate(items):
                out[b, :, : n[b]] = it[key]
            batch[key] = out
    if "rgb_hand" in items[0]:
        batch["rgb_hand"] = torch.stack([it["rgb_hand"] for it in items])
    return batch
