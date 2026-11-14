"""Samples for early target prediction, indexed by reach completion.

Reaches differ in speed, so a fixed time before contact catches a slow reach at
an earlier stage than a fast one. Instead every recording gets a progress axis:

    progress 0 = reach start (see reach_start)        progress 1 = contact

A sample is defined by a cutoff progress q and a frame budget K:

    cutoff frame t_end = start + floor(q * (contact - start))
    the model sees K frames spread evenly over [start, t_end]

Everything a model or baseline sees is indexed by those K frames, all <= t_end.
Later frames are only used to locate contact and to define the label.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import dexycb
from .preprocess import contact_from_distance, contact_from_motion

L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = range(6)
NUM_ARM = 6
DT_SCALE = 16.0  # frames; time offsets are expressed in units of about half a second


# --------------------------------------------------------------------------- timeline
def contact_frame(rec: dict, ccfg: dict) -> int:
    """Contact frame of the target object, or -1 if it cannot be determined."""
    n = rec["target"]
    if ccfg["method"] == "distance":
        return contact_from_distance(rec["obj_dist"][:, n], rec["hand_valid"], ccfg["distance_threshold"])
    if ccfg["method"] == "motion":
        return contact_from_motion(rec["obj_center_3d"][:, n], ccfg["motion_threshold"])
    raise ValueError(f"unknown contact method {ccfg['method']!r}")


def reach_start(rec: dict, rcfg: dict, contact: int) -> int:
    """Frame at which progress is 0.

    recording: the first recorded frame.
    hand:      the first frame with a dataset hand annotation.
    motion:    the last frame before the wrist's peak speed at which the faster
               wrist (from the body-pose detector) is still slower than
               `motion_fraction` of that peak, i.e. the frame the arm starts to move.
    """
    mode = rcfg["start"]
    if mode == "recording":
        return 0
    if mode == "hand":
        return int(np.argmax(rec["hand_valid"]))
    if mode == "motion":
        speed = wrist_speed(rec)[: contact + 1]
        peak = int(np.argmax(speed))
        slow = np.flatnonzero(speed[:peak] < rcfg["motion_fraction"] * speed[peak])
        return int(slow[-1]) if len(slow) else 0
    raise ValueError(f"unknown reach start {mode!r}")


def wrist_speed(rec: dict, smooth: int = 3) -> np.ndarray:
    """Per-frame speed (pixels/frame) of the faster detected wrist, lightly smoothed."""
    xy = rec["arm"][:, [L_WRI, R_WRI], :2]
    ok = rec["arm_valid"]
    v = np.zeros(len(xy))
    v[1:] = np.linalg.norm(np.diff(xy, axis=0), axis=-1).max(axis=1) * (ok[1:] & ok[:-1])
    return np.convolve(v, np.ones(smooth) / smooth, mode="same")


def cutoff_frame(start: int, contact: int, progress: float) -> int:
    """Last observed frame for a given reach completion; always strictly before contact."""
    return int(min(start + np.floor(progress * (contact - start)), contact - 1))


def sample_frames(start: int, t_end: int, k: int) -> np.ndarray:
    """K frames spread evenly over [start, t_end], always ending at t_end.

    If fewer than K frames exist, some are repeated.
    """
    if k == 1:
        return np.array([t_end])
    return np.round(np.linspace(start, t_end, k)).astype(int)


# --------------------------------------------------------------------------- records / splits
def pose_path(pose_dir: str | Path, rec: dict) -> Path:
    return Path(pose_dir) / rec["serial"] / f"{rec['subject']}__{rec['sequence']}.npz"


def feature_path(feature_dir: str | Path, encoder: str, rec: dict) -> Path:
    return Path(feature_dir) / encoder / rec["serial"] / f"{rec['subject']}__{rec['sequence']}.npz"


def attach_pose(records: list[dict], pose_dir: str | Path) -> list[dict]:
    out = []
    for rec in records:
        path = pose_path(pose_dir, rec)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run scripts/extract_pose.py")
        with np.load(path) as z:
            out.append({**rec, "arm": z["arm"], "arm_valid": z["arm_valid"]})
    return out


def freeze_objects(rec: dict) -> dict:
    """Replace every frame's object geometry with the first frame's.

    DexYCB's object annotations give the answer away: distractors have exactly
    constant poses, while the target's annotated pose drifts by fractions of a
    millimetre from the first frame on, long before it is touched. The objects
    really are at rest until contact, so pinning all of them to their first-frame
    pose removes the leak and loses nothing.
    """
    out = dict(rec)
    for key in ("obj_center_2d", "obj_center_3d", "obj_box"):
        out[key] = np.broadcast_to(rec[key][:1], rec[key].shape).copy()
    return out


def usable_records(records: list[dict], cfg: dict) -> list[dict]:
    """Attach contact and start frames, freeze object geometry, keep recordings with a long enough reach."""
    out = []
    for rec in records:
        c = contact_frame(rec, cfg["contact"])  # needs the per-frame annotations, so before freezing
        if c < 0:
            continue
        s = reach_start(rec, cfg["reach"], c)
        if c - s >= cfg["reach"]["min_frames"]:
            out.append({**freeze_objects(rec), "contact": c, "start": s})
    return out


def assign_split(rec: dict, scfg: dict) -> str:
    """train / val / test_seen (held-out recordings of training subjects) / test (unseen subjects)."""
    s, i = rec["subject_index"] + 1, rec["seq_index"]
    protocol = scfg["protocol"]
    if protocol == "subjects_and_runs":
        if s in scfg["test_subjects"]:
            return "test"
        return {3: "val", 8: "test_seen"}.get(i % 10, "train")  # 10% + 10% of each subject's recordings
    if protocol == "runs_only":  # every subject is seen; for single-subject smoke tests
        return {3: "val", 4: "test"}.get(i % 5, "train")
    raise ValueError(f"unknown split protocol {protocol!r}")


def split_records(records: list[dict], scfg: dict) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"train": [], "val": [], "test_seen": [], "test": []}
    train_serials = [str(s) for s in scfg.get("train_serials") or []]
    for rec in records:
        name = assign_split(rec, scfg)
        if name == "train" and train_serials and rec["serial"] not in train_serials:
            continue  # this camera is held out from training
        out[name].append(rec)
    return out


# --------------------------------------------------------------------------- mirroring
def mirror_record(rec: dict) -> dict:
    """The same recording as seen in a left-right mirrored image.

    Image x-coordinates are reflected, camera-frame x is negated, boxes swap
    their left and right edges, and left/right arm joints trade places.
    """
    W = dexycb.IMG_W - 1
    out = dict(rec)
    j2 = rec["joint_2d"].copy()
    j2[rec["hand_valid"], :, 0] = W - j2[rec["hand_valid"], :, 0]
    j3 = rec["joint_3d"].copy()
    j3[rec["hand_valid"], :, 0] *= -1
    c2, c3, box = rec["obj_center_2d"].copy(), rec["obj_center_3d"].copy(), rec["obj_box"].copy()
    c2[..., 0] = W - c2[..., 0]
    c3[..., 0] *= -1
    box[..., 0], box[..., 2] = W - rec["obj_box"][..., 2], W - rec["obj_box"][..., 0]
    out.update(joint_2d=j2, joint_3d=j3, obj_center_2d=c2, obj_center_3d=c3, obj_box=box,
               is_right=not rec["is_right"], mirrored=not rec.get("mirrored", False))
    if "arm" in rec:
        arm = rec["arm"][:, [R_SHO, L_SHO, R_ELB, L_ELB, R_WRI, L_WRI]].copy()
        arm[rec["arm_valid"], :, 0] = W - arm[rec["arm_valid"], :, 0]
        out["arm"] = arm
    return out


# --------------------------------------------------------------------------- features
def _norm_px(uv: np.ndarray) -> np.ndarray:
    return (uv - np.array([dexycb.IMG_W / 2, dexycb.IMG_H / 2], np.float32)) / (dexycb.IMG_W / 2)


def _dt(t: int, t_end: int) -> float:
    return (t - t_end) / DT_SCALE


def hand_feature_dim(dim: int) -> int:
    return 2 * dexycb.NUM_JOINTS * dim + 2 * dim + 6


def hand_features(rec: dict, frames: np.ndarray, t_end: int, dim: int, noise: float = 0.0,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """Hand-keypoint tokens [K, N, hand_feature_dim(dim)] from the dataset's hand annotation.

    Each token: the 21 joints relative to the wrist, the wrist position, one
    candidate's centre, the offset from every joint to that centre, min/mean
    distance, the candidate's size, the frame's time offset and a visibility flag.
    Frames without a hand annotation are all-zero.
    """
    N = len(rec["ycb_ids"])
    out = np.zeros((len(frames), N, hand_feature_dim(dim)), np.float32)
    for k, t in enumerate(frames):
        if not rec["hand_valid"][t]:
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
        size = (box[:, 2:] - box[:, :2]) / (dexycb.IMG_W / 2)
        wrist = joints[0]
        rel = centers[:, None] - joints[None]  # [N, 21, dim]
        d = np.linalg.norm(rel, axis=-1)
        shared = np.concatenate([(joints - wrist).ravel(), wrist])
        tail = np.array([_dt(t, t_end), 1.0], np.float32)
        out[k] = np.concatenate([np.tile(shared, (N, 1)), centers, rel.reshape(N, -1), d.min(1, keepdims=True),
                                 d.mean(1, keepdims=True), size, np.tile(tail, (N, 1))], axis=1)
    return out


ARM_DIM = NUM_ARM * 3 + 2 + NUM_ARM * 2 + NUM_ARM + 2 + 2


def arm_features(rec: dict, frames: np.ndarray, t_end: int, noise: float = 0.0,
                 rng: np.random.Generator | None = None) -> np.ndarray:
    """Arm tokens [K, N, ARM_DIM] from the body-pose detector (both arms, so no handedness is assumed).

    Each token: both shoulders, elbows and wrists with their detector scores,
    one candidate's centre, the offset and distance from every joint to it, the
    candidate's size, the frame's time offset and a person-detected flag.
    """
    N = len(rec["ycb_ids"])
    out = np.zeros((len(frames), N, ARM_DIM), np.float32)
    for k, t in enumerate(frames):
        if not rec["arm_valid"][t]:
            continue
        xy = rec["arm"][t, :, :2].copy()
        if noise > 0:
            xy += rng.normal(0, noise, xy.shape).astype(np.float32)
        xy = _norm_px(xy)
        score = np.tanh(rec["arm"][t, :, 2:] / 10.0)
        centers = _norm_px(rec["obj_center_2d"][t])
        box = rec["obj_box"][t]
        size = (box[:, 2:] - box[:, :2]) / (dexycb.IMG_W / 2)
        rel = centers[:, None] - xy[None]  # [N, 6, 2]
        d = np.linalg.norm(rel, axis=-1)
        shared = np.concatenate([xy, score], 1).ravel()
        tail = np.array([_dt(t, t_end), 1.0], np.float32)
        out[k] = np.concatenate([np.tile(shared, (N, 1)), centers, rel.reshape(N, -1), d, size, np.tile(tail, (N, 1))], axis=1)
    return out


BOX_DIM = 5


def box_features(rec: dict, frames: np.ndarray, t_end: int) -> np.ndarray:
    """Where each candidate crop sits in the image, plus the time offset [K, N, 5]."""
    out = np.zeros((len(frames), len(rec["ycb_ids"]), BOX_DIM), np.float32)
    for k, t in enumerate(frames):
        out[k, :, :4] = np.concatenate([_norm_px(rec["obj_box"][t, :, :2]), _norm_px(rec["obj_box"][t, :, 2:])], -1)
        out[k, :, 4] = _dt(t, t_end)
    return out


SCENE_DIM = 4


def scene_features(rec: dict, frames: np.ndarray) -> np.ndarray:
    """Candidate boxes only [K, N, 4]: what can be guessed from the table layout without seeing the person."""
    box = rec["obj_box"][frames]
    return np.concatenate([_norm_px(box[..., :2]), _norm_px(box[..., 2:])], -1).astype(np.float32)


# --------------------------------------------------------------------------- dataset
class ReachDataset(Dataset):
    """One item per recording.

    progress=None draws a fresh cutoff from train.progress_range for every item
    (training); a number fixes the cutoff (evaluation). With mirror=True each
    item is left-right mirrored with probability one half.
    """

    def __init__(self, records: list[dict], cfg: dict, progress: float | None = None, mirror: bool = False,
                 augment: bool = False):
        self.records, self.cfg = records, cfg
        self.progress, self.mirror, self.augment = progress, mirror, augment
        self.k = cfg["sample"]["num_frames"]
        self.modality = cfg["model"]["modality"].split("+")
        self.dim = cfg["model"]["hand_dim"]
        self.rng = np.random.default_rng(cfg["train"]["seed"])
        self.flipped = [mirror_record(r) for r in records] if mirror else None
        self.feats = None
        if "rgb" in self.modality:
            self.feats = []
            for rec in records:
                path = feature_path(cfg["data"]["feature_dir"], cfg["rgb"]["encoder"], rec)
                if not path.exists():
                    raise FileNotFoundError(f"{path} missing; run scripts/extract_features.py")
                with np.load(path) as z:
                    self.feats.append({k: z[k] for k in ("frame", "obj", "frame_flip", "obj_flip")})

    def __len__(self) -> int:
        return len(self.records)

    def cutoff(self, rec: dict) -> int:
        q = self.progress
        if q is None:
            lo, hi = self.cfg["train"]["progress_range"]
            q = self.rng.uniform(lo, hi)
        return cutoff_frame(rec["start"], rec["contact"], q)

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        flip = self.mirror and self.rng.random() < 0.5
        if flip:
            rec = self.flipped[i]
        t_end = self.cutoff(rec)
        frames = sample_frames(rec["start"], t_end, self.k)
        assert rec["start"] <= frames.min() and frames.max() <= t_end < rec["contact"], "observation must end before contact"
        tr = self.cfg["train"]
        item = {"label": rec["target"], "index": i}
        if "hand" in self.modality:
            noise = (tr["kp_noise_px"] if self.dim == 2 else tr["kp_noise_m"]) if self.augment else 0.0
            item["hand"] = torch.from_numpy(hand_features(rec, frames, t_end, self.dim, noise, self.rng))
        if "arm" in self.modality:
            noise = tr["kp_noise_px"] if self.augment else 0.0
            item["arm"] = torch.from_numpy(arm_features(rec, frames, t_end, noise, self.rng))
        if "scene" in self.modality:
            item["scene"] = torch.from_numpy(scene_features(rec, frames))
        if "rgb" in self.modality:
            f = self.feats[i]
            item["rgb_frame"] = torch.from_numpy(f["frame_flip" if flip else "frame"][frames].astype(np.float32))
            item["rgb_obj"] = torch.from_numpy(f["obj_flip" if flip else "obj"][frames].astype(np.float32))
            item["box"] = torch.from_numpy(box_features(rec, frames, t_end))
        return item


def collate(items: list[dict]) -> dict:
    """Pad the candidate axis to the largest scene in the batch."""
    B = len(items)
    per_cand = [k for k in ("hand", "arm", "scene", "rgb_obj", "box") if k in items[0]]
    n = [it[per_cand[0]].shape[1] for it in items]
    N = max(n)
    batch = {
        "label": torch.tensor([it["label"] for it in items]),
        "index": torch.tensor([it["index"] for it in items]),
        "mask": torch.arange(N)[None] < torch.tensor(n)[:, None],  # [B, N] True for real candidates
    }
    for key in per_cand:
        x = items[0][key]
        out = x.new_zeros((B, x.shape[0], N, x.shape[2]))
        for b, it in enumerate(items):
            out[b, :, : n[b]] = it[key]
        batch[key] = out
    if "rgb_frame" in items[0]:
        batch["rgb_frame"] = torch.stack([it["rgb_frame"] for it in items])
    return batch
