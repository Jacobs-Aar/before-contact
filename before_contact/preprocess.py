"""Turn raw DexYCB sequences into compact per-sequence records.

One record (an .npz file) per (sequence, camera) holds everything the
experiments need except pixels: hand keypoints, candidate object geometry, and
the two contact-time estimates. Records contain the *whole* sequence; cutting
the observation off before contact happens later, in before_contact.data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import dexycb


def project(points: np.ndarray, intr: np.ndarray) -> np.ndarray:
    """Pinhole projection of camera-frame points [...,3] to pixels [...,2]."""
    fx, fy, cx, cy = intr
    z = np.clip(points[..., 2], 1e-6, None)
    return np.stack([fx * points[..., 0] / z + cx, fy * points[..., 1] / z + cy], axis=-1)


def first_sustained(mask: np.ndarray, run: int) -> int:
    """Index of the first True that starts `run` consecutive Trues, or -1."""
    count = 0
    for i, m in enumerate(mask):
        count = count + 1 if m else 0
        if count >= run:
            return i - run + 1
    return -1


def contact_from_distance(dist: np.ndarray, hand_valid: np.ndarray, threshold: float, run: int = 2) -> int:
    """First frame where a hand joint is within `threshold` metres of the object surface."""
    return first_sustained(hand_valid & (dist < threshold), run)


def contact_from_motion(pos: np.ndarray, threshold: float, run: int = 2) -> int:
    """First frame where the object has moved `threshold` metres from its resting position."""
    rest = np.median(pos[: min(5, len(pos))], axis=0)
    return first_sustained(np.linalg.norm(pos - rest, axis=-1) > threshold, run)


def last_needed_frame(rec: dict, motion_threshold: float, margin: int = 3) -> int:
    """Last frame worth running image models on: nothing after the object starts moving is ever observed."""
    m = contact_from_motion(rec["obj_center_3d"][:, rec["target"]], motion_threshold)
    return rec["num_frames"] - 1 if m < 0 else min(rec["num_frames"] - 1, m + margin)


def process_sequence(
    root: str | Path,
    subject: str,
    sequence: str,
    serial: str,
    seq_index: int,
    model_points: dict[int, np.ndarray],
    intr: np.ndarray,
) -> dict:
    seq_dir = Path(root) / subject / sequence
    meta = dexycb.load_meta(seq_dir)
    ycb_ids = [int(i) for i in meta["ycb_ids"]]
    T, N = int(meta["num_frames"]), len(ycb_ids)

    joint_2d = np.full((T, dexycb.NUM_JOINTS, 2), -1, np.float32)
    joint_3d = np.full((T, dexycb.NUM_JOINTS, 3), -1, np.float32)
    hand_valid = np.zeros(T, bool)
    obj_center_3d = np.zeros((T, N, 3), np.float32)
    obj_center_2d = np.zeros((T, N, 2), np.float32)
    obj_box = np.zeros((T, N, 4), np.float32)  # amodal x0, y0, x1, y1 (pixels)
    obj_dist = np.full((T, N), np.inf, np.float32)  # min hand-joint to object-surface distance (m)

    for t in range(T):
        lab = dexycb.load_labels(seq_dir, serial, t)
        j3 = lab["joint_3d"][0]
        hand_valid[t] = not np.all(j3 == -1)
        if hand_valid[t]:
            joint_3d[t] = j3
            joint_2d[t] = lab["joint_2d"][0]
        for n, ycb_id in enumerate(ycb_ids):
            pose = lab["pose_y"][n]
            pts = model_points[ycb_id] @ pose[:, :3].T + pose[:, 3]
            lo, hi = pts.min(0), pts.max(0)
            obj_center_3d[t, n] = (lo + hi) / 2
            uv = project(pts, intr)
            obj_box[t, n] = [*uv.min(0), *uv.max(0)]
            obj_center_2d[t, n] = project(obj_center_3d[t, n], intr)
            if hand_valid[t]:
                d = np.linalg.norm(j3[:, None] - pts[None], axis=-1)
                obj_dist[t, n] = d.min()

    return dict(
        subject=subject,
        sequence=sequence,
        serial=serial,
        subject_index=dexycb.SUBJECTS.index(subject),
        seq_index=seq_index,
        ycb_ids=np.array(ycb_ids),
        target=int(meta["ycb_grasp_ind"]),
        is_right=meta["mano_sides"][0] == "right",
        num_frames=T,
        intrinsics=intr,
        joint_2d=joint_2d,
        joint_3d=joint_3d,
        hand_valid=hand_valid,
        obj_center_3d=obj_center_3d,
        obj_center_2d=obj_center_2d,
        obj_box=obj_box,
        obj_dist=obj_dist,
    )


def record_path(out_dir: str | Path, serial: str, subject: str, sequence: str) -> Path:
    return Path(out_dir) / serial / f"{subject}__{sequence}.npz"


def load_records(out_dir: str | Path, serials: list[str]) -> list[dict]:
    records = []
    for serial in serials:
        for path in sorted((Path(out_dir) / serial).glob("*.npz")):
            with np.load(path) as z:
                rec = {k: z[k] for k in z.files}
            for k in ("subject", "sequence", "serial"):
                rec[k] = str(rec[k])
            for k in ("subject_index", "seq_index", "target", "num_frames"):
                rec[k] = int(rec[k])
            rec["is_right"] = bool(rec["is_right"])
            records.append(rec)
    if not records:
        raise FileNotFoundError(f"no preprocessed records for cameras {serials} under {out_dir}; run scripts/preprocess.py")
    return records
