"""A tiny synthetic dataset in the DexYCB on-disk layout, so the pipeline can be tested without the real data."""
import numpy as np
import pytest
import yaml
from PIL import Image

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.data import pose_path
from before_contact.preprocess import process_sequence, record_path

SERIAL = dexycb.DEFAULT_SERIAL
SUBJECT = dexycb.SUBJECTS[0]
T, CONTACT, HAND_APPEARS = 45, 32, 4
INTR = dict(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)
RADIUS = 0.03


def _sphere(n=400, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return RADIUS * v / np.linalg.norm(v, axis=1, keepdims=True)


def make_raw(root, num_sequences=20, seed=0):
    rng = np.random.default_rng(seed)
    (root / "calibration" / "intrinsics").mkdir(parents=True)
    with open(root / "calibration" / "intrinsics" / f"{SERIAL}_640x480.yml", "w") as f:
        yaml.safe_dump({"color": INTR, "depth": INTR}, f)
    for name in dexycb.YCB_CLASSES.values():
        (root / "models" / name).mkdir(parents=True)
        np.savetxt(root / "models" / name / "points.xyz", _sphere())
    for s in range(num_sequences):
        n_obj = int(rng.integers(2, 5))
        ycb_ids = rng.choice(np.arange(1, 22), n_obj, replace=False)
        target = int(rng.integers(n_obj))
        objs = np.stack([np.linspace(-0.25, 0.25, n_obj), rng.uniform(-0.05, 0.05, n_obj), np.full(n_obj, 0.8)], 1)
        objs = objs[rng.permutation(n_obj)]
        start = np.array([rng.uniform(-0.3, 0.3), 0.3, 0.8])
        # The fingertip cluster touches the target's surface exactly at frame CONTACT.
        touch = objs[target] + np.array([0.0, RADIUS + 0.004, 0.0])
        offsets = rng.normal(0, 0.003, (21, 3))
        seq = root / SUBJECT / f"20200709_{s:06d}"
        (seq / SERIAL).mkdir(parents=True)
        with open(seq / "meta.yml", "w") as f:
            yaml.safe_dump({"num_frames": T, "ycb_ids": ycb_ids.tolist(), "ycb_grasp_ind": target,
                            "mano_sides": ["right"], "serials": [SERIAL]}, f)
        for t in range(T):
            a = min(1.0, (t - HAND_APPEARS) / (CONTACT - HAND_APPEARS))
            hand = start + a * (touch - start)
            lift = np.array([0.0, -0.01 * max(0, t - CONTACT - 1), 0.0])
            pose = np.tile(np.eye(3, 4, dtype=np.float32), (n_obj, 1, 1))
            pose[:, :, 3] = objs
            pose[target, :, 3] += lift
            j3 = np.full((1, 21, 3), -1, np.float32)
            j2 = np.full((1, 21, 2), -1, np.float32)
            if t >= HAND_APPEARS:
                j3[0] = hand + lift + offsets
                j2[0] = np.stack([INTR["fx"] * j3[0, :, 0] / j3[0, :, 2] + INTR["ppx"],
                                  INTR["fy"] * j3[0, :, 1] / j3[0, :, 2] + INTR["ppy"]], 1)
            np.savez(seq / SERIAL / f"labels_{t:06d}.npz", seg=np.zeros((480, 640), np.uint8), pose_y=pose,
                     pose_m=np.zeros((1, 51), np.float32), joint_3d=j3, joint_2d=j2)
            if s < 2:  # images only where the feature-extraction test needs them
                Image.new("RGB", (640, 480), (40 + t, 90, 120)).save(seq / SERIAL / f"color_{t:06d}.jpg")
    return root


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    base = tmp_path_factory.mktemp("bc")
    root = make_raw(base / "dexycb")
    cfg = load_config([])
    cfg["data"].update(root=str(root), processed_dir=str(base / "processed"), feature_dir=str(base / "features"))
    cfg.update(out_dir=str(base / "runs"), results_dir=str(base / "results"), device="cpu", num_workers=0)
    cfg["data"].update(pose_dir=str(base / "pose"), serials=[SERIAL])
    cfg["split"]["protocol"] = "runs_only"
    points = {i: dexycb.load_model_points(root, i) for i in dexycb.YCB_CLASSES}
    intr = dexycb.load_intrinsics(root, SERIAL)
    for i, (subject, sequence) in enumerate(dexycb.list_sequences(root)):
        rec = process_sequence(root, subject, sequence, SERIAL, i, points, intr)
        out = record_path(cfg["data"]["processed_dir"], SERIAL, subject, sequence)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **rec)
        # Stand-in for the body-pose detector: the right wrist follows the hand (and is seen two
        # frames before the hand annotation starts); the other five joints stay put.
        arm = np.zeros((T, 6, 3), np.float32)
        arm[:, :, :2] = [[250, 60], [390, 60], [240, 130], [400, 130], [230, 200], [410, 200]]
        arm[:, :, 2] = 5.0
        first = int(np.argmax(rec["hand_valid"]))
        arm[first:, 5, :2] = rec["joint_2d"][first:].mean(1)
        arm[first - 2:first, 5, :2] = rec["joint_2d"][first].mean(0) + [[0, 16], [0, 8]]
        out = pose_path(cfg["data"]["pose_dir"], rec)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, arm=arm, arm_valid=np.ones(T, bool))
    return cfg
