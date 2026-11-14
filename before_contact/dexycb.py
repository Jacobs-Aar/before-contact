"""DexYCB constants and raw-file readers.

Expected layout under the dataset root (same as the official release, but only
the files we need are kept, see scripts/download_dexycb.py):

    <root>/
      calibration/intrinsics/<serial>_640x480.yml
      models/<ycb_name>/points.xyz
      <subject>/<sequence>/meta.yml
      <subject>/<sequence>/<serial>/color_000000.jpg
      <subject>/<sequence>/<serial>/labels_000000.npz
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

FPS = 30
IMG_W, IMG_H = 640, 480
NUM_JOINTS = 21

SUBJECTS = [
    "20200709-subject-01",
    "20200813-subject-02",
    "20200820-subject-03",
    "20200903-subject-04",
    "20200908-subject-05",
    "20200918-subject-06",
    "20200928-subject-07",
    "20201002-subject-08",
    "20201015-subject-09",
    "20201022-subject-10",
]

# The eight RealSense cameras, in the order used by the official toolkit.
SERIALS = [
    "836212060125",
    "839512060362",
    "840412060917",
    "841412060263",
    "932122060857",
    "932122060861",
    "932122061900",
    "932122062010",
]

# Google Drive file ids from https://dex-ycb.github.io
GDRIVE_IDS = {
    "20200709-subject-01": "1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk",
    "20200813-subject-02": "1Uo7MLqTbXEa-8s7YQZ3duugJ1nXFEo62",
    "20200820-subject-03": "1FkUxas8sv8UcVGgAzmSZlJw1eI5W5CXq",
    "20200903-subject-04": "14up6qsTpvgEyqOQ5hir-QbjMB_dHfdpA",
    "20200908-subject-05": "1NBA_FPyGWOQF5-X9ueAat5g8lDMz-EmS",
    "20200918-subject-06": "1UWIN2-wOBZX2T0dkAi4ctAAW8KffkXMQ",
    "20200928-subject-07": "1oWEYD_o3PVh39pLzMlJcArkDtMj4nzI0",
    "20201002-subject-08": "1GTNZwhWbs7Mfez0krTgXwLPndvrw1Ztv",
    "20201015-subject-09": "1j0BLkaCjIuwjakmywKdOO9vynHTWR0UH",
    "20201022-subject-10": "1FvFlRfX-p5a5sAWoKEGc17zKJWwKaSB-",
    "calibration": "1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ",
    "models": "1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM",
}

# Elevated three-quarter view: the arm, the table and every object are visible.
DEFAULT_SERIAL = "932122061900"

YCB_CLASSES = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}


class _Loader(yaml.SafeLoader):
    """SafeLoader that also accepts the python tuples found in the calibration files."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node)))


def _read_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def list_sequences(root: str | Path, subjects: list[str] | None = None) -> list[tuple[str, str]]:
    """Return (subject, sequence) pairs found on disk, sorted.

    The position of a sequence within its subject (0..99) is meaningful: the
    official protocol records 5 consecutive trials per grasped object.
    """
    root = Path(root)
    out = []
    for subject in subjects or SUBJECTS:
        sdir = root / subject
        if not sdir.is_dir():
            continue
        for seq in sorted(p.name for p in sdir.iterdir() if (p / "meta.yml").is_file()):
            out.append((subject, seq))
    return out


def load_meta(seq_dir: str | Path) -> dict:
    return _read_yaml(Path(seq_dir) / "meta.yml")


def load_labels(seq_dir: str | Path, serial: str, frame: int) -> dict:
    """Per-frame annotation: seg [H,W], pose_y [N,3,4], joint_3d [1,21,3], joint_2d [1,21,2]."""
    with np.load(Path(seq_dir) / serial / f"labels_{frame:06d}.npz") as z:
        return {k: z[k] for k in ("seg", "pose_y", "joint_3d", "joint_2d")}


def color_path(root: str | Path, subject: str, sequence: str, serial: str, frame: int) -> Path:
    return Path(root) / subject / sequence / serial / f"color_{frame:06d}.jpg"


def load_intrinsics(root: str | Path, serial: str) -> np.ndarray:
    """Colour camera intrinsics as [fx, fy, cx, cy]."""
    path = Path(root) / "calibration" / "intrinsics" / f"{serial}_{IMG_W}x{IMG_H}.yml"
    c = _read_yaml(path)["color"]
    return np.array([c["fx"], c["fy"], c["ppx"], c["ppy"]], dtype=np.float32)


def load_model_points(root: str | Path, ycb_id: int, max_points: int = 1500) -> np.ndarray:
    """Object surface points in the object frame (metres), evenly subsampled."""
    path = Path(root) / "models" / YCB_CLASSES[ycb_id] / "points.xyz"
    pts = np.loadtxt(path, dtype=np.float32)
    if len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, max_points).round().astype(int)
        pts = pts[idx]
    return pts
