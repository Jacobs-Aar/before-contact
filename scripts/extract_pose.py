#!/usr/bin/env python
"""Run an off-the-shelf body-pose detector and cache the arm keypoints.

DexYCB only annotates the hand, and only once the reach is under way. To
observe the arm from the first recorded frame we run torchvision's Keypoint
R-CNN (COCO keypoints) on every frame up to shortly after contact and keep
both shoulders, elbows and wrists of the most confident person.

    python scripts/extract_pose.py

Output: data/pose/<serial>/<subject>__<sequence>.npz with
    arm [T, 6, 3]   x, y (pixels) and detector score for
                    left shoulder, right shoulder, left elbow, right elbow, left wrist, right wrist
    arm_valid [T]   a person was detected in this frame
"""
from __future__ import annotations

import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.data import pose_path
from before_contact.preprocess import last_needed_frame, load_records

COCO_ARM = [5, 6, 7, 8, 9, 10]  # L/R shoulder, L/R elbow, L/R wrist


class Frames(Dataset):
    def __init__(self, records: list[dict], root: str, last: list[int]):
        self.records, self.root = records, root
        self.index = [(r, t) for r, n in enumerate(last) for t in range(n + 1)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        r, t = self.index[i]
        rec = self.records[r]
        img = Image.open(dexycb.color_path(self.root, rec["subject"], rec["sequence"], rec["serial"], t)).convert("RGB")
        return r, t, torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0


def main() -> None:
    cfg = load_config(sys.argv[1:])
    records = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    todo = [r for r in records if not pose_path(cfg["data"]["pose_dir"], r).exists()]
    print(f"{len(records) - len(todo)} sequences cached, {len(todo)} to do")
    if not todo:
        return

    import torchvision

    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    model = torchvision.models.detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").eval().to(device)
    last = [last_needed_frame(r, cfg["contact"]["motion_threshold"]) for r in todo]
    loader = DataLoader(Frames(todo, cfg["data"]["root"], last), batch_size=cfg["pose"]["batch_size"],
                        num_workers=cfg["num_workers"], collate_fn=lambda b: b)
    buffers: dict[int, np.ndarray] = {}
    remaining = {r: n + 1 for r, n in enumerate(last)}

    with torch.no_grad():
        for batch in tqdm(loader, desc="pose"):
            outputs = model([img.to(device) for _, _, img in batch])
            for (r, t, _), out in zip(batch, outputs):
                if r not in buffers:
                    buffers[r] = np.zeros((todo[r]["num_frames"], 6, 3), np.float32)
                if len(out["scores"]) and out["scores"][0] >= cfg["pose"]["min_person_score"]:
                    xy = out["keypoints"][0, COCO_ARM, :2].cpu().numpy()
                    score = out["keypoints_scores"][0, COCO_ARM].cpu().numpy()
                    buffers[r][t] = np.concatenate([xy, score[:, None]], axis=1)
                remaining[r] -= 1
                if remaining[r] == 0:
                    arm = buffers.pop(r)
                    path = pose_path(cfg["data"]["pose_dir"], todo[r])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, arm=arm, arm_valid=np.abs(arm).sum(axis=(1, 2)) > 0)
                    tmp.rename(path)
    assert not buffers, "some sequences were not completed"


if __name__ == "__main__":
    main()
