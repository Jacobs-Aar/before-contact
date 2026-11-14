#!/usr/bin/env python
"""Cache frozen image-encoder features for hand and candidate-object crops.

For every frame of every preprocessed sequence this writes one feature vector
for the hand crop and one per candidate object, so RGB models train from the
cache without touching images again.

    python scripts/extract_features.py
    python scripts/extract_features.py rgb.encoder=dinov2_vits14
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
from before_contact.data import feature_path
from before_contact.preprocess import load_records

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
SIZE = 224


def build_encoder(name: str) -> torch.nn.Module:
    if name in ("resnet18", "resnet50"):
        import torchvision

        model = getattr(torchvision.models, name)(weights="IMAGENET1K_V1")
        model.fc = torch.nn.Identity()
    elif name == "dinov2_vits14":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    else:
        raise SystemExit(f"unknown encoder {name!r}")
    return model.eval()


def square_crop(img: Image.Image, box: np.ndarray, scale: float) -> np.ndarray:
    """Square crop around a box (x0, y0, x1, y1), zero-padded outside the image, as normalised CHW."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1], 32.0) * scale / 2
    crop = img.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half)))
    x = np.asarray(crop.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


class CropDataset(Dataset):
    """Item = all crops of one frame: [1 + N, 3, 224, 224] (hand first; zeros if the hand is not visible)."""

    def __init__(self, records: list[dict], root: str, scale: float):
        self.records, self.root, self.scale = records, root, scale
        self.index = [(r, t) for r, rec in enumerate(records) for t in range(rec["num_frames"])]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        r, t = self.index[i]
        rec = self.records[r]
        img = Image.open(dexycb.color_path(self.root, rec["subject"], rec["sequence"], rec["serial"], t)).convert("RGB")
        crops = np.zeros((1 + len(rec["ycb_ids"]), 3, SIZE, SIZE), np.float32)
        if rec["hand_valid"][t]:
            j = rec["joint_2d"][t]
            crops[0] = square_crop(img, np.array([*j.min(0), *j.max(0)]), self.scale)
        for n, box in enumerate(rec["obj_box"][t]):
            crops[1 + n] = square_crop(img, box, self.scale)
        return r, t, torch.from_numpy(crops)


def main() -> None:
    cfg = load_config(sys.argv[1:])
    encoder_name = cfg["rgb"]["encoder"]
    records = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    todo = [r for r in records if not feature_path(cfg["data"]["feature_dir"], encoder_name, r).exists()]
    print(f"{len(records) - len(todo)} sequences cached, {len(todo)} to do ({encoder_name})")
    if not todo:
        return

    device = cfg["device"] if torch.cuda.is_available() else "cpu"
    encoder = build_encoder(encoder_name).to(device)
    frames_per_batch = max(1, cfg["rgb"]["batch_size"] // 5)
    loader = DataLoader(CropDataset(todo, cfg["data"]["root"], cfg["rgb"]["crop_scale"]), batch_size=frames_per_batch,
                        num_workers=cfg["num_workers"], collate_fn=lambda b: b)
    buffers: dict[int, np.ndarray] = {}
    filled: dict[int, int] = {}

    def flush(r: int) -> None:
        rec, feats = todo[r], buffers.pop(r)
        feats[~rec["hand_valid"], 0] = 0  # no hand, no hand feature
        path = feature_path(cfg["data"]["feature_dir"], encoder_name, rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, hand=feats[:, 0], obj=feats[:, 1:])
        tmp.rename(path)

    with torch.no_grad():
        for batch in tqdm(loader, desc="features"):
            crops = torch.cat([c for _, _, c in batch]).to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                feats = encoder(crops).float().cpu().numpy().astype(np.float16)
            offset = 0
            for r, t, c in batch:
                if r not in buffers:
                    buffers[r] = np.zeros((todo[r]["num_frames"], len(c), feats.shape[1]), np.float16)
                    filled[r] = 0
                buffers[r][t] = feats[offset:offset + len(c)]
                offset += len(c)
                filled[r] += 1
                if filled[r] == todo[r]["num_frames"]:
                    flush(r)
    assert not buffers, "some sequences were not completed"


if __name__ == "__main__":
    main()
