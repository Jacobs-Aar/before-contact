#!/usr/bin/env python
"""Cache frozen image-encoder features for the RGB stream.

For every frame up to shortly after contact this stores one feature vector for
the whole frame and one per candidate-object crop, each for the original image
and for its left-right mirror, so RGB models train from the cache.

    python scripts/extract_features.py
    python scripts/extract_features.py rgb.encoder=dinov2_vits14

Output: data/features/<encoder>/<serial>/<subject>__<sequence>.npz with
    frame, frame_flip [T, F]      obj, obj_flip [T, N, F]      (float16)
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
from before_contact.preprocess import last_needed_frame, load_records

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


def _prepare(img: Image.Image) -> np.ndarray:
    x = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)


def square_crop(img: Image.Image, box: np.ndarray, scale: float) -> np.ndarray:
    """Square crop around a box (x0, y0, x1, y1), zero-padded outside the image, as normalised CHW."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1], 32.0) * scale / 2
    return _prepare(img.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))))


class CropDataset(Dataset):
    """Item = all views of one frame: [1 + N, 3, 224, 224], whole frame first."""

    def __init__(self, records: list[dict], root: str, scale: float, last: list[int]):
        self.records, self.root, self.scale = records, root, scale
        self.index = [(r, t) for r, n in enumerate(last) for t in range(n + 1)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        r, t = self.index[i]
        rec = self.records[r]
        img = Image.open(dexycb.color_path(self.root, rec["subject"], rec["sequence"], rec["serial"], t)).convert("RGB")
        # Crop at the first-frame boxes: per-frame object annotations leak the target (see data.freeze_objects).
        views = [_prepare(img)] + [square_crop(img, box, self.scale) for box in rec["obj_box"][0]]
        return r, t, torch.from_numpy(np.stack(views))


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
    last = [last_needed_frame(r, cfg["contact"]["motion_threshold"]) for r in todo]
    loader = DataLoader(CropDataset(todo, cfg["data"]["root"], cfg["rgb"]["crop_scale"], last),
                        batch_size=max(1, cfg["rgb"]["batch_size"] // 10), num_workers=cfg["num_workers"],
                        collate_fn=lambda b: b)
    buffers: dict[int, np.ndarray] = {}
    remaining = {r: n + 1 for r, n in enumerate(last)}

    with torch.no_grad():
        for batch in tqdm(loader, desc="features"):
            views = torch.cat([v for _, _, v in batch]).to(device)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                # Mirroring a crop is the same as cropping the mirrored image at the mirrored box.
                feats = torch.stack([encoder(views), encoder(views.flip(-1))], dim=1).float().cpu().numpy().astype(np.float16)
            offset = 0
            for r, t, v in batch:
                if r not in buffers:
                    buffers[r] = np.zeros((todo[r]["num_frames"], len(v), 2, feats.shape[-1]), np.float16)
                buffers[r][t] = feats[offset:offset + len(v)]
                offset += len(v)
                remaining[r] -= 1
                if remaining[r] == 0:
                    f = buffers.pop(r)
                    path = feature_path(cfg["data"]["feature_dir"], encoder_name, todo[r])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, frame=f[:, 0, 0], obj=f[:, 1:, 0], frame_flip=f[:, 0, 1], obj_flip=f[:, 1:, 1])
                    tmp.rename(path)
    assert not buffers, "some sequences were not completed"


if __name__ == "__main__":
    main()
