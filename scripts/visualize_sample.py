#!/usr/bin/env python
"""Draw what the model is allowed to see for a few sequences.

Each output image is a strip: the K observed frames (hand keypoints, candidate
boxes with the true target in green) followed by the contact frame for
reference. Useful for checking the contact-time definition and the cutoff.

    python scripts/visualize_sample.py                  # 6 sequences, default K and horizon
    python scripts/visualize_sample.py sample.num_frames=4 sample.horizon_ms=400
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.data import horizon_frames, sample_frames, usable_records
from before_contact.preprocess import load_records

NUM_SEQUENCES = 6
TARGET, OTHER, HAND = (40, 220, 90), (240, 200, 40), (60, 170, 255)


def draw_frame(cfg: dict, rec: dict, t: int, caption: str) -> Image.Image:
    if t < 0:
        img = Image.new("RGB", (dexycb.IMG_W, dexycb.IMG_H), (20, 20, 20))
    else:
        img = Image.open(dexycb.color_path(cfg["data"]["root"], rec["subject"], rec["sequence"], rec["serial"], t)).convert("RGB")
        d = ImageDraw.Draw(img)
        for n, box in enumerate(rec["obj_box"][t]):
            d.rectangle(box.tolist(), outline=TARGET if n == rec["target"] else OTHER, width=3)
        if rec["hand_valid"][t]:
            for x, y in rec["joint_2d"][t]:
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=HAND)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, dexycb.IMG_W, 20], fill=(0, 0, 0))
    d.text((6, 4), caption, fill=(255, 255, 255))
    return img


def main() -> None:
    cfg = load_config(sys.argv[1:])
    s = cfg["sample"]
    records = usable_records(load_records(cfg["data"]["processed_dir"], [str(x) for x in cfg["data"]["serials"]]), cfg)
    out = Path(cfg["results_dir"]) / "samples"
    out.mkdir(parents=True, exist_ok=True)
    step = max(1, len(records) // NUM_SEQUENCES)
    for rec in records[::step][:NUM_SEQUENCES]:
        c = rec["contact"]
        frames = sample_frames(c - horizon_frames(s["horizon_ms"]), s["window_frames"], s["num_frames"])
        tiles = [draw_frame(cfg, rec, int(t), f"observed: frame {t} ({(c - t) * 1000 // dexycb.FPS} ms before contact)"
                            if t >= 0 else "before recording starts") for t in frames]
        tiles.append(draw_frame(cfg, rec, c, f"NOT observed: contact, frame {c}"))
        strip = Image.new("RGB", (dexycb.IMG_W * len(tiles), dexycb.IMG_H))
        for i, tile in enumerate(tiles):
            strip.paste(tile, (i * dexycb.IMG_W, 0))
        path = out / f"{rec['subject']}__{rec['sequence']}_k{s['num_frames']}_h{s['horizon_ms']}.jpg"
        strip.save(path, quality=85)
        print(path)


if __name__ == "__main__":
    main()
