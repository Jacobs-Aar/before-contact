#!/usr/bin/env python
"""Draw what the model is allowed to see for a few sequences.

Each output image is a strip: the K observed frames (detected arm in pink,
annotated hand keypoints in blue, candidate boxes with the true target in
green) followed by the contact frame for reference. Useful for checking the
reach start, the contact frame and the cutoff.

    python scripts/visualize_sample.py                      # 6 recordings, 8 frames, 50% of the reach
    python scripts/visualize_sample.py sample.num_frames=4 0.3   # cut off at 30% of the reach
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.data import attach_pose, cutoff_frame, sample_frames, usable_records
from before_contact.preprocess import load_records

NUM_SEQUENCES = 6
TARGET, OTHER, HAND, ARM = (40, 220, 90), (240, 200, 40), (60, 170, 255), (255, 80, 200)
ARM_EDGES = [(0, 2), (2, 4), (1, 3), (3, 5), (0, 1)]


def draw_frame(cfg: dict, rec: dict, t: int, caption: str) -> Image.Image:
    img = Image.open(dexycb.color_path(cfg["data"]["root"], rec["subject"], rec["sequence"], rec["serial"], t)).convert("RGB")
    d = ImageDraw.Draw(img)
    for n, box in enumerate(rec["obj_box"][t]):
        d.rectangle(box.tolist(), outline=TARGET if n == rec["target"] else OTHER, width=3)
    if rec["arm_valid"][t]:
        arm = rec["arm"][t, :, :2]
        for a, b in ARM_EDGES:
            d.line([*arm[a], *arm[b]], fill=ARM, width=3)
        for x, y in arm:
            d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=ARM)
    if rec["hand_valid"][t]:
        for x, y in rec["joint_2d"][t]:
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=HAND)
    d.rectangle([0, 0, dexycb.IMG_W, 20], fill=(0, 0, 0))
    d.text((6, 4), caption, fill=(255, 255, 255))
    return img


def main() -> None:
    args = sys.argv[1:]
    progress = 0.5
    if args and args[-1].replace(".", "", 1).isdigit():
        progress = float(args.pop())
    cfg = load_config(args)
    k = cfg["sample"]["num_frames"]
    records = load_records(cfg["data"]["processed_dir"], [str(x) for x in cfg["data"]["serials"]])
    records = usable_records(attach_pose(records, cfg["data"]["pose_dir"]), cfg)
    out = Path(cfg["results_dir"]) / "samples"
    out.mkdir(parents=True, exist_ok=True)
    step = max(1, len(records) // NUM_SEQUENCES)
    for rec in records[::step][:NUM_SEQUENCES]:
        s, c = rec["start"], rec["contact"]
        frames = sample_frames(s, cutoff_frame(s, c, progress), k)
        tiles = [draw_frame(cfg, rec, int(t), f"observed: frame {t}, {100 * (t - s) // (c - s)}% of the reach, "
                                              f"{(c - t) * 1000 // dexycb.FPS} ms before contact") for t in frames]
        tiles.append(draw_frame(cfg, rec, c, f"NOT observed: contact, frame {c}"))
        strip = Image.new("RGB", (dexycb.IMG_W * len(tiles), dexycb.IMG_H))
        for i, tile in enumerate(tiles):
            strip.paste(tile, (i * dexycb.IMG_W, 0))
        path = out / f"{rec['serial']}__{rec['sequence']}_k{k}_p{round(100 * progress)}.jpg"
        strip.save(path, quality=85)
        print(path)


if __name__ == "__main__":
    main()
