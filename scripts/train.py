#!/usr/bin/env python
"""Train and test a single configuration.

    python scripts/train.py                                   # defaults: arm keypoints, 8 frames
    python scripts/train.py model.modality=arm+hand sample.num_frames=4
    python scripts/train.py model.temporal=transformer
"""
import sys

from before_contact.config import load_config
from before_contact.engine import describe, load_splits, run_name, timing_table, train_one


def main() -> None:
    cfg = load_config(sys.argv[1:])
    splits = load_splits(cfg)
    print(f"{run_name(cfg)}: {describe(splits)}")
    print("reach completion -> median ms before contact / share of frames with a hand annotation")
    for row in timing_table(cfg, splits["val"] + splits["test_seen"] + splits["test"]):
        print(f"  {100 * row['progress']:3.0f}%  {row['ms_before_contact_median']:5.0f} ms  {100 * row['hand_annotated']:3.0f}%")
    train_one(cfg, splits)


if __name__ == "__main__":
    main()
