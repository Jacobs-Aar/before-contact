#!/usr/bin/env python
"""Train and test a single configuration.

    python scripts/train.py                                        # defaults: keypoints, K=8, 200 ms
    python scripts/train.py sample.num_frames=4 sample.horizon_ms=400
    python scripts/train.py model.modality=kp+rgb model.temporal=transformer
"""
import sys

from before_contact.config import load_config
from before_contact.engine import load_splits, run_baselines, run_name, train_one


def main() -> None:
    cfg = load_config(sys.argv[1:])
    splits = load_splits(cfg)
    print(f"{run_name(cfg)}: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))
    for row in run_baselines(cfg, splits["test"]):
        print(f"  baseline {row['name']:<16} test acc {row['acc']:.3f}")
    train_one(cfg, splits)


if __name__ == "__main__":
    main()
