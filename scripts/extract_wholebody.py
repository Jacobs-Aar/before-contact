#!/usr/bin/env python
"""Run a whole-body pose estimator (RTMW, 133 keypoints) and cache arms and hands.

Unlike the dataset's hand annotation, which only starts once the reach is under
way, the estimator sees both arms and both hands from the first recorded frame,
using nothing but the RGB image.

The estimator runs on ONNX Runtime and lives in its own small environment so it
cannot disturb the PyTorch install:

    python -m venv envs/pose
    envs/pose/bin/pip install rtmlib pyyaml tqdm && envs/pose/bin/pip uninstall -y onnxruntime
    envs/pose/bin/pip install "onnxruntime-gpu[cuda,cudnn]" && envs/pose/bin/pip install --no-deps -e .
    envs/pose/bin/python scripts/extract_wholebody.py            # about 20 frames/s on an RTX 2080
    envs/pose/bin/python scripts/extract_wholebody.py --shard 0/2   # run several shards side by side

Output: data/pose_wb/<serial>/<subject>__<sequence>.npz with
    kp [T, 133, 2]   pixel coordinates in COCO-WholeBody order
                     (body 0-16, feet 17-22, face 23-90, left hand 91-111, right hand 112-132)
    score [T, 133]   keypoint confidence
    persons [T]      number of people detected (0 = nothing found, row left at zero)
Frames later than shortly after contact are not processed and stay at zero.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.preprocess import contact_from_distance, last_needed_frame, load_records

ARMS = slice(5, 11)


def wholebody_path(root: str, rec: dict) -> Path:
    return Path(root) / rec["serial"] / f"{rec['subject']}__{rec['sequence']}.npz"


def main() -> None:
    args = sys.argv[1:]
    shard, shards = 0, 1
    if "--shard" in args:
        i = args.index("--shard")
        shard, shards = (int(x) for x in args[i + 1].split("/"))
        del args[i:i + 2]
    cfg = load_config(args)
    out_dir = cfg["data"]["wholebody_dir"]
    records = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    todo = [r for n, r in enumerate(records) if n % shards == shard and not wholebody_path(out_dir, r).exists()]
    print(f"shard {shard}/{shards}: {len(todo)} sequences to do", flush=True)
    if not todo:
        return
    import onnxruntime
    onnxruntime.preload_dlls()
    from rtmlib import Wholebody
    model = Wholebody(mode=cfg["wholebody"]["mode"], backend="onnxruntime", device="cuda")
    for rec in tqdm(todo, desc="whole-body pose", mininterval=30):
        last = last_needed_frame(rec, cfg["contact"]["motion_threshold"])
        touch = contact_from_distance(rec["obj_dist"][:, rec["target"]], rec["hand_valid"], cfg["contact"]["distance_threshold"])
        if touch >= 0:   # nothing after contact is ever shown to a model; keep a short margin
            last = min(last, touch + cfg["wholebody"]["frames_after_contact"])
        kp = np.zeros((rec["num_frames"], 133, 2), np.float32)
        score = np.zeros((rec["num_frames"], 133), np.float32)
        persons = np.zeros(rec["num_frames"], np.int16)
        for t in range(last + 1):
            img = cv2.imread(str(dexycb.color_path(cfg["data"]["root"], rec["subject"], rec["sequence"], rec["serial"], t)))
            k, s = model(img)
            persons[t] = len(k)
            if len(k):
                best = int(np.argmax(s[:, ARMS].mean(1)))  # the person whose arms are seen most clearly
                kp[t], score[t] = k[best], s[best]
        path = wholebody_path(out_dir, rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, kp=kp, score=score, persons=persons)
        tmp.rename(path)


if __name__ == "__main__":
    main()
