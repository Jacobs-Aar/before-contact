"""Frame cache for the end-to-end student: the two cameras' RGB frames of every two-camera sample, downscaled.

    PYTHONPATH=experiments python experiments/e2e_frames.py [workers]

Writes, aligned row by row with dataset("tri3d"),
    data/cache/e2e_frames.npy   uint8 [M, T + 2, 2, H, W, 3]: frames start-2 .. contact-1 of both cameras
                                (two frames before the sample start so that a frame difference exists at
                                its first frame; clamped at frame 0; zero after the end of a sample)
    data/cache/e2e_meta.npz     key [M], uv [M, 2, 5, 2]: each candidate object's centre in each image at the
                                sample start, scaled to [-1, 1]
Nothing here uses the pose estimator: the student sees pixels and the object positions only.
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from common import cfg, dataset
from before_contact import dexycb, stream
from before_contact.data import usable_records
from before_contact.preprocess import load_records

W, H = 128, 96
OUT, META = Path("data/cache/e2e_frames.npy"), Path("data/cache/e2e_meta.npz")
ROOT = Path(cfg["data"]["root"])
SERIALS = [str(s) for s in cfg["data"]["serials"]]


def load_frame(subject: str, sequence: str, serial: str, f: int) -> np.ndarray:
    im = Image.open(dexycb.color_path(ROOT, subject, sequence, serial, f))
    im.draft("RGB", (W * 2, H * 2))                      # decode at reduced size
    return np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR))


def work(job) -> int:
    i, subject, sequence, start, contact, shape = job
    out = np.load(OUT, mmap_mode="r+")
    for j, f in enumerate(range(start - 2, contact)):
        for c, serial in enumerate(SERIALS):
            out[i, j, c] = load_frame(subject, sequence, serial, max(f, 0))
    out.flush()
    return i


def main(workers: int) -> None:
    ds = dataset("tri3d")
    recs = usable_records(load_records(cfg["data"]["processed_dir"], SERIALS), cfg)
    by = {(r["subject"], r["sequence"], r["serial"]): r for r in recs}
    jobs, uv = [], np.zeros((ds.M, 2, stream.MAX_OBJ, 2), np.float32)
    for i, key in enumerate(ds.key):
        serial, subject, sequence = key.split("/")
        a = by[(subject, sequence, SERIALS[0])]
        assert a["contact"] - a["start"] == ds.length[i], key
        for c, s in enumerate(SERIALS):
            r = by[(subject, sequence, s)]
            n = len(r["ycb_ids"])
            uv[i, c, :n] = (r["obj_center_2d"][a["start"]] - [dexycb.IMG_W / 2, dexycb.IMG_H / 2]) / [dexycb.IMG_W / 2, dexycb.IMG_H / 2]
        jobs.append((i, subject, sequence, int(a["start"]), int(a["contact"]), None))
    shape = (ds.M, ds.T + 2, 2, H, W, 3)
    print(f"{ds.M} samples, array {shape} = {np.prod(shape) / 1e9:.1f} GB", flush=True)
    np.lib.format.open_memmap(OUT, mode="w+", dtype=np.uint8, shape=shape).flush()
    np.savez(META, key=ds.key, uv=uv)
    with Pool(workers) as pool:
        for k, _ in enumerate(pool.imap_unordered(work, jobs, chunksize=4)):
            if k % 100 == 0:
                print(k, flush=True)
    print("written", OUT, META)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
