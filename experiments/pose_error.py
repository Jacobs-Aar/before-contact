"""3D error of the reaching hand's centre for each way of getting 3D, against the dataset annotation.

    PYTHONPATH=experiments python experiments/pose_error.py <generation>

Uses the frames the dataset annotates (hand inside the capture volume) of the unseen subjects.
Writes results/<generation>/pose_error.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

from common import cfg, dataset
from before_contact import dexycb, stream
from before_contact.stream import HAND0

gt = dataset("gt3d")
key_to_gt = {k: i for i, k in enumerate(gt.key)}


def errors(name: str, to_camera=None) -> np.ndarray:
    ds = dataset(name)
    out = []
    for i in np.flatnonzero(ds.split == "test"):
        s = int(ds.is_right[i])
        keys = [ds.key[i]] if to_camera is None else [f"{cfg['data']['serials'][0]}/{ds.key[i].split('/', 1)[1]}"]
        j = key_to_gt.get(keys[0])
        if j is None:
            continue
        L = min(ds.length[i], gt.length[j])
        est, ev = ds.pts[i, :L, s, HAND0:], ds.val[i, :L, s, HAND0:]
        ref, rv = gt.pts[j, :L, s, HAND0:], gt.val[j, :L, s, HAND0:]
        if to_camera is not None:
            est = to_camera(ds.key[i], est)
        for t in range(L):
            m = ev[t] & rv[t]
            if m.sum() >= 8:
                out.append(np.linalg.norm(est[t][m].mean(0) - ref[t][m].mean(0)))
    return 100 * np.array(out)


def world_to_camera(key: str, p: np.ndarray) -> np.ndarray:
    subject, sequence = key.split("/")[1:]
    E = stream.extrinsics(cfg["data"]["root"], dexycb.load_meta(Path(cfg["data"]["root"]) / subject / sequence)["extrinsics"])[str(cfg["data"]["serials"][0])]
    return (p - E[:, 3]) @ E[:, :3]            # inverse of x_world = R x_cam + t


res = {}
for k, name, fn in (("lift", "ref3d", None), ("depth", "depth3d_near", None), ("tri", "tri3d", world_to_camera)):
    e = errors(name, fn)
    res[k] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "mean": float(e.mean()), "frames": int(len(e))}
    print(k, res[k], flush=True)
Path(f"results/{sys.argv[1]}").mkdir(parents=True, exist_ok=True)
Path(f"results/{sys.argv[1]}/pose_error.json").write_text(json.dumps(res, indent=1))
