"""Saved out-of-fold predictions split by whether the hand is annotated (inside the capture volume) from the start."""
import numpy as np
from common import dev, dev_set, dataset
row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
gt = dev.dev_part(dataset("gt2d"))
first = np.array([int(np.argmax(gt.val[i, :, :, 2].any(-1))) if gt.val[i, :, :, 2].any() else 99 for i in range(gt.M)])
rel = first / gt.length
def score(p, y):
    top = p >= p.max(-1, keepdims=True) - 1e-6
    return top[np.arange(len(y)), :, y] / top.sum(-1)
for name in ("wb2d", "ref3d", "depth3d", "gt2d", "gt3d", "tri3d"):
    ds, pred, _ = dev_set(name)
    p = np.load(f"data/cache/cv_{name}.npy")
    c = np.mean([score(q, ds.y) for q in p], 0)
    if name == "tri3d":
        key = {"/".join(k.split("/")[1:]): r for k, r in zip(gt.key, rel)}
        r_ = np.array([key["/".join(k.split("/")[1:])] for k in ds.key])
    else:
        r_ = rel
    for label, m in (("in volume from start", r_ <= 0.05), ("enters by 20-50%", (r_ > 0.2) & (r_ <= 0.5)), ("enters after 50%", r_ > 0.5)):
        mm = m & ~pred
        print(f"{name:8s} {label:22s} n={mm.sum():4d} hard {row(c[mm].mean(0))}")
