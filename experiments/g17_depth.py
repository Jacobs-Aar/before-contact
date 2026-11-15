"""Sturdier depth lifting for hands (nearer-quartile reading, hand-level consistency): dev folds."""
import numpy as np
from common import dev, dev_set, dataset
from before_contact import stream
from before_contact.stream import HAND0
G = ("dyn", "rel", "shape")
gt = dev.dev_part(dataset("gt3d"))
for name in ("depth3d", "depth3d_near"):
    ds, pred, logp = dev_set(name)
    err = []
    for i in range(ds.M):
        s = int(ds.is_right[i])
        m = ds.val[i, :, s, HAND0] & gt.val[i, :, s, HAND0]
        if m.any():
            err += np.linalg.norm(ds.pts[i, m, s, HAND0:].mean(1) - gt.pts[i, m, s, HAND0:].mean(1), axis=1).tolist()
    print(f"{name}: hand-centre 3D error vs annotation, cm: median {100 * np.median(err):.1f}, 90th pct {100 * np.percentile(err, 90):.1f}; usable hand frames {ds.val[..., HAND0].sum() / (2 * ds.length.sum()):.2f}", flush=True)
    dev.experiment(f"{name} | layout model in the loss + side loss", ds, dict(groups=G, bias_weight=1.0, aux_side=0.5), pred, seeds=(0, 1), bias=logp)
