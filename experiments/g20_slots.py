"""Keeping each hand in the same slot over time (causal tracker): dev folds."""
import numpy as np
from common import dev, dev_set
G = ("dyn", "rel", "shape")
for name in ("tri3d", "tri3d_st", "wb2d", "wb2d_st"):
    ds, pred, logp = dev_set(name)
    sw = np.mean([np.any(np.diff(np.argmax(np.stack([ds.val[i, :ds.length[i], s, 3:].sum(-1) for s in (0, 1)], 1), 1)) != 0) for i in range(ds.M)])
    r = dev.experiment(f"{name} | layout model in the loss + side loss", ds, dict(groups=G, bias_weight=1.0, aux_side=0.5), pred, seeds=(0, 1, 2), bias=logp)
    c = r["curves"]
    print("    mean of predictable and hard " + " ".join(f"{50 * (a + b):5.1f}" for a, b in zip(c["predictable"], c["hard"])), flush=True)
