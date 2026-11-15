"""First look at the estimated-pose inputs on the development folds."""
import sys, time
import numpy as np
from common import dev, dev_set, dataset

base = ("dyn", "rel", "shape")
for name in sys.argv[1:]:
    t0 = time.time()
    ds, pred, logp = dev_set(name)
    print(f"== {name}: dev n={ds.M}, T={ds.T}, layout-predictable {pred.mean():.2f}, built in {time.time() - t0:.0f}s", flush=True)
    v = ds.val
    print("   share of frames with a usable point: wrist L/R %.2f %.2f, hand L/R %.2f %.2f" % (
        v[..., 0, 2].sum() / ds.length.sum(), v[..., 1, 2].sum() / ds.length.sum(),
        (v[..., 0, 3:].sum(-1) >= 8).sum() / ds.length.sum(), (v[..., 1, 3:].sum(-1) >= 8).sum() / ds.length.sum()), flush=True)
    dev.experiment(f"{name} | dyn+rel+shape, no debiasing", ds, dict(groups=base), pred, seeds=(0, 1))
    dev.experiment(f"{name} | dyn+rel+shape, debiased in the loss", ds, dict(groups=base, bias_weight=1.0), pred, seeds=(0, 1), bias=logp)
