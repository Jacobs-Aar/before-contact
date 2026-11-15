"""Layout-bias remedies, tested with the dataset hand keypoints (2D) as the person input."""
import sys
import numpy as np
from common import dev, dev_set

name = sys.argv[1] if len(sys.argv) > 1 else "gt2d"
ds, pred, logp = dev_set(name)
print(f"{name}: dev n={ds.M}, layout-predictable {pred.mean():.2f}", flush=True)
base = ("dyn", "rel", "shape")
w = 1.0 / np.exp(logp[np.arange(ds.M), ds.y]).clip(0.05)
w = w / w.mean()
runs = [
    ("dyn+rel+shape (reference)", dict(groups=base), {}),
    ("dyn+shape (no offsets)", dict(groups=("dyn", "shape")), {}),
    ("+ synthetic distractors 0.5", dict(groups=base, fake_distractors=0.5), {}),
    ("+ synthetic distractors 1.0", dict(groups=base, fake_distractors=1.0), {}),
    ("+ frozen layout model in the loss", dict(groups=base, bias_weight=1.0), dict(bias=logp)),
    ("+ inverse layout-probability weights", dict(groups=base), dict(weights=w)),
    ("+ synthetic distractors 1.0 + weights", dict(groups=base, fake_distractors=1.0), dict(weights=w)),
    ("+ scene jitter", dict(groups=base, jitter=0.15), {}),
]
for label, hp, kw in runs:
    dev.experiment(f"{name} | {label}", ds, hp, pred, seeds=(0,), **kw)
