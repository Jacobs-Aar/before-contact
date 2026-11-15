"""Ceiling with near-perfect tracking: dataset hand keypoints, on samples annotated from the first frames."""
import numpy as np
from common import dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
for name in ("gt3d", "gt2d"):
    ds, pred, logp = dev_set(name)
    first = np.array([int(np.argmax(ds.val[i, :, :, 2].any(-1))) if ds.val[i, :, :, 2].any() else 99 for i in range(ds.M)])
    rel = first / ds.length
    prob = dev.cv_predict(ds, dict(groups=("dyn", "rel", "shape"), bias_weight=1.0), (0, 1), bias=logp)
    corr = np.stack([stream.correct_at_progress(p, ds) for p in prob]).mean(0)
    print(f"== {name}: hand annotation first appears at reach completion: median {np.median(rel):.2f}, by 5% {np.mean(rel <= 0.05):.2f}, by 20% {np.mean(rel <= 0.2):.2f}")
    print("   progress                       " + " ".join(f"{100 * q:5.0f}" for q in PROGRESS))
    for label, m in (("all", np.ones(ds.M, bool)), ("annotated from the start (<=5%)", rel <= 0.05), ("annotated by 20%", rel <= 0.2), ("annotated after 30%", rel > 0.3)):
        print(f"   {label:32s} n={m.sum():4d} hard {row(corr[m & ~pred].mean(0))}   all {row(corr[m].mean(0))}")
