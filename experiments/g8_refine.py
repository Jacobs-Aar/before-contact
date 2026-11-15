"""Learned hand refiner (one RGB camera): refined 2D and lifted 3D hands, on the dev folds."""
import sys
import numpy as np
from common import dev, dev_set, dataset
from before_contact import stream

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
gt = dev.dev_part(dataset("gt2d"))
first = np.array([int(np.argmax(gt.val[i, :, :, 2].any(-1))) if gt.val[i, :, :, 2].any() else 99 for i in range(gt.M)])
early = first / gt.length <= 0.05
for name in sys.argv[1:]:
    ds, pred, logp = dev_set(name)
    assert (ds.key == gt.key).all()
    for label, hp in [("dyn+rel+shape", dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5))]:
        r = dev.experiment(f"{name} | {label} | debiased", ds, hp, pred, seeds=(0, 1), bias=logp)
        corr = np.stack([stream.correct_at_progress(p, ds) for p in r["prob"]]).mean(0)
        print(f"    hard, annotated-from-start subset  {row(corr[~pred & early].mean(0))}", flush=True)
