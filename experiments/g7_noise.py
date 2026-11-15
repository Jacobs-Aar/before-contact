"""Tracking jitter: how much does it cost, and does causal smoothing recover it? (dev folds, debiased)"""
import sys
import numpy as np
from common import dev, dev_set, dataset
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
gt = dev.dev_part(dataset("gt2d"))
first = np.array([int(np.argmax(gt.val[i, :, :, 2].any(-1))) if gt.val[i, :, :, 2].any() else 99 for i in range(gt.M)])
early = first / gt.length <= 0.05
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5)
for name in sys.argv[1:]:
    ds, pred, logp = dev_set(name)
    assert (ds.key == gt.key).all()
    hp = H if not name.startswith("gt") else {k: v for k, v in H.items() if k != "aux_side"}
    prob = dev.cv_predict(ds, hp, (0, 1), bias=logp)
    corr = np.stack([stream.correct_at_progress(p, ds) for p in prob]).mean(0)
    print(f"{name:12s} hard, all samples            {row(corr[~pred].mean(0))}\n{'':12s} hard, annotated-from-start   {row(corr[~pred & early].mean(0))}  (n={int((~pred & early).sum())})", flush=True)
    dev.log(f"{name} | jitter study", {"hard": corr[~pred].mean(0).tolist(), "hard_early_subset": corr[~pred & early].mean(0).tolist()})
