"""Candidate-centred trajectory features and object class, on the development folds (debiased in the loss)."""
import sys, time
from common import dev, dev_set

for name in sys.argv[1:]:
    t0 = time.time()
    ds, pred, logp = dev_set(name)
    print(f"== {name}: dev n={ds.M}, layout-predictable {pred.mean():.2f}, ready in {time.time() - t0:.0f}s", flush=True)
    runs = [("dyn+rel+shape", dict(groups=("dyn", "rel", "shape"))),
            ("dyn+canon+rel+shape", dict(groups=("dyn", "canon", "rel", "shape"))),
            ("dyn+canon+rel+shape + class", dict(groups=("dyn", "canon", "rel", "shape"), class_dim=8)),
            ("canon+shape", dict(groups=("canon", "shape")))]
    for label, hp in runs:
        dev.experiment(f"{name} | {label} | debiased", ds, {**hp, "bias_weight": 1.0}, pred, seeds=(0, 1), bias=logp)
