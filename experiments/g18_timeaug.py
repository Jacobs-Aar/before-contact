"""Time augmentation (replay faster/slower, start late) on the dev folds; judged on predictable and hard together."""
import numpy as np
from common import dev, dev_set
G = ("dyn", "rel", "shape")
for name in ("wb2d", "tri3d"):
    ds, pred, logp = dev_set(name)
    base = dict(groups=G, bias_weight=1.0, aux_side=0.5)
    for label, hp in [("time warp 0.25", dict(time_warp=0.25)), ("start crop 6", dict(start_crop=6)), ("time warp 0.25 + start crop 6", dict(time_warp=0.25, start_crop=6)),
                      ("time warp 0.25 + start crop 6, 60 epochs", dict(time_warp=0.25, start_crop=6, epochs=60))]:
        r = dev.experiment(f"{name} | {label}", ds, {**base, **hp}, pred, seeds=(0, 1), bias=logp)
        c = r["curves"]
        print("    mean of predictable and hard " + " ".join(f"{50 * (a + b):5.1f}" for a, b in zip(c["predictable"], c["hard"])), flush=True)
