"""Distractor resampling as data augmentation and bias removal (dev folds)."""
import sys
from common import dev, dev_set

name, which = sys.argv[1], sys.argv[2]
ds, pred, logp = dev_set(name)
G = ("dyn", "rel", "shape")
runs = {
    "a": [("ref: debiased + aux side", dict(bias_weight=1.0, aux_side=0.5), True),
          ("resample 0.5 + bias loss on the rest", dict(bias_weight=1.0, aux_side=0.5, resample=0.5), True),
          ("resample 1.0, no layout model", dict(aux_side=0.5, resample=1.0), False)],
    "b": [("resample 0.5 + fakes 0.5 + bias loss", dict(bias_weight=1.0, aux_side=0.5, resample=0.5, fake_distractors=0.5), True),
          ("resample 0.5 + bias loss, 80 epochs", dict(bias_weight=1.0, aux_side=0.5, resample=0.5, epochs=80), True),
          ("resample 0.5 + bias loss, 80 epochs, hidden 256", dict(bias_weight=1.0, aux_side=0.5, resample=0.5, epochs=80, hidden=256), True)],
}[which]
for label, hp, use_bias in runs:
    dev.experiment(f"{name} | {label}", ds, {"groups": G, **hp}, pred, seeds=(0, 1), **({"bias": logp} if use_bias else {}))
