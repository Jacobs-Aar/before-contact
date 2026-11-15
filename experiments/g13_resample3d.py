"""Bias removal without a layout model (distractors resampled from target positions) for every input, dev folds."""
import numpy as np
from common import dev, dev_set
G = ("dyn", "rel", "shape")
for name in ("tri3d", "ref3d", "depth3d", "wb2d"):
    ds, pred, logp = dev_set(name)
    dev.experiment(f"{name} | layout model in the loss + side loss", ds, dict(groups=G, bias_weight=1.0, aux_side=0.5), pred, seeds=(0, 1), bias=logp)
    dev.experiment(f"{name} | resampled distractors + side loss", ds, dict(groups=G, resample=1.0, aux_side=0.5), pred, seeds=(0, 1))
    dev.experiment(f"{name} | resampled + extra candidates 0.5 + side loss", ds, dict(groups=G, resample=1.0, fake_distractors=0.5, aux_side=0.5), pred, seeds=(0, 1))
