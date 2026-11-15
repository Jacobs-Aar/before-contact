"""Single-camera 3D lifter trained with two-camera triangulation targets: dev folds."""
import numpy as np
from common import dev, dev_set
G = ("dyn", "rel", "shape")
ds, pred, logp = dev_set("lift3d")
dev.experiment("lift3d (tri targets) | layout model in the loss + side loss", ds, dict(groups=G, bias_weight=1.0, aux_side=0.5), pred, seeds=(0, 1), bias=logp)
dev.experiment("lift3d (tri targets) | resampled distractors + side loss", ds, dict(groups=G, resample=1.0, aux_side=0.5), pred, seeds=(0, 1))
