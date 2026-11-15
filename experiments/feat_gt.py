"""Feature and model variants on dataset hand keypoints, with the layout bias removed in the loss."""
import sys
import numpy as np
from common import dev, dev_set

name, which = sys.argv[1], sys.argv[2]
ds, pred, logp = dev_set(name)
base = ("dyn", "rel", "shape")
D = dict(groups=base, bias_weight=1.0)
runs = {
    "a": [("debiased reference (new features)", D), ("+ class embedding 8", {**D, "class_dim": 8})],
    "b": [("+ concat sides", {**D, "sides": "concat"}), ("+ hidden 256", {**D, "hidden": 256})],
    "c": [("+ 80 epochs", {**D, "epochs": 80}), ("+ early weight 2", {**D, "early_weight": 2.0})],
}[which]
for label, hp in runs:
    dev.experiment(f"{name} | {label}", ds, hp, pred, seeds=(0,), bias=logp)
