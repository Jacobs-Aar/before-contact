"""How much of the past does the model need, and does it have to be recurrent? (dev folds)

The model in use is recurrent: it reads every frame from the first recorded one up to the current
one and so already carries the whole history of the reach at every reach completion. Here that is
compared with models that see a fixed set of frames, each trained with the layout model in the loss:

    recurrent          GRU over all frames so far                              (the model in use)
    static, start      8 frames evenly spaced from the first frame to now      (whole history, fixed size)
    static, recent     the last 8 frames, 0.27 s                               (short memory)
    current frame      one frame                                               (no memory)

Note that the per-frame features themselves hold some history: velocities over the last 1 to 8
frames and the displacement of the hand since it was first seen.
"""
import sys

from common import dev, dev_set
from final3 import CONFIGS

VARIANTS = {"recurrent": {}, "static, 8 frames from the start": dict(history="start", hist_k=8),
            "static, last 8 frames": dict(history="recent", hist_k=8), "current frame only": dict(history="recent", hist_k=1)}
for key in sys.argv[1:] or ("rgb2d", "lift3d", "depth3d", "tri3d"):
    name, hp = CONFIGS[key]
    ds, pred, logp = dev_set(name)
    for label, extra in VARIANTS.items():
        dev.experiment(f"history | {key} | {label}", ds, {**hp, **extra, "bias_weight": 1.0}, pred, seeds=(0, 1), bias=logp)
