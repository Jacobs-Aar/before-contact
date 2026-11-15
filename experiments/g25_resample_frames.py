"""Resampled distractors drawn from the same coordinate frame as the sample (dev folds).

The first resampling study drew distractor positions from the targets of all training samples.
For the 3D inputs these live in different coordinate frames (two cameras; one world frame per
calibration session), so some resampled distractors sat in places no object can be. Here the
pool is restricted to targets from the same camera, or the same camera and subject.
"""
import sys
from common import dev, dev_set
G = ("dyn", "rel", "shape")
for name in sys.argv[1:] or ("depth3d_near", "tri3d", "ref3d", "wb2d"):
    ds, pred, logp = dev_set(name)
    for within in ("", "camera", "session"):
        if name == "tri3d" and within == "camera":
            continue   # one world frame per session; "camera" is the same as no restriction
        dev.experiment(f"{name} | resampled distractors, pool: {within or 'all'}", ds, dict(groups=G, resample=1.0, resample_within=within, aux_side=0.5), pred, seeds=(0, 1))
