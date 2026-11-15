"""Resampled distractors: redraw rejected positions instead of leaving the distractor in place (dev folds).

A drawn position within 10 cm of the target is rejected so that the label stays unambiguous. Until
now the distractor then stayed where it was recorded. Targets of one session lie close together
(median 14 cm apart in 3D), so this left 29% of the distractors of the 3D inputs (13% in 2D) at
their recorded, distractor-typical positions: a remaining layout cue. Here a rejected draw is
repeated (up to 6 times), with the rejection radius at 10 cm or 6 cm.
"""
import sys
from common import dev, dev_set
G = ("dyn", "rel", "shape")
for name in sys.argv[1:] or ("depth3d_near", "tri3d", "ref3d", "wb2d"):
    ds, pred, logp = dev_set(name)
    for tries, rmin in ((6, 0.10), (6, 0.06)):
        dev.experiment(f"{name} | resampled distractors, pool: session, redraw x{tries}, radius {rmin}", ds,
                       dict(groups=G, resample=1.0, resample_within="session", resample_tries=tries, resample_min=rmin, aux_side=0.5), pred, seeds=(0, 1))
