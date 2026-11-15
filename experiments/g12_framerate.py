"""Frame budget: how accuracy changes when the camera delivers fewer frames (dev folds, one RGB camera).

The model sees every s-th frame only (30, 15, 7.5, 3.75, 1.9 frames per second); between observed
frames it holds what it last saw. Two models: one trained at the full rate, one trained with the
rate varied per sample.
"""
import numpy as np
from common import dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
ds, pred, logp = dev_set("wb2d")
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5)
STRIDES = (1, 2, 4, 8, 16)
print(f"median frames from recording start to contact: {int(np.median(ds.length))}")
for label, hp in (("trained at 30 fps", H), ("trained with mixed frame rates", {**H, "strides": STRIDES})):
    acc = {s: [] for s in STRIDES}
    for held in dev.FOLDS:
        te = np.isin(ds.subject, held)
        for seed in (0, 1):
            m = stream.train_model(ds.subset(~te), hp, seed, bias=logp[~te])
            for s in STRIDES:
                acc[s].append(stream.correct_at_progress(stream.predict(m, ds.subset(te), stride=s), ds.subset(te))[~pred[te]].mean(0))
    print(label)
    for s in STRIDES:
        a = np.mean(acc[s], 0)
        print(f"   every {s:2d}th frame ({30 / s:4.1f} fps, about {max(1, int(np.median(ds.length) * 0.5 / s))} frames by half-reach)  hard {row(a)}", flush=True)
        dev.log(f"frame rate | {label} | stride {s}", {"hard": a.tolist()})
