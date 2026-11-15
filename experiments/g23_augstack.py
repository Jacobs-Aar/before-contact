"""Stacked augmentation with longer training, per input: dev folds."""
from common import dev, dev_set
G = ("dyn", "rel", "shape")
base = dict(groups=G, bias_weight=1.0, aux_side=0.5)
T = dict(time_warp=0.25, start_crop=6)
runs = [("wb2d", "jitter 0.2 + time, 120 epochs", dict(jitter=0.2, epochs=120, **T)),
        ("ref3d", "reference (40 epochs)", {}),
        ("ref3d", "time, 80 epochs", dict(epochs=80, **T)),
        ("depth3d_near", "time, 80 epochs", dict(epochs=80, **T)),
        ("tri3d", "time, 80 epochs", dict(epochs=80, **T))]
for name, label, hp in runs:
    ds, pred, logp = dev_set(name)
    r = dev.experiment(f"{name} | {label}", ds, {**base, **hp}, pred, seeds=(0, 1), bias=logp)
    c = r["curves"]
    print("    mean of predictable and hard " + " ".join(f"{50 * (a + b):5.1f}" for a, b in zip(c["predictable"], c["hard"])), flush=True)
