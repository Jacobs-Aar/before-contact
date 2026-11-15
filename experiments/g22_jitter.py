"""In-plane scene jitter (rotate / scale / shift everything together) for the one-camera 2D model: dev folds."""
from common import dev, dev_set
G = ("dyn", "rel", "shape")
ds, pred, logp = dev_set("wb2d")
base = dict(groups=G, bias_weight=1.0, aux_side=0.5)
for label, hp in [("jitter 0.08", dict(jitter=0.08)), ("jitter 0.2", dict(jitter=0.2)), ("jitter 0.2, 80 epochs", dict(jitter=0.2, epochs=80)),
                  ("jitter 0.2 + time warp + late start, 80 epochs", dict(jitter=0.2, time_warp=0.25, start_crop=6, epochs=80))]:
    r = dev.experiment(f"wb2d | {label}", ds, {**base, **hp}, pred, seeds=(0, 1), bias=logp)
    c = r["curves"]
    print("    mean of predictable and hard " + " ".join(f"{50 * (a + b):5.1f}" for a, b in zip(c["predictable"], c["hard"])), flush=True)
