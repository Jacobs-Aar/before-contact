"""More members for the one-camera combination: models debiased in different ways (dev folds)."""
from pathlib import Path
import numpy as np
from common import dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
gm = lambda *ps: np.exp(np.mean([np.log(np.clip(p, 1e-6, None)) for p in ps], 0))
G = ("dyn", "rel", "shape")
T = dict(time_warp=0.25, start_crop=6, epochs=80, aux_side=0.5, groups=G)
wb, pred, logp = dev_set("wb2d")
lift, _, llogp = dev_set("ref3d")
w = 1.0 / np.exp(logp[np.arange(wb.M), wb.y]).clip(0.05); w = w / w.mean()


def cv(tag, ds, hp, **kw):
    path = Path(f"data/cache/cvm_{tag}.npy")
    if not path.exists():
        p = dev.cv_predict(ds, hp, (0, 1), **kw)
        idx = np.arange(ds.M)
        np.save(path, np.stack([gm(*p)[idx, ds.cut[:, j]] for j in range(len(PROGRESS))], 1))   # seeds combined, at the cut frames
    return np.load(path)


def report(label, p):
    top = p >= p.max(-1, keepdims=True) - 1e-6
    c = top[np.arange(wb.M), :, wb.y] / top.sum(-1)
    h, e = c[~pred].mean(0), c[pred].mean(0)
    print(f"{label:58s} hard {row(h)} | mean of predictable and hard {row(0.5 * (h + e))}", flush=True)
    dev.log(f"members | {label}", {"hard": h.tolist(), "mean_pred_hard": (0.5 * (h + e)).tolist()})


a = cv("wb2d_loss", wb, {**T, "jitter": 0.2, "bias_weight": 1.0}, bias=logp)
b = cv("lift_loss", lift, {**T, "bias_weight": 1.0}, bias=llogp)
report("2D (layout loss)", a)
report("2D + lift (generation 5 combination)", gm(a, b))
c = cv("wb2d_resample", wb, {**T, "jitter": 0.2, "resample": 1.0})
report("2D (resampled distractors)", c)
report("2D layout loss + 2D resampled + lift", gm(a, c, b))
d = cv("wb2d_weights", wb, {**T, "jitter": 0.2}, weights=w)
report("2D (weights)", d)
report("2D layout loss + resampled + weights + lift", gm(a, c, d, b))
e = cv("lift_resample", lift, {**T, "resample": 1.0})
report("2D loss + 2D resampled + lift loss + lift resampled", gm(a, c, b, e))
