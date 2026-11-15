"""Out-of-fold predictions for every input, then combinations of inputs (dev folds, debiased + side loss)."""
import sys
from pathlib import Path
import numpy as np
from common import dev, dev_set, dataset
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5)
SEEDS = (0, 1)


def at_cuts(prob, ds):
    idx = np.arange(ds.M)
    return np.stack([prob[:, idx, ds.cut[:, j]] for j in range(len(PROGRESS))], 2)        # [seeds, M, 9, 5]


def cv(name):
    path = Path(f"data/cache/cv_{name}.npy")
    ds, pred, logp = dev_set(name)
    if not path.exists():
        hp = H if not name.startswith("gt") else {k: v for k, v in H.items() if k != "aux_side"}
        np.save(path, at_cuts(dev.cv_predict(ds, hp, SEEDS, bias=logp), ds))
    return ds, pred, np.load(path)


def score(p, y):
    """p [M, 9, 5] -> credit [M, 9] with ties shared."""
    top = p >= p.max(-1, keepdims=True) - 1e-6
    return top[np.arange(len(y)), :, y] / top.sum(-1)


def report(label, p, y, pred):
    c = np.mean([score(q, y) for q in p], 0) if p.ndim == 4 else score(p, y)
    print(f"{label:52s} hard {row(c[~pred].mean(0))} | pred. {row(c[pred].mean(0))}", flush=True)
    dev.log(f"ensemble | {label}", {"hard": c[~pred].mean(0).tolist(), "predictable": c[pred].mean(0).tolist()})


gm = lambda *ps: np.exp(np.mean([np.log(p.clip(1e-6)) for p in ps], 0))
sets = {n: cv(n) for n in ("wb2d", "ref2d", "ref3d", "depth3d", "tri3d", "gt2d", "gt3d")}
ds, pred, _ = sets["wb2d"]
y = ds.y
print(f"{'progress':52s}      {row(PROGRESS)}")
for n in ("wb2d", "ref2d", "ref3d", "depth3d", "gt2d", "gt3d"):
    report(f"{n} (mean of single models)", sets[n][2], y, pred)
m = lambda n: sets[n][2].mean(0) if False else gm(*sets[n][2])            # the seeds of one input combined
report("wb2d, 2 seeds combined", m("wb2d"), y, pred)
report("one RGB camera: wb2d + ref3d", gm(m("wb2d"), m("ref3d")), y, pred)
report("one RGB camera: wb2d + ref2d + ref3d", gm(m("wb2d"), m("ref2d"), m("ref3d")), y, pred)
report("one RGB-D camera: depth3d + wb2d", gm(m("depth3d"), m("wb2d")), y, pred)
report("one RGB-D camera: depth3d + wb2d + ref3d", gm(m("depth3d"), m("wb2d"), m("ref3d")), y, pred)
# two cameras: one prediction per recording
t, tpred, tp = sets["tri3d"]
rec = np.array(["/".join(k.split("/")[1:]) for k in ds.key])
trec = np.array(["/".join(k.split("/")[1:]) for k in t.key])
def per_recording(name):
    p = m(name)
    out = np.zeros((t.M,) + p.shape[1:], np.float32)
    for i, r in enumerate(trec):
        out[i] = gm(*p[rec == r])
    return out
report("two RGB cameras: tri3d (mean of single models)", tp, t.y, tpred)
report("two RGB cameras: both cameras' wb2d", per_recording("wb2d"), t.y, tpred)
report("two RGB cameras: tri3d + both wb2d", gm(gm(*tp), per_recording("wb2d")), t.y, tpred)
report("two RGB cameras: tri3d + both wb2d + both ref3d", gm(gm(*tp), per_recording("wb2d"), per_recording("ref3d")), t.y, tpred)
report("two RGB-D cameras: tri3d + wb2d + depth3d", gm(gm(*tp), per_recording("wb2d"), per_recording("depth3d")), t.y, tpred)
