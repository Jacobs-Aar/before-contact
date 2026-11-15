"""One-camera student imitating a two-camera teacher (dev folds).

Teacher: triangulated 3D + both cameras' 2D, out-of-fold predictions per recording. The student
sees one camera only; the second camera is used solely to produce training targets.
"""
import numpy as np
from common import dev, dev_set
from before_contact import stream

gm = lambda *ps: np.exp(np.mean([np.log(np.clip(p, 1e-6, None)) for p in ps], 0))
wb, pred, logp = dev_set("wb2d")
tri, _, _ = dev_set("tri3d")
P_wb, P_tri = np.load("data/cache/cvfull_wb2d.npy"), np.load("data/cache/cvfull_tri3d.npy")
rec = np.array(["/".join(k.split("/")[1:]) for k in wb.key]); trec = np.array(["/".join(k.split("/")[1:]) for k in tri.key])
pos = {r: i for i, r in enumerate(trec)}
both = gm(*P_wb)
teacher = np.zeros_like(both)
for r in np.unique(rec):
    m = rec == r
    t = gm(gm(*P_tri)[pos[r]], gm(*both[m])) if r in pos else gm(*both[m])
    teacher[m] = t / t.sum(-1, keepdims=True).clip(1e-6)
teacher = (teacher * wb.omask[:, None, :]).astype(np.float32)
np.save("data/cache/teacher_dev_wb2d.npy", teacher)
G = ("dyn", "rel", "shape")
for tw in (0.5, 0.8):
    dev.experiment(f"wb2d | student of the two-camera teacher, weight {tw}", wb, dict(groups=G, bias_weight=1.0, aux_side=0.5, teacher_weight=tw), pred,
                   seeds=(0, 1), bias=logp, teacher=teacher)
lift, lpred, llogp = dev_set("ref3d")
dev.experiment("ref3d | student of the two-camera teacher, weight 0.5", lift, dict(groups=G, bias_weight=1.0, aux_side=0.5, teacher_weight=0.5), lpred,
               seeds=(0, 1), bias=llogp, teacher=teacher)
