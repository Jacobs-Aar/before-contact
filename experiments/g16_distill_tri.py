"""Does imitating the combined teacher also help the two-camera model itself, and is it more than label softening? (dev folds)"""
import numpy as np
from common import dev, dev_set
gm = lambda *ps: np.exp(np.mean([np.log(np.clip(p, 1e-6, None)) for p in ps], 0))
wb, pred, logp = dev_set("wb2d")
tri, tpred, tlogp = dev_set("tri3d")
teacher = np.load("data/cache/teacher_dev_wb2d.npy")
rec = np.array(["/".join(k.split("/")[1:]) for k in wb.key]); trec = np.array(["/".join(k.split("/")[1:]) for k in tri.key])
t_tri = np.stack([teacher[rec == r][0] for r in trec])
np.save("data/cache/teacher_dev_tri3d.npy", t_tri)
G = ("dyn", "rel", "shape")
dev.experiment("tri3d | student of the combined teacher, weight 0.5", tri, dict(groups=G, bias_weight=1.0, aux_side=0.5, teacher_weight=0.5), tpred,
               seeds=(0, 1), bias=tlogp, teacher=t_tri)
# control: the same amount of softening without a teacher's knowledge (uniform over the candidates, early frames most)
n = wb.omask.sum(1, keepdims=True)
uniform = (wb.omask / n)[:, None, :].repeat(wb.T, 1).astype(np.float32)
onehot = np.eye(5, dtype=np.float32)[wb.y][:, None, :].repeat(wb.T, 1)
ramp = np.clip(np.arange(wb.T)[None, :] / wb.length[:, None], 0, 1)[..., None]
soft = (1 - ramp) * uniform + ramp * onehot
dev.experiment("wb2d | control: labels softened towards uniform early (no teacher)", wb, dict(groups=G, bias_weight=1.0, aux_side=0.5, teacher_weight=0.5), pred,
               seeds=(0, 1), bias=logp, teacher=soft.astype(np.float32))
dev.experiment("wb2d | control: no mirroring, no teacher", wb, dict(groups=G, bias_weight=1.0, aux_side=0.5, mirror=False), pred, seeds=(0, 1), bias=logp)
