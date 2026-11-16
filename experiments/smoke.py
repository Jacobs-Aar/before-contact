"""Smoke test of the streaming pipeline on the development folds: layout groups, layout-only model, first feature sets."""
import time, numpy as np
from before_contact.config import load_config
from before_contact import stream, dev
cfg = load_config([])
recs = stream.load_all(cfg, need_wb=False)
print(len(recs), "records")
gt2 = dev.dev_part(stream.build_2d(recs, "gt")); gt3 = dev.dev_part(stream.build_gt3d(recs))
print("dev", gt2.M, "T", gt2.T)
t0 = time.time(); pred, logp = dev.layout_groups(gt2); print(f"layout groups {time.time()-t0:.0f}s: predictable {pred.mean():.2f}")
np.save("data/cache/dev_predictable_tmp.npy", pred)
sc = dev.experiment("scene", gt2, dev.SCENE_HP, pred, seeds=(0,))
for name, ds, groups in [("gt2d dyn+rel+shape", gt2, ("dyn", "rel", "shape")), ("gt2d dyn+rel+shape+abs", gt2, ("dyn", "rel", "shape", "abs")),
                         ("gt2d dyn only", gt2, ("dyn",)), ("gt3d dyn+rel+shape", gt3, ("dyn", "rel", "shape")), ("gt3d dyn only", gt3, ("dyn",))]:
    dev.experiment(name, ds, dict(groups=groups), pred, seeds=(0,))
