"""Is early accuracy limited by data, by confusing the two hands, or by model settings? (one RGB camera, dev folds)"""
import sys
import numpy as np
from common import dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

name, which = sys.argv[1], sys.argv[2]
ds, pred, logp = dev_set(name)
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0)
row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)

if which == "data":
    # train accuracy vs held-out accuracy, and a learning curve over the number of training subjects
    held = (1, 5)
    te = ds.subset(np.isin(ds.subject, held))
    pool = [s for s in (2, 6, 3, 7, 4, 10)]
    for k in (2, 4, 6):
        accs, tr_accs = [], []
        for seed in (0, 1, 2):
            subj = pool[:k] if seed == 0 else list(np.random.default_rng(seed).permutation(pool)[:k])
            m = np.isin(ds.subject, subj)
            model = stream.train_model(ds.subset(m), H, seed, bias=logp[m])
            accs.append(stream.correct_at_progress(stream.predict(model, te), te)[~pred[np.isin(ds.subject, held)]].mean(0))
            tr = ds.subset(m)
            tr_accs.append(stream.correct_at_progress(stream.predict(model, tr), tr)[~pred[m]].mean(0))
        print(f"train on {k} subjects: hard held-out {row(np.mean(accs, 0))}\n                     hard train    {row(np.mean(tr_accs, 0))}", flush=True)
if which == "side":
    # oracle: hide the non-reaching arm and hand (dataset handedness; diagnosis only)
    o = ds.subset(np.ones(ds.M, bool)); o.val = ds.val.copy()
    for i in range(ds.M):
        o.val[i, :, 1 - int(ds.is_right[i])] = False
    dev.experiment(f"{name} | oracle: only the reaching side visible", o, H, pred, seeds=(0, 1), bias=logp)
    dev.experiment(f"{name} | + predict which hand reaches (aux 0.5)", ds, {**H, "aux_side": 0.5}, pred, seeds=(0, 1), bias=logp)
    dev.experiment(f"{name} | + mirror averaging at test time", ds, H, pred, seeds=(0, 1), bias=logp, tta=True)
if which == "hp":
    for label, hp in [("dropout 0.4", dict(dropout=0.4)), ("hidden 64", dict(hidden=64)), ("hidden 256, 2 layers", dict(hidden=256, layers=2)),
                      ("epochs 80", dict(epochs=80)), ("noise 0.015", dict(noise=0.015)), ("early weight 2", dict(early_weight=2.0)),
                      ("frame drop 0.2", dict(frame_drop=0.2)), ("wd 0.1", dict(wd=0.1))]:
        dev.experiment(f"{name} | {label}", ds, {**H, **hp}, pred, seeds=(0, 1), bias=logp)
