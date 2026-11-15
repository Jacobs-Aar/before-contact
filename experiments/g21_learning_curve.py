"""Learning curve over all four dev folds: accuracy on held-out subjects against the number of training subjects."""
import numpy as np
from common import dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5)
SUBJ = (1, 2, 3, 4, 5, 6, 7, 10)
for name in ("wb2d", "tri3d"):
    ds, pred, logp = dev_set(name)
    print(f"== {name}")
    for k in (2, 4, 6):
        hard, both = [], []
        for held in dev.FOLDS:
            te = np.isin(ds.subject, held)
            pool = [s for s in SUBJ if s not in held]
            for rep in range(2):
                sub = list(np.random.default_rng(10 * rep + k).permutation(pool)[:k])
                tr = np.isin(ds.subject, sub)
                m = stream.train_model(ds.subset(tr), H, rep, bias=logp[tr])
                c = stream.correct_at_progress(stream.predict(m, ds.subset(te)), ds.subset(te))
                p = pred[te]
                hard.append(c[~p].mean(0)); both.append(0.5 * (c[~p].mean(0) + c[p].mean(0)))
        print(f"   {k} training subjects: hard {row(np.mean(hard, 0))} | mean of predictable and hard {row(np.mean(both, 0))}", flush=True)
        dev.log(f"learning curve | {name} | {k} subjects", {"hard": np.mean(hard, 0).tolist(), "mean_pred_hard": np.mean(both, 0).tolist()})
