"""Sanity checks on the streaming model: exact ties at the first cutoff, causality under truncation, invariance to candidate order."""
import numpy as np, torch
from before_contact.config import load_config
from before_contact import stream, dev
cfg = load_config([])
recs = stream.load_all(cfg, need_wb=False)
full = stream.build_2d(recs, "gt"); ds = dev.dev_part(full)
print("target index distribution:", np.bincount(ds.y, minlength=5) / ds.M)
tr, te = ds.subset(~np.isin(ds.subject, (1, 5))), ds.subset(np.isin(ds.subject, (1, 5)))
for groups in (("dyn",), ("dyn", "rel", "shape")):
    m = stream.train_model(tr, dict(groups=groups), 0)
    p = stream.predict(m, te)
    c = stream.correct_at_progress(p, te).mean(0)
    # how often is the prediction an exact tie at the 10% cutoff?
    p10 = p[np.arange(te.M), te.cut[:, 0]]
    tie = (np.sort(p10, 1)[:, -1] - np.sort(p10, 1)[:, -2]) < 1e-6
    # causality: predictions at frame t from a sequence truncated after t must match
    t = 5
    trunc = te.subset(np.ones(te.M, bool)); trunc.pts = te.pts.copy(); trunc.val = te.val.copy()
    trunc.pts[:, t + 1:] = 0; trunc.val[:, t + 1:] = False
    p2 = stream.predict(m, trunc)
    # permute candidate order at test time
    perm = te.subset(np.ones(te.M, bool)); rng = np.random.default_rng(0)
    perm.obj, perm.osize, perm.omask, perm.y = te.obj.copy(), te.osize.copy(), te.omask.copy(), te.y.copy()
    for i in range(te.M):
        n = int(te.omask[i].sum()); o = rng.permutation(n)
        perm.obj[i, :n], perm.osize[i, :n] = te.obj[i, o], te.osize[i, o]; perm.y[i] = int(np.flatnonzero(o == te.y[i])[0])
    c3 = stream.correct_at_progress(stream.predict(m, perm), perm).mean(0)
    hv = np.array([te.val[i, te.cut[i, 0]].any() for i in range(te.M)])
    print(groups, "acc", (100 * c).round(0), "| ties at 10%:", tie.mean().round(2), "| causal max diff:", float(np.abs(p[:, :t + 1] - p2[:, :t + 1]).max()),
          "| acc with shuffled candidates", (100 * c3).round(0), "| any hand seen by 10% cutoff:", hv.mean().round(2),
          "| acc at 10% when hand unseen (shuffled):", (stream.correct_at_progress(stream.predict(m, perm), perm)[~hv, 0].mean() * 100).round(0))
