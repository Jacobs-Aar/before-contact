"""How much has the reaching hand moved at each reach completion, and what does pure geometry give?"""
import numpy as np
from common import dev, dataset
from before_contact import stream
from before_contact.stream import PROGRESS, HAND0

for name in ("wb2d", "tri3d", "depth3d"):
    ds = dev.dev_part(dataset(name))
    frac, speed, head, near, seen, mov = [[] for _ in PROGRESS], [[] for _ in PROGRESS], [[] for _ in PROGRESS], [[] for _ in PROGRESS], [[] for _ in PROGRESS], [[] for _ in PROGRESS]
    onset = []
    for i in range(ds.M):
        s = int(ds.is_right[i]); L = ds.length[i]
        v = ds.val[i, :L, s, HAND0:]; ok = v.sum(-1) >= 8
        if ok.sum() < 3: continue
        c = np.array([ds.pts[i, t, s, HAND0:][v[t]].mean(0) if ok[t] else np.full(ds.dim, np.nan) for t in range(L)])
        first, last = np.flatnonzero(ok)[0], np.flatnonzero(ok)[-1]
        total = np.linalg.norm(c[last] - c[first])
        n = int(ds.omask[i].sum()); obj = ds.obj[i, :n]
        d_first = np.linalg.norm(c - c[first], axis=1)
        mv = np.flatnonzero(d_first > 0.1 * total)
        onset.append(mv[0] / L if len(mv) else 1.0)
        for j, q in enumerate(PROGRESS):
            t = ds.cut[i, j]
            tt = np.flatnonzero(ok[: t + 1])
            seen[j].append(len(tt) > 0)
            if len(tt) < 1: head[j].append(1 / n); near[j].append(1 / n); continue
            t1 = tt[-1]
            u = c[t1] - c[tt[0]]
            frac[j].append(np.linalg.norm(u) / max(total, 1e-6))
            near[j].append(float(np.argmin(np.linalg.norm(obj - c[t1], axis=1)) == ds.y[i]))
            if np.linalg.norm(u) < 1e-4: head[j].append(1 / n); continue
            d0 = obj - c[tt[0]]
            cos = d0 @ u / (np.linalg.norm(d0, axis=1) * np.linalg.norm(u) + 1e-9)
            head[j].append(float(np.argmax(cos) == ds.y[i]))
    print(f"== {name} (dev n={ds.M}); reaching hand taken from the dataset handedness, for diagnosis only")
    print("   progress                         " + " ".join(f"{100*q:5.0f}" for q in PROGRESS))
    print("   reaching hand seen so far (%)    " + " ".join(f"{100*np.mean(x):5.0f}" for x in seen))
    print("   share of hand travel done, median" + " ".join(f"{100*np.median(x):5.0f}" for x in frac))
    print("   heading rule (start->now), acc   " + " ".join(f"{100*np.mean(x):5.0f}" for x in head))
    print("   nearest-object rule, acc         " + " ".join(f"{100*np.mean(x):5.0f}" for x in near))
    print("   reach completion at which the hand has done 10%% of its travel: median %.2f, 25-75%% %.2f-%.2f" % (np.median(onset), *np.percentile(onset, [25, 75])))
