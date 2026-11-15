"""Why is the reaching hand triangulated on only three quarters of the frames? Coverage by reach completion and cause."""
import numpy as np
from pathlib import Path
from collections import defaultdict
from common import cfg
from before_contact import stream, dexycb
from before_contact.stream import HAND0, WRI

recs = stream.load_all(cfg)
g = defaultdict(dict)
for r in recs: g[(r["subject"], r["sequence"])][r["serial"]] = r
sa, sb = [str(s) for s in cfg["data"]["serials"]]
bins = [(0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)]
acc = {b: defaultdict(list) for b in bins}
for (subject, sequence), v in g.items():
    if sa not in v or sb not in v: continue
    a, b = v[sa], v[sb]
    b = {**b, "contact": a["contact"], "start": a["start"]}
    E = stream.extrinsics(cfg["data"]["root"], dexycb.load_meta(Path(cfg["data"]["root"]) / subject / sequence)["extrinsics"])
    pa, va0 = stream.wb_points(a); pb, vb0 = stream.wb_points(b)
    va, vb = stream.clean_identity(pa, va0), stream.clean_identity(pb, vb0)
    side = int(a["is_right"]); L = len(pa)
    hand = lambda val, s: val[:, s, HAND0:].sum(-1) >= 8
    # triangulate the reaching hand's centre under both pairings, to see whether a wrong pairing explains misses
    oa, da = stream.rays(E[sa], a["intrinsics"], pa[:, side, HAND0:])
    gaps = []
    for sb_side in (side, 1 - side):
        ob, db = stream.rays(E[sb], b["intrinsics"], pb[:, sb_side, HAND0:])
        _, gap = stream.triangulate(oa, da, ob, db)
        gaps.append(np.median(gap, axis=1))
    p3, v3 = stream.triangulate_pair(pa, va, pb, vb, E[sa], E[sb], a["intrinsics"], b["intrinsics"])
    tri_any = (v3[:, side, HAND0:].sum(-1) >= 8) | (v3[:, 1 - side, HAND0:].sum(-1) >= 8)
    for t in range(L):
        q = t / L
        bn = next(x for x in bins if x[0] <= q < x[1])
        d = acc[bn]
        A, B = hand(va, side)[t], hand(vb, side)[t]
        d["A sees it"].append(A); d["B sees it"].append(B); d["both"].append(A and B)
        d["B has it under the other label"].append(A and not B and hand(vb, 1 - side)[t] and gaps[1][t] < 0.04)
        d["lost to the duplicate-wrist check"].append((hand(va0, side)[t] and not A) or (hand(vb0, side)[t] and not B))
        d["triangulated (reaching slot)"].append(v3[t, side, HAND0:].sum() >= 8)
        d["triangulated (either slot)"].append(tri_any[t])
        d["rays meet within 4 cm, same labels"].append(A and B and gaps[0][t] < 0.04)
print(f"{'share of frames (%)':38s}" + "".join(f"{int(100*b[0]):>4d}-{int(100*min(b[1],1)):<3d}%" for b in bins))
for k in acc[bins[0]]:
    print(f"{k:38s}" + "".join(f"{100*np.mean(acc[b][k]):9.0f}" for b in bins))
