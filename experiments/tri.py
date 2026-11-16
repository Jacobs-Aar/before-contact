"""First test of two-camera triangulation: how many joints pass the ray-gap test and how far they are from the dataset annotation."""
import numpy as np
from pathlib import Path
from collections import defaultdict
from before_contact.config import load_config
from before_contact import stream, dexycb
cfg = load_config([])
recs = stream.load_all(cfg)
print(len(recs), "records with whole-body pose")
g = defaultdict(dict)
for r in recs: g[(r["subject"], r["sequence"])][r["serial"]] = r
sa, sb = [str(s) for s in cfg["data"]["serials"]]
pairs = [(v[sa], v[sb]) for v in g.values() if sa in v and sb in v]
print(len(pairs), "pairs")
res, gaps, errs, errc, valid, swaps, cd = [], [], [], [], [], [], []
for a, b in pairs[:150]:
    E = stream.extrinsics(cfg["data"]["root"], dexycb.load_meta(Path(cfg["data"]["root"]) / a["subject"] / a["sequence"])["extrinsics"])
    oa = stream.to_world(E[sa], a["obj_center_3d"][0]); ob = stream.to_world(E[sb], b["obj_center_3d"][0])
    res.append(np.linalg.norm(oa - ob, axis=1).max())
    cd.append(abs(a["contact"] - b["contact"]))
    b2 = {**b, "contact": a["contact"], "start": a["start"]}
    pa, va = stream.wb_points(a); pb, vb = stream.wb_points(b2)
    va, vb = stream.clean_identity(pa, va), stream.clean_identity(pb, vb)
    p3, v3 = stream.triangulate_pair(pa, va, pb, vb, E[sa], E[sb], a["intrinsics"], b["intrinsics"])
    side = int(a["is_right"]); s, c = a["start"], a["contact"]
    hv = a["hand_valid"][s:c]
    gt = stream.to_world(E[sa], a["joint_3d"][s:c])            # [T,21,3]
    valid.append([v3[:, side, stream.WRI].mean(), v3[:, side, stream.HAND0:].mean(), v3[:, 1 - side, stream.WRI].mean(), v3[:, side, stream.SHO].mean(), v3[:, side, stream.ELB].mean()])
    ok = hv & v3[:, side, stream.HAND0]
    if ok.any():
        errs += np.linalg.norm(p3[ok, side, stream.HAND0] - gt[ok, 0], axis=1).tolist()
        okc = hv & (v3[:, side, stream.HAND0:].sum(1) >= 8)
        for t in np.flatnonzero(okc):
            m = v3[t, side, stream.HAND0:]
            errc.append(np.linalg.norm(p3[t, side, stream.HAND0:][m].mean(0) - gt[t][m].mean(0)))
        wrong = hv & v3[:, 1 - side, stream.HAND0]
        swaps.append((np.linalg.norm(p3[wrong, 1 - side, stream.HAND0] - gt[wrong, 0], axis=1) < 0.05).mean() if wrong.any() else 0.0)
print("object centres agree between cameras (max m): median %.4f max %.4f" % (np.median(res), np.max(res)))
print("contact frame differs between the two cameras: %.0f%% of pairs, max %d frames" % (100 * np.mean(np.array(cd) > 0), max(cd)))
print("share of frames triangulated  reaching wrist %.2f  reaching hand joints %.2f  idle wrist %.2f  shoulder %.2f  elbow %.2f" % tuple(np.mean(valid, 0)))
print("3D error vs annotation (cm): wrist median %.1f 90%% %.1f | hand centre median %.1f 90%% %.1f" % (100*np.median(errs), 100*np.percentile(errs, 90), 100*np.median(errc), 100*np.percentile(errc, 90)))
print("idle-side slot actually holding the reaching hand: %.1f%% of frames" % (100 * np.mean(swaps)))
