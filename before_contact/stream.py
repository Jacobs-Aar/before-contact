"""Streaming target prediction from estimated body and hand keypoints.

A second, self-contained pipeline next to data.py / models.py / engine.py (which stay as the v1
baseline). Differences:

* Person input comes from a whole-body pose estimator (both arms and both hands, from the first
  frame), optionally lifted to 3D by triangulating the two cameras or by reading a depth image.
* The model is causal and runs over every frame of the reach, giving a prediction at each frame.
  It is trained with a loss at every frame, so one recording supervises every reach completion.
* Everything is held in memory as tensors and features are computed on the GPU, so a model trains
  in seconds and augmentations (mirroring, noise, geometric jitter, synthetic distractors) are free.
* Features come in groups so that the ones that can carry the table-layout shortcut can be switched
  off:  dyn (motion relative to each candidate; silent while nothing moves), rel (offsets between
  hand and candidate), shape (hand and arm configuration), abs (absolute positions).

Keypoint layout per side (0 = left, 1 = right), 24 points: shoulder, elbow, wrist, 21 hand joints
(hand joint 0 is the hand's own wrist point).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import dexycb
from .data import cutoff_frame, usable_records
from .preprocess import load_records

SHO, ELB, WRI, HAND0 = 0, 1, 2, 3
NPTS = 24
BODY = {0: (5, 7, 9), 1: (6, 8, 10)}          # COCO-WholeBody: shoulder, elbow, wrist per side
HANDS = {0: slice(91, 112), 1: slice(112, 133)}
TIPS = [HAND0 + i for i in (4, 8, 12, 16, 20)]
MAX_OBJ = 5
PROGRESS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# --------------------------------------------------------------------------- loading
def wholebody_path(root: str | Path, rec: dict) -> Path:
    return Path(root) / rec["serial"] / f"{rec['subject']}__{rec['sequence']}.npz"


def load_all(cfg: dict, need_wb: bool = True) -> list[dict]:
    """Usable records (contact found, objects frozen) with the whole-body keypoints attached."""
    recs = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    recs = usable_records(recs, cfg)
    out = []
    for r in recs:
        p = wholebody_path(cfg["data"]["wholebody_dir"], r)
        if not p.exists():
            if not need_wb:
                out.append(r)
            continue
        with np.load(p) as z:
            out.append({**r, "wb_kp": z["kp"], "wb_score": z["score"]})
    return out


def sample_key(rec: dict) -> str:
    return f"{rec['serial']}/{rec['subject']}/{rec['sequence']}"


def split_name(rec: dict, test_subjects=(8, 9)) -> str:
    if rec["subject_index"] + 1 in test_subjects:
        return "test"
    return {3: "val", 8: "test_seen"}.get(rec["seq_index"] % 10, "train")


# --------------------------------------------------------------------------- tracks
def _norm_px(xy: np.ndarray) -> np.ndarray:
    return (xy - np.array([dexycb.IMG_W / 2, dexycb.IMG_H / 2], np.float32)) / (dexycb.IMG_W / 2)


def wb_points(rec: dict, min_score: float = 1.5, border: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Estimated keypoints in pixels [T, 2, 24, 2] and their validity [T, 2, 24], frames start..contact-1.

    A point is valid when the estimator is confident and it is not pinned to the image border
    (the estimator piles the keypoints of an out-of-view hand onto the border).
    """
    s, c = rec["start"], rec["contact"]
    kp, sc = rec["wb_kp"][s:c], rec["wb_score"][s:c]
    T = c - s
    pts = np.zeros((T, 2, NPTS, 2), np.float32)
    val = np.zeros((T, 2, NPTS), bool)
    for side in (0, 1):
        idx = list(BODY[side]) + list(range(HANDS[side].start, HANDS[side].stop))
        p, q = kp[:, idx], sc[:, idx]
        inside = (p[..., 0] > border) & (p[..., 0] < dexycb.IMG_W - 1 - border) & \
                 (p[..., 1] > border) & (p[..., 1] < dexycb.IMG_H - 1 - border)
        pts[:, side], val[:, side] = p, (q > min_score) & inside
    return pts, val


def clean_identity(pts: np.ndarray, val: np.ndarray, merge_px: float = 25.0) -> np.ndarray:
    """Causal fix for the estimator placing both arms on one arm.

    When the two wrists (or the two hand centres) coincide, one of them is a copy. The copy is the
    side that just jumped there: the side whose position is further from where it was in the
    previous frame. That side is marked invalid for the frame. Uses only current and past frames.
    """
    val = val.copy()
    T = len(pts)
    last = [None, None]
    for t in range(T):
        w = pts[t, :, WRI]
        both = val[t, 0, WRI] and val[t, 1, WRI]
        if both and np.linalg.norm(w[0] - w[1]) < merge_px:
            jump = [np.linalg.norm(w[s] - last[s]) if last[s] is not None else 0.0 for s in (0, 1)]
            bad = int(np.argmax(jump)) if jump[0] != jump[1] else None
            if bad is not None:
                val[t, bad] = False
        for s in (0, 1):
            if val[t, s, WRI]:
                last[s] = w[s].copy()
    return val


def stabilise_slots(pts: np.ndarray, val: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Keep each hand in the same slot over time (causal).

    The estimator's left/right labels, and the left/right pairing between two cameras, can flip
    from one frame to the next; to a model that follows each slot through time that looks like a
    hand teleporting. Per frame, the two slots are swapped when that makes the hands continue from
    where each slot's hand was last seen. `reach` is the cost charged for a hand appearing in a slot
    with no history (in the units of pts), which is also the largest jump treated as a continuation.
    """
    pts, val = pts.copy(), val.copy()
    last = [None, None]

    def centre(t, s):
        v = val[t, s, HAND0:]
        if v.sum() >= 8:
            return pts[t, s, HAND0:][v].mean(0)
        return pts[t, s, WRI] if val[t, s, WRI] else None

    for t in range(len(pts)):
        cur = [centre(t, 0), centre(t, 1)]
        if all(c is None for c in cur) or all(l is None for l in last):
            pass
        else:
            cost = []
            for swap in (False, True):
                total = 0.0
                for s in (0, 1):
                    if cur[s] is None:
                        continue
                    prev = last[1 - s] if swap else last[s]
                    total += min(float(np.linalg.norm(cur[s] - prev)), 2 * reach) if prev is not None else reach
                cost.append(total)
            if cost[1] < cost[0] - 1e-6:
                pts[t], val[t] = pts[t, ::-1].copy(), val[t, ::-1].copy()
                cur = cur[::-1]
        for s in (0, 1):
            if cur[s] is not None:
                last[s] = cur[s]
    return pts, val


def smooth_causal(pts: np.ndarray, val: np.ndarray, alpha: float) -> np.ndarray:
    """Exponential smoothing over time using past frames only: s_t = alpha * x_t + (1 - alpha) * s_{t-1}.

    Runs per keypoint over its valid frames; a keypoint's first valid frame starts the filter.
    """
    out = pts.copy()
    state = np.zeros(pts.shape[1:], pts.dtype)
    started = np.zeros(val.shape[1:], bool)
    for t in range(len(pts)):
        v = val[t]
        new = v & ~started
        state[new] = pts[t][new]
        upd = v & started
        state[upd] = alpha * pts[t][upd] + (1 - alpha) * state[upd]
        started |= v
        out[t][v] = state[v]
    return out


def gt_points(rec: dict, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """The dataset's hand annotation in the same layout: reaching side only, no arm."""
    s, c = rec["start"], rec["contact"]
    j = (rec["joint_2d"] if dim == 2 else rec["joint_3d"])[s:c]
    ok = rec["hand_valid"][s:c]
    T = c - s
    pts = np.zeros((T, 2, NPTS, dim), np.float32)
    val = np.zeros((T, 2, NPTS), bool)
    side = int(rec["is_right"])
    pts[:, side, HAND0:] = j
    pts[:, side, WRI] = j[:, 0]
    val[:, side, HAND0:] = ok[:, None]
    val[:, side, WRI] = ok
    return pts, val


# --------------------------------------------------------------------------- two-view geometry
_EXTR: dict[str, dict[str, np.ndarray]] = {}


def extrinsics(root: str, name: str) -> dict[str, np.ndarray]:
    """Camera-to-world transforms [3, 4] per camera serial for one calibration session."""
    if name not in _EXTR:
        raw = dexycb._read_yaml(Path(root) / "calibration" / f"extrinsics_{name}" / "extrinsics.yml")["extrinsics"]
        _EXTR[name] = {k: np.asarray(v, np.float64).reshape(3, 4) for k, v in raw.items()}
    return _EXTR[name]


def to_world(E: np.ndarray, p_cam: np.ndarray) -> np.ndarray:
    return p_cam @ E[:, :3].T + E[:, 3]


def rays(E: np.ndarray, intr: np.ndarray, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy = intr
    d = np.stack([(px[..., 0] - cx) / fx, (px[..., 1] - cy) / fy, np.ones(px.shape[:-1])], -1)
    d = d @ E[:, :3].T
    return E[:, 3], d / np.linalg.norm(d, axis=-1, keepdims=True)


def triangulate(o1, d1, o2, d2) -> tuple[np.ndarray, np.ndarray]:
    """Midpoint of the shortest segment between two rays, and the length of that segment."""
    w = o1 - o2
    b = (d1 * d2).sum(-1)
    d_, e_ = (d1 * w).sum(-1), (d2 * w).sum(-1)
    den = np.maximum(1 - b * b, 1e-9)
    s = (b * e_ - d_) / den
    t = (e_ - b * d_) / den
    p1, p2 = o1 + s[..., None] * d1, o2 + t[..., None] * d2
    return (p1 + p2) / 2, np.linalg.norm(p1 - p2, axis=-1)


def triangulate_pair(pa, va, pb, vb, Ea, Eb, ia, ib, max_gap: float = 0.04):
    """Lift two views' 2D keypoints [T, 2, 24, 2] to world-frame 3D.

    The two estimates check each other: per frame, the left/right pairing between the views
    (same or swapped) is the one whose arm joints triangulate with the smaller gap, and a joint is
    kept only if its two rays pass within `max_gap` metres of each other.
    """
    oa, da = rays(Ea, ia, pa)
    out_p = np.zeros(pa.shape[:-1] + (3,), np.float32)
    out_v = np.zeros(pa.shape[:-1], bool)
    cand = []
    for swap in (False, True):
        pb_, vb_ = (pb[:, ::-1], vb[:, ::-1]) if swap else (pb, vb)
        ob, db = rays(Eb, ib, pb_)
        p, gap = triangulate(oa, da, ob, db)
        ok = va & vb_
        body_gap = np.where(ok[:, :, :HAND0], gap[:, :, :HAND0], max_gap * 2).mean(axis=(1, 2))
        cand.append((p, gap, ok, body_gap))
    use_swap = cand[1][3] < cand[0][3]
    for t in range(len(pa)):
        p, gap, ok, _ = cand[int(use_swap[t])]
        out_p[t] = p[t]
        out_v[t] = ok[t] & (gap[t] < max_gap)
    return out_p, out_v


# --------------------------------------------------------------------------- dataset in memory
class ReachSet:
    """All samples of one input mode as padded arrays.

    pts [M, T, 2, 24, D]  val [M, T, 2, 24]  obj [M, 5, D]  osize [M, 5, 3]  omask [M, 5]
    y [M] target index     length [M] frames from start to contact-1
    """

    def __init__(self, pts, val, obj, osize, y, meta, ocls=None):
        self.M = len(pts)
        self.T = max(len(p) for p in pts)
        D = pts[0].shape[-1]
        self.dim = D
        self.pts = np.zeros((self.M, self.T, 2, NPTS, D), np.float32)
        self.val = np.zeros((self.M, self.T, 2, NPTS), bool)
        self.obj = np.zeros((self.M, MAX_OBJ, D), np.float32)
        self.osize = np.zeros((self.M, MAX_OBJ, 3), np.float32)
        self.omask = np.zeros((self.M, MAX_OBJ), bool)
        self.ocls = np.zeros((self.M, MAX_OBJ), np.int64)       # YCB class id (1-21), 0 = empty slot
        self.up = np.zeros((self.M, D), np.float32)             # table normal (3D inputs only), set by fit_up
        self.length = np.array([len(p) for p in pts])
        self.y = np.asarray(y)
        for i in range(self.M):
            n = len(obj[i])
            self.pts[i, : len(pts[i])], self.val[i, : len(pts[i])] = pts[i], val[i]
            self.obj[i, :n], self.osize[i, :n], self.omask[i, :n] = obj[i], osize[i], True
            if ocls is not None:
                self.ocls[i, :n] = ocls[i]
        self.meta = meta  # list of dicts: key, subject (1-10), seq_index, serial, split, is_right
        self.subject = np.array([m["subject"] for m in meta])
        self.split = np.array([m["split"] for m in meta])
        self.key = np.array([m["key"] for m in meta])
        self.is_right = np.array([m["is_right"] for m in meta])
        self.cut = np.stack([[min(int(np.floor(q * L)), L - 1) for q in PROGRESS] for L in self.length])

    def subset(self, mask: np.ndarray) -> "ReachSet":
        out = object.__new__(ReachSet)
        out.__dict__.update(self.__dict__)
        for k in ("pts", "val", "obj", "osize", "omask", "ocls", "up", "length", "y", "subject", "split", "key", "is_right", "cut"):
            setattr(out, k, getattr(self, k)[mask])
        out.meta = [m for m, keep in zip(self.meta, mask) if keep]
        out.M = int(mask.sum())
        return out


def fit_up(ds: "ReachSet", group: np.ndarray, toward: np.ndarray) -> None:
    """Table normal per group of samples that share a coordinate frame (3D inputs).

    The objects rest on the table, so the direction in which their centres vary least is the
    table normal. `toward` [M, 3] is a point known to be above the table (the camera), used for the sign.
    """
    for g in np.unique(group):
        m = group == g
        pts = ds.obj[m][ds.omask[m]]
        centre = pts.mean(0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][-1]
        if (toward[m].mean(0) - centre) @ normal < 0:
            normal = -normal
        ds.up[m] = normal.astype(np.float32)


def _meta(rec: dict) -> dict:
    return {"key": sample_key(rec), "subject": rec["subject_index"] + 1, "seq_index": rec["seq_index"],
            "serial": rec["serial"], "split": split_name(rec), "is_right": bool(rec["is_right"])}


def _box_size(rec: dict) -> np.ndarray:
    b = rec["obj_box"][rec["start"]]
    wh = (b[:, 2:] - b[:, :2]) / (dexycb.IMG_W / 2)
    return np.concatenate([wh, np.zeros((len(wh), 1), np.float32)], 1)


def build_2d(recs: list[dict], source: str = "wb", clean: bool = True, smooth: float = 0.0, jitter_px: float = 0.0,
             stable: bool = False) -> ReachSet:
    """Single-camera, image-plane inputs. source: wb (estimator) | gt (dataset hand annotation).

    smooth: causal exponential smoothing factor (0 = off). jitter_px: independent per-frame noise
    added to every keypoint, to measure how sensitive a model is to tracking jitter.
    """
    rng = np.random.default_rng(0)
    P, V, O, S, Y, M, C = [], [], [], [], [], [], []
    for r in recs:
        if source == "wb":
            p, v = wb_points(r)
            if clean:
                v = clean_identity(p, v)
            if stable:
                p, v = stabilise_slots(p, v, reach=40.0)
        else:
            p, v = gt_points(r, 2)
        if jitter_px > 0:
            p = p + rng.normal(0, jitter_px, p.shape).astype(np.float32)
        if smooth > 0:
            p = smooth_causal(p, v, smooth)
        P.append(_norm_px(p)); V.append(v)
        O.append(_norm_px(r["obj_center_2d"][r["start"]])); S.append(_box_size(r))
        Y.append(r["target"]); M.append(_meta(r)); C.append(np.asarray(r["ycb_ids"]))
    return ReachSet(P, V, O, S, Y, M, C)


def build_gt3d(recs: list[dict]) -> ReachSet:
    """Dataset 3D hand annotation, camera frame, metres (upper bound)."""
    P, V, O, S, Y, M, C = [], [], [], [], [], [], []
    for r in recs:
        p, v = gt_points(r, 3)
        P.append(p); V.append(v); O.append(r["obj_center_3d"][r["start"]]); S.append(_box_size(r))
        Y.append(r["target"]); M.append(_meta(r)); C.append(np.asarray(r["ycb_ids"]))
    ds = ReachSet(P, V, O, S, Y, M, C)
    fit_up(ds, np.array([f"{m['serial']}/{r['subject']}" for m, r in zip(M, recs)]), np.zeros((ds.M, 3)))
    return ds


def build_two_view(recs: list[dict], cfg: dict, clean: bool = True, stable: bool = False) -> ReachSet:
    """One sample per recording: the two cameras' estimates triangulated into world-frame 3D."""
    from collections import defaultdict
    groups = defaultdict(dict)
    for r in recs:
        groups[(r["subject"], r["sequence"])][r["serial"]] = r
    serials = [str(s) for s in cfg["data"]["serials"]]
    P, V, O, S, Y, M, C, G, CAM = [], [], [], [], [], [], [], [], []
    for (subject, sequence), g in sorted(groups.items()):
        if any(s not in g for s in serials):
            continue
        a, b = g[serials[0]], g[serials[1]]
        if a["contact"] != b["contact"] or a["start"] != b["start"]:
            b = {**b, "contact": a["contact"], "start": a["start"]}
        E = extrinsics(cfg["data"]["root"], dexycb.load_meta(Path(cfg["data"]["root"]) / subject / sequence)["extrinsics"])
        pa, va = wb_points(a)
        pb, vb = wb_points(b)
        if clean:
            va, vb = clean_identity(pa, va), clean_identity(pb, vb)
        p3, v3 = triangulate_pair(pa, va, pb, vb, E[a["serial"]], E[b["serial"]], a["intrinsics"], b["intrinsics"])
        if stable:
            p3, v3 = stabilise_slots(p3, v3, reach=0.10)
        P.append(p3); V.append(v3)
        O.append(to_world(E[a["serial"]], a["obj_center_3d"][a["start"]]).astype(np.float32)); S.append(_box_size(a))
        Y.append(a["target"]); M.append({**_meta(a), "serial": "both"}); C.append(np.asarray(a["ycb_ids"]))
        G.append(subject); CAM.append(E[a["serial"]][:, 3])
    ds = ReachSet(P, V, O, S, Y, M, C)
    fit_up(ds, np.array(G), np.array(CAM))
    return ds


def depth_path(root: str | Path, rec: dict, t: int) -> Path:
    return Path(root) / rec["subject"] / rec["sequence"] / rec["serial"] / f"aligned_depth_to_color_{t:06d}.png"


def lift_with_depth(root: str, rec: dict, pts: np.ndarray, val: np.ndarray, win: int = 3, max_range: float = 2.5,
                    near: bool = False, hand_band: float = 0.08):
    """Lift one camera's 2D keypoints [T, 2, 24, 2] to camera-frame 3D with that camera's depth image.

    Depth is the median of the valid readings in a small window around the keypoint; a keypoint
    with no reading there, or one further than `max_range` metres, is dropped.

    near=True is a sturdier variant for hands, which are thin and in front of the table: the
    reading is the nearer quartile of the window (so a keypoint on the hand's edge does not pick
    up the table behind it), and a hand joint further than `hand_band` metres from the hand's
    median depth is pulled to that median.
    """
    from PIL import Image
    fx, fy, cx, cy = rec["intrinsics"]
    out = np.zeros(pts.shape[:-1] + (3,), np.float32)
    ok = np.zeros(val.shape, bool)
    for i in range(len(pts)):
        path = depth_path(root, rec, rec["start"] + i)
        if not path.exists():
            continue
        depth = np.asarray(Image.open(path)).astype(np.float32) / 1000.0
        for s, j in zip(*np.nonzero(val[i])):
            u, v = int(round(pts[i, s, j, 0])), int(round(pts[i, s, j, 1]))
            patch = depth[max(v - win, 0): v + win + 1, max(u - win, 0): u + win + 1]
            patch = patch[(patch > 0.1) & (patch < max_range)]
            if patch.size:
                z = float(np.percentile(patch, 25) if near else np.median(patch))
                out[i, s, j] = ((pts[i, s, j, 0] - cx) / fx * z, (pts[i, s, j, 1] - cy) / fy * z, z)
                ok[i, s, j] = True
        if near:
            for s in (0, 1):
                h = ok[i, s, HAND0:]
                if h.sum() >= 4:
                    zs = out[i, s, HAND0:, 2]
                    med = float(np.median(zs[h]))
                    for j in np.flatnonzero(h & (np.abs(zs - med) > hand_band)):
                        jj = HAND0 + j
                        out[i, s, jj] = ((pts[i, s, jj, 0] - cx) / fx * med, (pts[i, s, jj, 1] - cy) / fy * med, med)
    return out, ok


def build_depth(recs: list[dict], cfg: dict, clean: bool = True, near: bool = False, stable: bool = False) -> ReachSet:
    """Single RGB-D camera: estimated keypoints lifted to camera-frame 3D with the depth image."""
    P, V, O, S, Y, M, C = [], [], [], [], [], [], []
    for r in recs:
        p, v = wb_points(r)
        if clean:
            v = clean_identity(p, v)
        if stable:
            p, v = stabilise_slots(p, v, reach=40.0)
        p3, v3 = lift_with_depth(cfg["data"]["root"], r, p, v, near=near)
        P.append(p3); V.append(v3); O.append(r["obj_center_3d"][r["start"]]); S.append(_box_size(r))
        Y.append(r["target"]); M.append(_meta(r)); C.append(np.asarray(r["ycb_ids"]))
    ds = ReachSet(P, V, O, S, Y, M, C)
    fit_up(ds, np.array([f"{m['serial']}/{r['subject']}" for m, r in zip(M, recs)]), np.zeros((ds.M, 3)))
    return ds


# --------------------------------------------------------------------------- features (torch, on device)
def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm(dim=-1, keepdim=True) + 1e-6)


def _first_valid(x: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Along time (dim 1): the earliest valid value seen so far, and whether one has been seen."""
    B, T = ok.shape[:2]
    idx = torch.arange(T, device=x.device).view(1, T, *([1] * (ok.dim() - 2))).expand_as(ok)
    first = torch.where(ok, idx, torch.full_like(idx, T)).cummin(dim=1).values
    seen = first < T
    first = first.clamp(max=T - 1)   # placeholder index while nothing has been seen; zeroed below
    return torch.gather(x, 1, first.unsqueeze(-1).expand_as(x)) * seen.unsqueeze(-1), seen


def _hold(x: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Along time: the most recent valid value (zero-order hold), and whether one exists yet."""
    B, T = ok.shape[:2]
    idx = torch.arange(T, device=x.device).view(1, T, *([1] * (ok.dim() - 2))).expand_as(ok)
    last = torch.where(ok, idx, torch.full_like(idx, -1)).cummax(dim=1).values
    seen = last >= 0
    return torch.gather(x, 1, last.clamp(min=0).unsqueeze(-1).expand_as(x)) * seen.unsqueeze(-1), seen


GROUPS = ("dyn", "canon", "rel", "shape", "abs", "scene")
LAGS = (1, 2, 4, 8)


def featurize(pts, val, obj, osize, omask, groups: tuple[str, ...], up=None, speed_scale: float = 20.0) -> torch.Tensor:
    """Per frame, side and candidate features [B, T, 2, N, F].

    pts [B, T, 2, 24, D], val [B, T, 2, 24], obj [B, N, D], osize [B, N, 3], omask [B, N].
    """
    B, T, _, _, D = pts.shape
    N = obj.shape[1]
    hv = val[..., HAND0:].float()
    n_hand = hv.sum(-1)
    centre_hand = (pts[..., HAND0:, :] * hv.unsqueeze(-1)).sum(-2) / n_hand.clamp(min=1).unsqueeze(-1)
    wrist, elbow, shoulder = pts[..., WRI, :], pts[..., ELB, :], pts[..., SHO, :]
    arm_ok = val[..., WRI] & val[..., ELB]
    hand_ok = n_hand >= 8
    ext = wrist + 0.5 * (wrist - elbow)                       # forearm extended past the wrist
    c_raw = torch.where(hand_ok.unsqueeze(-1), centre_hand, ext)
    c_ok = hand_ok | arm_ok
    c, seen = _hold(c_raw, c_ok)                              # [B, T, 2, D]
    c0, _ = _first_valid(c, seen)
    o = obj.view(B, 1, 1, N, D)
    d = o - c.unsqueeze(3)                                    # [B, T, 2, N, D]
    dist = d.norm(dim=-1, keepdim=True)
    dn = _unit(d)
    feats = []
    flags = torch.stack([seen.float(), c_ok.float(), hand_ok.float(), arm_ok.float()], -1)  # [B, T, 2, 4]
    feats.append(flags.unsqueeze(3).expand(B, T, 2, N, 4))
    if "dyn" in groups:
        for lag in LAGS:
            prev = torch.cat([c[:, :1].expand(-1, lag, -1, -1), c[:, :-lag]], 1)
            ok = torch.cat([torch.zeros_like(seen[:, :lag]), seen[:, :-lag]], 1) & seen
            v = (c - prev) / lag * speed_scale * ok.unsqueeze(-1)
            speed = v.norm(dim=-1, keepdim=True)              # [B, T, 2, 1]
            gate = torch.tanh(speed * 2.0)
            cos = (_unit(v).unsqueeze(3) * dn).sum(-1, keepdim=True)
            sin = (1 - cos.pow(2)).clamp(min=0).sqrt()
            g = gate.unsqueeze(3)
            feats += [cos * g, sin * g, (speed.unsqueeze(3) * cos), speed.unsqueeze(3).expand(B, T, 2, N, 1)]
        u = c - c0                                            # displacement since first seen
        un = u.norm(dim=-1, keepdim=True)
        d0 = o - c0.unsqueeze(3)
        d0n = d0.norm(dim=-1, keepdim=True)
        gate = torch.tanh(un * 10.0).unsqueeze(3)
        cos0 = (_unit(u).unsqueeze(3) * _unit(d0)).sum(-1, keepdim=True)
        closed = 1 - dist / (d0n + 1e-6)                      # share of the initial distance already covered
        feats += [cos0 * gate, (1 - cos0.pow(2)).clamp(min=0).sqrt() * gate, closed.clamp(-2, 1),
                  un.unsqueeze(3).expand(B, T, 2, N, 1) * 3.0]
        fore = _unit(wrist - elbow) * arm_ok.unsqueeze(-1)
        dw = _unit(o - wrist.unsqueeze(3))
        feats.append((fore.unsqueeze(3) * dw).sum(-1, keepdim=True))
        # where the hand itself points: wrist -> middle knuckle, and (in 3D) the palm normal
        k_ok = (val[..., HAND0] & val[..., HAND0 + 9]).unsqueeze(-1)
        axis = _unit(pts[..., HAND0 + 9, :] - pts[..., HAND0, :]) * k_ok
        feats.append((axis.unsqueeze(3) * dn).sum(-1, keepdim=True))
        if D == 3:
            p_ok = k_ok & (val[..., HAND0 + 5] & val[..., HAND0 + 17]).unsqueeze(-1)
            normal = _unit(torch.linalg.cross(pts[..., HAND0 + 5, :] - pts[..., HAND0, :], pts[..., HAND0 + 17, :] - pts[..., HAND0, :])) * p_ok
            feats.append((normal.unsqueeze(3) * dn).sum(-1, keepdim=True).abs())
        # Minimum-jerk extrapolation. A point-to-point reach follows x(t) = x0 + L s(tau), with
        # s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5. Distance covered, current speed and elapsed time
        # then fix tau, since u / (v t) = (10 - 15 tau + 6 tau^2) / (30 (1 - tau)^2), and with tau the
        # total length L of the reach. The predicted end point is compared with every candidate.
        tt = torch.arange(T, device=pts.device, dtype=pts.dtype).view(1, T, 1, 1)
        seen_t, _ = _first_valid(tt.expand(B, T, 2, 1).contiguous(), seen)
        elapsed = (tt - seen_t).clamp(min=0)
        prev2 = torch.cat([c[:, :1].expand(-1, 2, -1, -1), c[:, :-2]], 1)
        v2 = ((c - prev2) / 2).norm(dim=-1, keepdim=True)
        ratio = (un / (v2 * elapsed + 1e-6)).clamp(1 / 3 + 1e-4, 50.0)
        # invert g(tau) = (10 - 15 tau + 6 tau^2) / (30 (1 - tau)^2): (30 r - 6) tau^2 + (15 - 60 r) tau + (30 r - 10) = 0
        qa, qb, qc = 30 * ratio - 6, 15 - 60 * ratio, 30 * ratio - 10
        tau = ((-qb - (qb * qb - 4 * qa * qc).clamp(min=0).sqrt()) / (2 * qa)).clamp(0.02, 0.98)
        stau = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
        moving = (torch.tanh(un * 10.0) * (elapsed > 1)).detach()
        length = (un / stau.clamp(min=1e-3)).clamp(max=3.0)
        end = c0 + _unit(u) * length                                   # [B, T, 2, D]
        miss = (o - end.unsqueeze(3)).norm(dim=-1, keepdim=True)
        mg = moving.unsqueeze(3)
        feats += [miss.clamp(max=3.0) * mg, (d0n - length.unsqueeze(3)).clamp(-3, 3) * mg,
                  (tau * moving).unsqueeze(3).expand(B, T, 2, N, 1)]
    if "canon" in groups:
        # The trajectory so far, re-expressed for each candidate in a frame that points from the
        # hand's starting position to that candidate and is scaled by that distance. A reach looks
        # alike in this frame whatever its direction and length, so the model can ask "does this look
        # like the start of a reach to this candidate?". Lateral terms are signed by side so that a
        # mirrored left hand reads like a right hand.
        u = c - c0
        d0 = o - c0.unsqueeze(3)                                 # [B, T, 2, N, D]
        side_sign = torch.tensor([-1.0, 1.0], device=pts.device).view(1, 1, 2, 1, 1)
        prev = torch.cat([c[:, :1].expand(-1, 2, -1, -1), c[:, :-2]], 1)
        okv = (torch.cat([torch.zeros_like(seen[:, :2]), seen[:, :-2]], 1) & seen).unsqueeze(-1)
        v = ((c - prev) / 2 * speed_scale * okv).unsqueeze(3)    # [B, T, 2, 1, D]
        uu = u.unsqueeze(3)
        if D == 3:
            upv = up.view(B, 1, 1, 1, 3)
            d0h = d0 - (d0 * upv).sum(-1, keepdim=True) * upv
            Lh = d0h.norm(dim=-1, keepdim=True).clamp(min=0.03)
            ex = d0h / Lh
            ey = torch.linalg.cross(upv.expand_as(ex), ex)
            along, lat, hgt = (uu * ex).sum(-1, keepdim=True) / Lh, (uu * ey).sum(-1, keepdim=True) / Lh * side_sign, (uu * upv).sum(-1, keepdim=True)
            va, vl, vz = (v * ex).sum(-1, keepdim=True), (v * ey).sum(-1, keepdim=True) * side_sign, (v * upv).sum(-1, keepdim=True)
            over = ((c.unsqueeze(3) - o) * upv).sum(-1, keepdim=True)        # hand height relative to the candidate
            vh = (va.pow(2) + vl.pow(2)).sqrt()
            gate = torch.tanh(vh * 2.0)
            hgt = hgt.expand(B, T, 2, N, 1)
            feats += [along.clamp(-2, 3), lat.clamp(-3, 3), hgt * 5, hgt / Lh, over * 5, va, vl, vz.expand(B, T, 2, N, 1),
                      va / (vh + 1e-3) * gate, vl / (vh + 1e-3) * gate, Lh, (1 - along).clamp(-2, 3) * Lh * 3]
        else:
            L = d0.norm(dim=-1, keepdim=True).clamp(min=0.03)
            ex = d0 / L
            ey = torch.stack([-ex[..., 1], ex[..., 0]], -1)
            along, lat = (uu * ex).sum(-1, keepdim=True) / L, (uu * ey).sum(-1, keepdim=True) / L * side_sign
            va, vl = (v * ex).sum(-1, keepdim=True), (v * ey).sum(-1, keepdim=True) * side_sign
            vh = (va.pow(2) + vl.pow(2)).sqrt()
            gate = torch.tanh(vh * 2.0)
            feats += [along.clamp(-2, 3), lat.clamp(-3, 3), va, vl, va / (vh + 1e-3) * gate, vl / (vh + 1e-3) * gate, L,
                      (1 - along).clamp(-2, 3) * L * 3]
    if "rel" in groups:
        feats += [d, dist, dist.log1p(), osize.view(B, 1, 1, N, 3).expand(B, T, 2, N, 3)]
    if "shape" in groups:
        scale = (pts[..., HAND0 + 9, :] - pts[..., HAND0, :]).norm(dim=-1, keepdim=True)   # wrist to middle knuckle
        hand_rel = (pts[..., HAND0:, :] - pts[..., HAND0:HAND0 + 1, :]) / (scale.unsqueeze(-1) + 1e-6)
        hand_rel = (hand_rel * hv.unsqueeze(-1)).flatten(-2) * hand_ok.unsqueeze(-1)
        aperture = (pts[..., HAND0 + 4, :] - pts[..., HAND0 + 8, :]).norm(dim=-1, keepdim=True) / (scale + 1e-6)
        arm = torch.cat([(wrist - elbow), (elbow - shoulder) * val[..., SHO:SHO + 1]], -1) * arm_ok.unsqueeze(-1)
        sh = torch.cat([hand_rel.clamp(-5, 5), aperture.clamp(0, 5) * hand_ok.unsqueeze(-1), scale * 5 * hand_ok.unsqueeze(-1), arm], -1)
        feats.append(sh.unsqueeze(3).expand(B, T, 2, N, sh.shape[-1]))
    if "abs" in groups:
        a = torch.cat([c, wrist * val[..., WRI:WRI + 1], shoulder * val[..., SHO:SHO + 1]], -1)
        feats += [a.unsqueeze(3).expand(B, T, 2, N, a.shape[-1]), o.expand(B, T, 2, N, D)]
    if "scene" in groups:   # candidate geometry only, no person: the layout-only control
        feats = [o.expand(B, T, 2, N, D), osize.view(B, 1, 1, N, 3).expand(B, T, 2, N, 3)]
    x = torch.cat(feats, -1)
    if "scene" not in groups:
        x = x * seen.view(B, T, 2, 1, 1)      # a side that has not been seen yet contributes nothing
    return x * omask.view(B, 1, 1, N, 1)


# --------------------------------------------------------------------------- model
class StreamModel(nn.Module):
    """Causal scorer: per (side, candidate) features -> GRU over time -> candidate interaction -> score.

    sides = "concat": the two sides' features are concatenated per candidate (with a side-swap
    augmentation). sides = "pool": each side is processed with shared weights and the two sides'
    scores are combined with a log-sum-exp, so the model is symmetric in left and right by design.
    """

    def __init__(self, feat_dim: int, hidden: int = 128, sides: str = "pool", dropout: float = 0.2, layers: int = 1,
                 aux_side: bool = False, class_dim: int = 0, history: str = "gru", hist_k: int = 8):
        super().__init__()
        self.sides = sides
        self.history, self.hist_k = history, hist_k
        if history != "gru":   # a fixed number of frames instead of a recurrent state (see _static)
            self.squeeze = nn.Linear(hidden, 32)
            self.static = nn.Sequential(nn.Linear(32 * hist_k + 1, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
        self.cls = nn.Embedding(22, class_dim) if class_dim > 0 else None
        in_dim = feat_dim * (2 if sides == "concat" else 1) + class_dim
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        self.mix = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.gru2 = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.side_head = nn.Linear(hidden, 1) if aux_side else None

    def _static(self, h: torch.Tensor) -> torch.Tensor:
        """History from a fixed set of frames, h [M, T, H] -> [M, T, H].

        "start":  hist_k frames evenly spaced from the first frame to the current one
        "recent": the last hist_k frames (hist_k = 1: the current frame only)
        The time since the first frame is appended, which a recurrent model can count for itself.
        """
        M, T, _ = h.shape
        t = torch.arange(T, device=h.device)
        if self.history == "start":
            idx = (t.view(T, 1) * torch.linspace(0, 1, self.hist_k, device=h.device).view(1, -1)).round().long()
        else:
            idx = (t.view(T, 1) - torch.arange(self.hist_k - 1, -1, -1, device=h.device).view(1, -1)).clamp(min=0)
        z = self.squeeze(h)[:, idx].flatten(2)                       # [M, T, K * 32]
        return self.static(torch.cat([z, (t.float() / 30).view(1, T, 1).expand(M, T, 1)], -1))

    def forward(self, x: torch.Tensor, omask: torch.Tensor, ocls: torch.Tensor | None = None):
        """x [B, T, 2, N, F] -> logits [B, T, N] (padded candidates at -inf), side logits [B, T, 2] or None."""
        B, T, S, N, Fd = x.shape
        if self.sides == "concat":
            x = x.permute(0, 1, 3, 2, 4).reshape(B, T, 1, N, 2 * Fd)
            S = 1
        if self.cls is not None:   # what each candidate is, so that hand shape can be matched to it
            x = torch.cat([x, self.cls(ocls).view(B, 1, 1, N, -1).expand(B, T, S, N, -1)], -1)
        h = self.enc(x)                                              # [B, T, S, N, H]
        H = h.shape[-1]
        h = h.permute(0, 2, 3, 1, 4).reshape(B * S * N, T, H)
        h = self.gru(h)[0] if self.history == "gru" else self._static(h)
        h = h.reshape(B, S, N, T, H)
        m = omask.view(B, 1, N, 1, 1).float()
        mean = (h * m).sum(2, keepdim=True) / m.sum(2, keepdim=True).clamp(min=1)
        mx = h.masked_fill(m == 0, -1e4).max(2, keepdim=True).values
        h = h + self.mix(torch.cat([h, mean.expand_as(h), mx.expand_as(h)], -1))
        if self.history == "gru":
            h2, _ = self.gru2(h.reshape(B * S * N, T, H))
            h = h + h2.reshape(B, S, N, T, H)
        score = self.head(h).squeeze(-1)                             # [B, S, N, T]
        logits = torch.logsumexp(score, dim=1).permute(0, 2, 1)      # [B, T, N]
        logits = logits.masked_fill(~omask.view(B, 1, N), float("-inf"))
        side = None
        if self.side_head is not None and S == 2:
            pooled = (h * m).sum(2) / m.sum(2).clamp(min=1)          # [B, S, T, H]
            side = self.side_head(pooled).squeeze(-1).permute(0, 2, 1)  # [B, T, 2]
        return logits, side


# --------------------------------------------------------------------------- training
DEFAULTS = dict(groups=("dyn", "rel", "shape"), sides="pool", hidden=128, layers=1, dropout=0.2, epochs=40, batch=64,
                lr=2e-3, wd=1e-2, mirror=True, noise=0.006, jitter=0.0, early_weight=0.0, aux_side=0.0,
                fake_distractors=0.0, drop_distractors=0.0, bias_weight=0.0, sample_weight=False, label_smooth=0.0,
                frame_drop=0.0, class_dim=0, resample=0.0, resample_within="", resample_tries=1, resample_min=0.10, time_warp=0.0, start_crop=0, aux_end=0.0, strides=(), teacher_weight=0.5,
                history="gru", hist_k=8)


def to_device(ds: ReachSet, device: str) -> dict:
    t = lambda a: torch.from_numpy(a).to(device)
    return dict(pts=t(ds.pts), val=t(ds.val), obj=t(ds.obj), osize=t(ds.osize), omask=t(ds.omask), ocls=t(ds.ocls), up=t(ds.up), y=t(ds.y).long(),
                length=t(ds.length).long(), cut=t(ds.cut).long(), is_right=t(ds.is_right.astype(np.int64)))


def augment(b: dict, hp: dict, gen: torch.Generator) -> dict:
    pts, val, obj, osize, omask, y, ocls = b["pts"], b["val"], b["obj"], b["osize"], b["omask"], b["y"], b["ocls"]
    B, D, dev = len(pts), pts.shape[-1], pts.device
    side, up = b["is_right"], b["up"]
    if hp["noise"] > 0:
        pts = pts + torch.randn(pts.shape, generator=gen, device=dev) * hp["noise"]
    if hp["mirror"]:
        flip = torch.rand(B, generator=gen, device=dev) < 0.5
        sign = torch.ones(B, 1, 1, 1, D, device=dev)
        sign[flip, ..., 0] = -1
        pts = pts * sign
        pts = torch.where(flip.view(B, 1, 1, 1, 1), pts.flip(2), pts)
        val = torch.where(flip.view(B, 1, 1, 1), val.flip(2), val)
        obj = obj * sign.view(B, 1, D)
        up = up * sign.view(B, D)
        side = torch.where(flip, 1 - side, side)
    if hp["jitter"] > 0:    # random rotation / scale / shift of the whole scene: destroys absolute position cues
        ang = (torch.rand(B, generator=gen, device=dev) - 0.5) * 2 * hp["jitter"] * 3.1416
        sc = 1 + (torch.rand(B, generator=gen, device=dev) - 0.5) * 0.3
        R = torch.eye(D, device=dev).repeat(B, 1, 1)
        R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1] = ang.cos(), -ang.sin(), ang.sin(), ang.cos()
        R = R * sc.view(B, 1, 1)
        shift = (torch.rand(B, 1, D, generator=gen, device=dev) - 0.5) * 0.3
        pts = torch.einsum("btsjd,bed->btsje", pts, R) + shift.view(B, 1, 1, 1, D)
        obj = torch.einsum("bnd,bed->bne", obj, R) + shift
        osize = osize * sc.view(B, 1, 1)
    resampled = torch.zeros(B, dtype=torch.bool, device=dev)
    if hp["resample"] > 0 and "target_bank" in b:
        # Move every distractor of a sample to a position drawn from where targets sit. The reach
        # and its target are untouched, so the label stays valid, the model sees a new set of
        # alternatives each epoch, and in these samples position says nothing about which is the target.
        bank, bank_size = b["target_bank"], b["size_bank"]
        resampled = torch.rand(B, generator=gen, device=dev) < hp["resample"]
        is_t = torch.zeros_like(omask)
        is_t[torch.arange(B, device=dev), y] = True
        # A draw that lands on the target would make the label ambiguous, so it is rejected; with
        # resample_tries > 1 another position is drawn instead of leaving the distractor where it was.
        tpos = obj[torch.arange(B, device=dev), y].unsqueeze(1)
        todo = omask & ~is_t & resampled.unsqueeze(1)
        new_size = osize
        for _ in range(hp["resample_tries"]):
            if hp["resample_within"]:   # draw only from targets recorded in the same coordinate frame (bank is sorted by frame)
                pick = b["grp_start"].view(B, 1) + (torch.rand(omask.shape, generator=gen, device=dev) * b["grp_count"].view(B, 1)).long()
                pick = torch.minimum(pick, (b["grp_start"] + b["grp_count"] - 1).view(B, 1))
            else:
                pick = torch.randint(len(bank), omask.shape, generator=gen, device=dev)
            new = bank[pick] + torch.randn(omask.shape + (D,), generator=gen, device=dev) * 0.03
            if hp["mirror"]:
                new = new * sign.view(B, 1, D)
            if hp["jitter"] > 0:
                new = torch.einsum("bnd,bed->bne", new, R) + shift
            move = todo & ((new - tpos).norm(dim=-1) > hp["resample_min"] * (sc.view(B, 1) if hp["jitter"] > 0 else 1.0))
            obj = torch.where(move.unsqueeze(-1), new, obj)
            new_size = torch.where(move.unsqueeze(-1), bank_size[pick] * (sc.view(B, 1, 1) if hp["jitter"] > 0 else 1.0), new_size)
            todo = todo & ~move
        osize = new_size
    if hp["fake_distractors"] > 0 and "target_bank" in b:
        # Fill empty candidate slots with synthetic distractors drawn from where targets sit, so
        # that "being in the usual target spot" stops identifying the target.
        bank, bank_size, bank_cls = b["target_bank"], b["size_bank"], b["cls_bank"]
        add = (~omask) & (torch.rand(omask.shape, generator=gen, device=dev) < hp["fake_distractors"])
        if hp["resample"] > 0:
            add = add & resampled.unsqueeze(1)
        pick = torch.randint(len(bank), omask.shape, generator=gen, device=dev)
        new = bank[pick] + torch.randn(omask.shape + (D,), generator=gen, device=dev) * 0.03
        if hp["mirror"]:
            new = new * sign.view(B, 1, D)
        if hp["jitter"] > 0:
            new = torch.einsum("bnd,bed->bne", new, R) + shift
        far = (new.unsqueeze(2) - obj.unsqueeze(1)).norm(dim=-1).masked_fill(~omask.unsqueeze(1), 9).min(-1).values > 0.12
        add = add & far
        obj = torch.where(add.unsqueeze(-1), new, obj)
        osize = torch.where(add.unsqueeze(-1), bank_size[pick], osize)
        ocls = torch.where(add, bank_cls[pick], ocls)
        omask = omask | add
    if hp["drop_distractors"] > 0:
        drop = (torch.rand(omask.shape, generator=gen, device=dev) < hp["drop_distractors"]) & omask
        drop[torch.arange(B, device=dev), y] = False
        keep = omask & ~drop
        ok = keep.sum(1) >= 2
        omask = torch.where(ok.unsqueeze(1), keep, omask)
    length = b["length"]
    if hp["time_warp"] > 0 or hp["start_crop"] > 0:
        # Replay the reach faster or slower (linear interpolation in time) and/or start it a few
        # frames late. Reach completion stays defined relative to the new start and contact.
        T = pts.shape[1]
        rate = torch.exp((torch.rand(B, generator=gen, device=dev) - 0.5) * 2 * hp["time_warp"])
        crop = torch.randint(0, hp["start_crop"] + 1, (B,), generator=gen, device=dev) if hp["start_crop"] > 0 else torch.zeros(B, dtype=torch.long, device=dev)
        crop = torch.minimum(crop, (length - 8).clamp(min=0))
        new_len = ((length - crop).float() / rate).round().long().clamp(min=6, max=T)
        rate = (length - crop).float() / new_len.float()
        src = crop.view(B, 1).float() + torch.arange(T, device=dev).view(1, T) * rate.view(B, 1)
        src = torch.minimum(src, (length - 1).view(B, 1).float())
        lo = src.floor().long().clamp(max=T - 1)
        hi = (lo + 1).clamp(max=T - 1)
        hi = torch.minimum(hi, (length - 1).view(B, 1))
        w = (src - lo.float()).view(B, T, 1, 1, 1)
        g = lambda x, i: torch.gather(x, 1, i.view(B, T, *([1] * (x.dim() - 2))).expand(B, T, *x.shape[2:]))
        pts = g(pts, lo) * (1 - w) + g(pts, hi) * w
        val = g(val, lo) & g(val, hi)
        length = new_len
    if len(hp["strides"]) > 0:   # observe only every s-th frame (a lower camera frame rate), s drawn per sample
        choice = torch.tensor(hp["strides"], device=dev)[torch.randint(len(hp["strides"]), (B,), generator=gen, device=dev)]
        phase = (torch.rand(B, generator=gen, device=dev) * choice).long()
        keep = (torch.arange(val.shape[1], device=dev).view(1, -1) - phase.view(B, 1)) % choice.view(B, 1) == 0
        val = val & keep.view(B, -1, 1, 1)
    if hp["frame_drop"] > 0:   # hide random frames of the pose stream so the model copes with gaps
        hide = torch.rand(val.shape[:2], generator=gen, device=dev) < hp["frame_drop"]
        val = val & ~hide.view(B, -1, 1, 1)
    return dict(pts=pts, val=val, obj=obj, osize=osize, omask=omask, ocls=ocls, up=up, y=y, length=length, is_right=side, resampled=resampled)


def frame_mask(length: torch.Tensor, T: int) -> torch.Tensor:
    return torch.arange(T, device=length.device).unsqueeze(0) < length.unsqueeze(1)


def train_model(train: ReachSet, hp: dict, seed: int = 0, device: str = "cuda", bias: np.ndarray | None = None,
                weights: np.ndarray | None = None, teacher: np.ndarray | None = None) -> StreamModel:
    """bias [M, 5]: log-probabilities of a layout-only model, added to the logits during training only.
    weights [M]: per-sample loss weights. teacher [M, T, 5]: soft targets to imitate (distillation)."""
    hp = {**DEFAULTS, **hp}
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    data = to_device(train, device)
    y_all = data["y"]
    order = torch.arange(train.M, device=device)
    if hp["resample_within"]:   # "camera": same camera; "session": same camera and subject (one calibration session)
        names = [m["serial"] if hp["resample_within"] == "camera" else f"{m['serial']}/{m['subject']}" for m in train.meta]
        _, gid = np.unique(names, return_inverse=True)
        o = np.argsort(gid, kind="stable")
        start = np.searchsorted(gid[o], np.arange(gid.max() + 1))
        count = np.bincount(gid)
        order = torch.from_numpy(o).to(device)
        data["grp_start"], data["grp_count"] = torch.from_numpy(start[gid]).to(device), torch.from_numpy(count[gid]).to(device)
    data["target_bank"] = data["obj"][order, y_all[order]]
    data["size_bank"] = data["osize"][order, y_all[order]]
    data["cls_bank"] = data["ocls"][order, y_all[order]]
    bias_t = torch.from_numpy(bias).float().to(device) if bias is not None else None
    w_t = torch.from_numpy(weights).float().to(device) if weights is not None else None
    teach_t = torch.from_numpy(teacher).float().to(device) if teacher is not None else None
    with torch.no_grad():
        probe = featurize(data["pts"][:2], data["val"][:2], data["obj"][:2], data["osize"][:2], data["omask"][:2], tuple(hp["groups"]), data["up"][:2])
    model = StreamModel(probe.shape[-1], hp["hidden"], hp["sides"], hp["dropout"], hp["layers"], hp["aux_side"] > 0,
                        hp["class_dim"], hp["history"], hp["hist_k"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    steps = hp["epochs"] * ((train.M + hp["batch"] - 1) // hp["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.15)
    T = train.T
    for _ in range(hp["epochs"]):
        perm = torch.randperm(train.M, generator=gen, device=device)
        model.train()
        for i in range(0, train.M, hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            b = {k: (v[idx] if not k.endswith("_bank") else v) for k, v in data.items()}
            fake_ok = teach_t is None and (bias_t is None or hp["resample"] > 0)
            if teach_t is not None:
                hp = {**hp, "mirror": False, "time_warp": 0.0, "start_crop": 0}   # keep frames and candidates aligned with the teacher
            b = augment(b, hp if fake_ok else {**hp, "fake_distractors": 0.0, "drop_distractors": 0.0, "resample": 0.0}, gen)
            x = featurize(b["pts"], b["val"], b["obj"], b["osize"], b["omask"], tuple(hp["groups"]), b["up"])
            logits, side = model(x, b["omask"], b["ocls"])
            fm = frame_mask(b["length"], T).float()
            raw_logits = logits
            if bias_t is not None and hp["bias_weight"] > 0:
                keep = (~b["resampled"]).float().view(-1, 1, 1)   # the layout model only speaks for real layouts
                real = b["omask"] & data["omask"][idx]
                logits = logits + hp["bias_weight"] * keep * bias_t[idx].unsqueeze(1).masked_fill(~real.unsqueeze(1), 0)
            tgt = b["y"].unsqueeze(1).expand(-1, T)
            loss_t = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none",
                                     label_smoothing=hp["label_smooth"]).view(-1, T)
            if teach_t is not None:   # imitate a better-informed teacher; the layout term only enters the label loss
                logp = F.log_softmax(raw_logits, -1).masked_fill(~b["omask"].unsqueeze(1), 0)
                tw = hp["teacher_weight"]
                loss_t = (1 - tw) * loss_t - tw * (teach_t[idx] * logp).sum(-1)
            wt = fm
            if hp["early_weight"] > 0:   # emphasise the early part of the reach
                rel = torch.arange(T, device=device).unsqueeze(0) / b["length"].unsqueeze(1).clamp(min=1)
                wt = fm * (1 + hp["early_weight"] * (1 - rel).clamp(min=0))
            if w_t is not None:
                wt = wt * w_t[idx].unsqueeze(1)
            loss = (loss_t * wt).sum() / wt.sum().clamp(min=1)
            if side is not None:
                st = b["is_right"].unsqueeze(1).expand(-1, T)
                ls = F.cross_entropy(side.reshape(-1, 2), st.reshape(-1), reduction="none").view(-1, T)
                loss = loss + hp["aux_side"] * (ls * fm).sum() / fm.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.hp = hp
    return model


@torch.no_grad()
def predict(model: StreamModel, ds: ReachSet, device: str = "cuda", tta: bool = False, stride: int = 1) -> np.ndarray:
    """Class probabilities at every frame [M, T, 5]. stride > 1 shows the model only every stride-th frame."""
    model.eval()
    data = to_device(ds, device)
    if stride > 1:
        keep = torch.arange(data["val"].shape[1], device=device) % stride == 0
        data["val"] = data["val"] & keep.view(1, -1, 1, 1)
    out = []
    for i in range(0, ds.M, 256):
        sl = slice(i, i + 256)
        x = featurize(data["pts"][sl], data["val"][sl], data["obj"][sl], data["osize"][sl], data["omask"][sl], tuple(model.hp["groups"]), data["up"][sl])
        p = F.softmax(model(x, data["omask"][sl], data["ocls"][sl])[0], -1)
        if tta:   # average with the left-right mirrored input
            D = data["pts"].shape[-1]
            sign = torch.ones(D, device=device); sign[0] = -1
            xm = featurize((data["pts"][sl] * sign).flip(2), data["val"][sl].flip(2), data["obj"][sl] * sign, data["osize"][sl],
                           data["omask"][sl], tuple(model.hp["groups"]), data["up"][sl] * sign)
            p = 0.5 * (p + F.softmax(model(xm, data["omask"][sl], data["ocls"][sl])[0], -1))
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def correct_at_progress(prob: np.ndarray, ds: ReachSet) -> np.ndarray:
    """[M, 9] credit for the target being the top candidate at each reach completion.

    Exact ties (a model with nothing to go on scores every candidate the same) share the credit,
    so an uninformed prediction earns 1/N, not whatever the candidate order happens to give.
    """
    idx = np.arange(ds.M)
    out = []
    for j in range(len(PROGRESS)):
        p = prob[idx, ds.cut[:, j]]
        top = p >= p.max(-1, keepdims=True) - 1e-6
        out.append(top[idx, ds.y] / top.sum(-1))
    return np.stack(out, 1)
