"""A learned, causal hand refiner: estimated 2D keypoints in, cleaner 2D and metric 3D hand joints out.

The whole-body estimator works frame by frame, so its hand keypoints jitter by a few pixels,
which is as large as the hand's real displacement early in a reach. The dataset's hand
annotation is smooth and metric but only exists once the hand is inside the capture volume, and
would not exist at all in a deployed system. This module trains a small recurrent network to map
one camera's estimated arm and hand keypoints (current and past frames only) to the annotated
hand, on training subjects, wherever the annotation exists. At test time it needs nothing but
the estimator's output, and it runs on every frame, including those before the annotation starts.

Output per frame: 21 hand joints in the image (refined) and their depth, back-projected with the
camera intrinsics to camera-frame 3D. Left hands are mirrored so one network serves both hands.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import dexycb
from pathlib import Path

from .stream import (HAND0, NPTS, ReachSet, _box_size, _meta, clean_identity, extrinsics, fit_up, sample_key,
                     triangulate_pair, wb_points)

W, H = dexycb.IMG_W, dexycb.IMG_H


def _norm(p: np.ndarray) -> np.ndarray:
    return (p - np.array([W / 2, H / 2], np.float32)) / (W / 2)


class Refiner(nn.Module):
    def __init__(self, hidden: int = 192):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(NPTS * 3 + 4, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out2d = nn.Linear(hidden, 42)
        self.outz = nn.Linear(hidden, 22)     # log depth of the wrist joint + 21 relative depths

    def forward(self, kp: torch.Tensor, val: torch.Tensor, intr: torch.Tensor):
        """kp [B, T, 24, 2] normalised, val [B, T, 24], intr [B, 4] (fx, fy, cx, cy in pixels).

        Returns refined 2D [B, T, 21, 2] (normalised) and camera-frame 3D [B, T, 21, 3] (metres).
        """
        B, T = kp.shape[:2]
        x = torch.cat([(kp * val.unsqueeze(-1)).flatten(2), val.float(), (intr / 600.0).view(B, 1, 4).expand(B, T, 4)], -1)
        h, _ = self.gru(self.inp(x))
        j2 = kp[:, :, HAND0:] + self.out2d(h).view(B, T, 21, 2) * 0.1
        z = self.outz(h)
        depth = torch.exp(z[..., :1]) * 0.8
        zj = depth + torch.cat([torch.zeros_like(z[..., :1]), z[..., 2:] * 0.05], -1)       # [B, T, 21]
        px = j2 * (W / 2) + torch.tensor([W / 2, H / 2], device=kp.device)
        X = (px[..., 0] - intr[:, 2].view(B, 1, 1)) / intr[:, 0].view(B, 1, 1) * zj
        Y = (px[..., 1] - intr[:, 3].view(B, 1, 1)) / intr[:, 1].view(B, 1, 1) * zj
        return j2, torch.stack([X, Y, zj], -1)


def side_arrays(rec: dict):
    """Per side: estimator keypoints [T, 24, 2] (pixels, left side mirrored), validity, mirrored intrinsics."""
    p, v = wb_points(rec)
    v = clean_identity(p, v)
    out = []
    for side in (0, 1):
        ps, intr = p[:, side].copy(), np.asarray(rec["intrinsics"], np.float32).copy()
        if side == 0:
            ps[..., 0] = W - 1 - ps[..., 0]
            intr[2] = W - 1 - intr[2]
        out.append((ps, v[:, side], intr))
    return out


def triangulated_targets(recs: list[dict], cfg: dict) -> dict:
    """Hand joints triangulated from the two cameras, expressed in each camera's own frame.

    {sample key: (xyz [T, 2, 21, 3], valid [T, 2, 21])}. Used only as training targets for the
    single-camera lifter: they exist on every frame both cameras see the hand, including the
    early frames the dataset does not annotate.
    """
    from collections import defaultdict
    groups = defaultdict(dict)
    for r in recs:
        groups[(r["subject"], r["sequence"])][r["serial"]] = r
    serials = [str(x) for x in cfg["data"]["serials"]]
    out = {}
    for (subject, sequence), g in groups.items():
        if any(x not in g for x in serials):
            continue
        a, b = g[serials[0]], g[serials[1]]
        b2 = {**b, "contact": a["contact"], "start": a["start"]}
        E = extrinsics(cfg["data"]["root"], dexycb.load_meta(Path(cfg["data"]["root"]) / subject / sequence)["extrinsics"])
        pa, va = wb_points(a)
        pb, vb = wb_points(b2)
        va, vb = clean_identity(pa, va), clean_identity(pb, vb)
        p3, v3 = triangulate_pair(pa, va, pb, vb, E[a["serial"]], E[b["serial"]], a["intrinsics"], b["intrinsics"])
        for r in (a, b):
            Er = E[r["serial"]]
            cam = (p3[:, :, HAND0:] - Er[:, 3]) @ Er[:, :3]            # world -> this camera
            out[sample_key(r)] = (cam.astype(np.float32), v3[:, :, HAND0:])
    return out


def training_tensors(recs: list[dict], tri: dict | None = None):
    """One sequence per (recording, side) with its targets.

    2D targets: the dataset annotation (reaching side, where it exists). 3D targets per joint: the
    annotation where it exists, otherwise the two-camera triangulation if `tri` is given.
    """
    T = max(r["contact"] - r["start"] for r in recs)
    sides = (0, 1) if tri is not None else (None,)
    n = len(recs) * len(sides)
    kp, val = np.zeros((n, T, NPTS, 2), np.float32), np.zeros((n, T, NPTS), bool)
    t2, t3 = np.zeros((n, T, 21, 2), np.float32), np.zeros((n, T, 21, 3), np.float32)
    ok2, ok3 = np.zeros((n, T), bool), np.zeros((n, T, 21), bool)
    intr = np.zeros((n, 4), np.float32)
    i = 0
    for r in recs:
        reach = int(r["is_right"])
        arrays = side_arrays(r)
        s, c = r["start"], r["contact"]
        L = c - s
        for side in sides:
            side = reach if side is None else side
            ps, vs, k = arrays[side]
            kp[i, :L], val[i, :L], intr[i] = _norm(ps), vs, k
            seen = vs[:, HAND0:].sum(-1) >= 8
            if tri is not None and sample_key(r) in tri:
                xyz, v = tri[sample_key(r)]
                n_ = min(L, len(xyz))
                tx = xyz[:n_, side].copy()
                if side == 0:
                    tx[..., 0] *= -1
                m = v[:n_, side] & seen[:n_, None]
                t3[i, :n_][m], ok3[i, :n_] = tx[m], m
            if side == reach:
                j2, j3 = r["joint_2d"][s:c].copy(), r["joint_3d"][s:c].copy()
                if side == 0:
                    j2[..., 0] = W - 1 - j2[..., 0]
                    j3[..., 0] *= -1
                good = r["hand_valid"][s:c] & seen
                t2[i, :L][good], ok2[i, :L] = _norm(j2[good]), good
                t3[i, :L][good], ok3[i, :L][good] = j3[good], True
            i += 1
    return kp, val, intr, t2, t3, ok2, ok3


def train_refiner(recs: list[dict], epochs: int = 60, seed: int = 0, device: str = "cuda", noise: float = 0.004,
                  tri: dict | None = None) -> Refiner:
    torch.manual_seed(seed)
    kp, val, intr, t2, t3, ok2, ok3 = (torch.from_numpy(a).to(device) for a in training_tensors(recs, tri))
    model = Refiner().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    steps = epochs * ((len(kp) + 63) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
    for _ in range(epochs):
        perm = torch.randperm(len(kp), device=device)
        model.train()
        for i in range(0, len(kp), 64):
            idx = perm[i:i + 64]
            x = kp[idx] + torch.randn_like(kp[idx]) * noise
            j2, j3 = model(x, val[idx], intr[idx])
            m2 = ok2[idx].view(-1, kp.shape[1], 1, 1).float()
            m3 = ok3[idx].unsqueeze(-1).float()
            loss = ((j2 - t2[idx]).abs() * m2).sum() / (m2.sum().clamp(min=1) * 21) * 10 + ((j3 - t3[idx]).abs() * m3).sum() / m3.sum().clamp(min=1) * 10
            # steadiness: the change between consecutive frames should match the target's change
            mm = (ok3[idx][:, 1:] & ok3[idx][:, :-1]).unsqueeze(-1).float()
            dv = (j3[:, 1:] - j3[:, :-1]) - (t3[idx][:, 1:] - t3[idx][:, :-1])
            loss = loss + (dv.abs() * mm).sum() / mm.sum().clamp(min=1) * 30
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    return model.eval()


@torch.no_grad()
def apply_refiner(model: Refiner, rec: dict, device: str = "cuda"):
    """Refined hands for both sides of one recording.

    Returns pts2 [T, 2, 24, 2] pixels, pts3 [T, 2, 24, 3] metres (camera frame), val [T, 2, 24];
    only the hand joints (and the wrist slot) are filled.
    """
    s, c = rec["start"], rec["contact"]
    L = c - s
    pts2, pts3, val = np.zeros((L, 2, NPTS, 2), np.float32), np.zeros((L, 2, NPTS, 3), np.float32), np.zeros((L, 2, NPTS), bool)
    for side, (ps, vs, k) in enumerate(side_arrays(rec)):
        j2, j3 = model(torch.from_numpy(_norm(ps)).to(device)[None], torch.from_numpy(vs).to(device)[None], torch.from_numpy(k).to(device)[None])
        j2 = j2[0].cpu().numpy() * (W / 2) + np.array([W / 2, H / 2], np.float32)
        j3 = j3[0].cpu().numpy()
        if side == 0:
            j2[..., 0] = W - 1 - j2[..., 0]
            j3[..., 0] *= -1
        good = vs[:, HAND0:].sum(-1) >= 8
        pts2[:, side, HAND0:], pts3[:, side, HAND0:] = j2, j3
        pts2[:, side, 2], pts3[:, side, 2] = j2[:, 0], j3[:, 0]
        val[:, side, HAND0:] = good[:, None]
        val[:, side, 2] = good
    return pts2, pts3, val


def build_refined(recs: list[dict], folds=((1, 5), (2, 6), (3, 7), (4, 10)), test_subjects=(8, 9), seed: int = 0, device: str = "cuda",
                  tri: dict | None = None):
    """Refine every recording with a network that never saw that recording's subject.

    Training subjects are refined out-of-fold (four refiners); test subjects by a refiner trained
    on all training subjects. Returns (2D ReachSet, 3D camera-frame ReachSet, error report).
    """
    subj = np.array([r["subject_index"] + 1 for r in recs])
    split_ok = np.array([_meta(r)["split"] in ("train", "val") for r in recs])       # test_seen recordings never train anything
    out = [None] * len(recs)
    groups = [(held, [i for i in range(len(recs)) if subj[i] in held]) for held in folds]
    groups.append((test_subjects, [i for i in range(len(recs)) if subj[i] in test_subjects]))
    for held, idx in groups:
        train = [recs[i] for i in range(len(recs)) if subj[i] not in held and subj[i] not in test_subjects and split_ok[i]]
        model = train_refiner(train, seed=seed, device=device, tri=tri)
        for i in idx:
            out[i] = apply_refiner(model, recs[i], device)
    P2, P3, V, O2, O3, S, Y, M, C = [], [], [], [], [], [], [], [], []
    err = {"raw2d": [], "ref2d": [], "ref3d": [], "raw_step": [], "ref_step": []}
    for r, (p2, p3, v) in zip(recs, out):
        s, c = r["start"], r["contact"]
        P2.append(_norm(p2)); P3.append(p3); V.append(v)
        O2.append(_norm(r["obj_center_2d"][s])); O3.append(r["obj_center_3d"][s]); S.append(_box_size(r))
        Y.append(r["target"]); M.append(_meta(r)); C.append(np.asarray(r["ycb_ids"]))
        side = int(r["is_right"])
        good = r["hand_valid"][s:c] & v[:, side, HAND0]
        if good.sum() >= 2 and _meta(r)["split"] != "test":
            raw, _ = wb_points(r)
            g2, g3 = r["joint_2d"][s:c], r["joint_3d"][s:c]
            centre = lambda a: a.mean(1)
            err["raw2d"] += np.linalg.norm(centre(raw[good, side, HAND0:]) - centre(g2[good]), axis=1).tolist()
            err["ref2d"] += np.linalg.norm(centre(p2[good, side, HAND0:]) - centre(g2[good]), axis=1).tolist()
            err["ref3d"] += np.linalg.norm(centre(p3[good, side, HAND0:]) - centre(g3[good]), axis=1).tolist()
            pair = good[1:] & good[:-1]
            if pair.any():
                dg = np.diff(centre(g2), axis=0)[pair]
                err["raw_step"] += np.linalg.norm(np.diff(centre(raw[:, side, HAND0:]), axis=0)[pair] - dg, axis=1).tolist()
                err["ref_step"] += np.linalg.norm(np.diff(centre(p2[:, side, HAND0:]), axis=0)[pair] - dg, axis=1).tolist()
    ds2, ds3 = ReachSet(P2, V, O2, S, Y, M, C), ReachSet(P3, V, O3, S, Y, M, C)
    fit_up(ds3, np.array([f"{m['serial']}/{r['subject']}" for m, r in zip(M, recs)]), np.zeros((ds3.M, 3)))
    report = {k: (float(np.median(v)), float(np.percentile(v, 90))) for k, v in err.items()}
    return ds2, ds3, report
