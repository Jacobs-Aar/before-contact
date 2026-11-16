import copy

import numpy as np
import torch

from before_contact import baselines, dexycb
from before_contact.config import with_overrides
from before_contact.data import (ReachDataset, arm_features, attach_pose, box_features, collate, contact_frame,
                                 cutoff_frame, hand_features, mirror_record, reach_start, sample_frames,
                                 usable_records)
from before_contact.engine import load_splits, run_baselines, train_one
from before_contact.models import build_model
from before_contact.preprocess import first_sustained, load_records

from conftest import CONTACT, HAND_APPEARS, SERIAL


def _records(cfg):
    records = load_records(cfg["data"]["processed_dir"], [SERIAL])
    return usable_records(attach_pose(records, cfg["data"]["pose_dir"]), cfg)


def test_first_sustained():
    assert first_sustained(np.array([0, 1, 0, 1, 1, 1], bool), 2) == 3
    assert first_sustained(np.array([0, 1, 0], bool), 2) == -1


def test_contact_frame_is_recovered(workspace):
    for rec in _records(workspace):
        assert abs(rec["contact"] - CONTACT) <= 1
    for rec in load_records(workspace["data"]["processed_dir"], [SERIAL]):  # unfrozen annotations
        motion = contact_frame(rec, {**workspace["contact"], "method": "motion"})
        assert CONTACT <= motion <= CONTACT + 3  # the object can only move after it is touched


def test_reach_start_modes(workspace):
    rec = _records(workspace)[0]
    c = rec["contact"]
    assert reach_start(rec, {**workspace["reach"], "start": "recording"}, c) == 0
    assert reach_start(rec, {**workspace["reach"], "start": "hand"}, c) == HAND_APPEARS
    assert abs(reach_start(rec, {**workspace["reach"], "start": "motion"}, c) - (HAND_APPEARS - 2)) <= 2


def test_cutoff_and_sampling():
    assert cutoff_frame(0, 30, 0.5) == 15
    assert cutoff_frame(4, 24, 0.25) == 9
    assert cutoff_frame(0, 30, 1.0) == 29  # never the contact frame itself
    assert sample_frames(0, 15, 1).tolist() == [15]
    for k in (2, 4, 8, 16):
        f = sample_frames(3, 18, k)
        assert len(f) == k and f[0] == 3 and f[-1] == 18 and np.all(np.diff(f) >= 0)
    assert sample_frames(0, 15, 16).tolist() == list(range(16))
    assert len(sample_frames(0, 3, 8)) == 8  # short observation: frames repeat


def test_no_information_after_cutoff(workspace):
    """Corrupting every frame after the cutoff must not change any model input or baseline output."""
    for rec in _records(workspace)[:5]:
        t_end = cutoff_frame(rec["start"], rec["contact"], 0.6)
        frames = sample_frames(rec["start"], t_end, 8)
        bad = copy.deepcopy(rec)
        for key in ("joint_2d", "joint_3d", "obj_center_2d", "obj_center_3d", "obj_box", "obj_dist", "arm"):
            bad[key][t_end + 1:] = 1e3
        bad["hand_valid"][t_end + 1:] = False
        bad["arm_valid"][t_end + 1:] = False
        for dim in (2, 3):
            np.testing.assert_array_equal(hand_features(rec, frames, t_end, dim), hand_features(bad, frames, t_end, dim))
        np.testing.assert_array_equal(arm_features(rec, frames, t_end), arm_features(bad, frames, t_end))
        np.testing.assert_array_equal(box_features(rec, frames, t_end), box_features(bad, frames, t_end))
        for kind in baselines.BASELINES:
            np.testing.assert_array_equal(baselines.predict(rec, frames, kind), baselines.predict(bad, frames, kind))


def test_object_geometry_is_frozen(workspace):
    """Per-frame object annotations must not reach the model (the target's drifts before contact)."""
    for rec in _records(workspace):
        for key in ("obj_center_2d", "obj_center_3d", "obj_box"):
            assert np.all(rec[key] == rec[key][0])


def test_dataset_never_reaches_contact(workspace):
    splits = load_splits(workspace)
    ds = ReachDataset(splits["train"], workspace, progress=None, mirror=True, augment=True)
    for _ in range(5):
        for rec in ds.records:
            assert rec["start"] <= ds.cutoff(rec) < rec["contact"]
    assert ReachDataset(splits["train"], workspace, progress=1.0).cutoff(ds.records[0]) == ds.records[0]["contact"] - 1


def test_mirror_is_consistent(workspace):
    rec = _records(workspace)[0]
    flipped = mirror_record(rec)
    W = dexycb.IMG_W - 1
    t = rec["contact"] - 2
    # every 2D quantity is reflected about the same vertical axis
    np.testing.assert_allclose(flipped["joint_2d"][t, :, 0], W - rec["joint_2d"][t, :, 0])
    np.testing.assert_allclose(flipped["obj_center_2d"][t, :, 0], W - rec["obj_center_2d"][t, :, 0])
    np.testing.assert_allclose(flipped["joint_2d"][t, :, 1], rec["joint_2d"][t, :, 1])
    box, fbox = rec["obj_box"][t], flipped["obj_box"][t]
    assert np.all(fbox[:, 0] < fbox[:, 2])
    np.testing.assert_allclose((fbox[:, 0] + fbox[:, 2]) / 2, W - (box[:, 0] + box[:, 2]) / 2, atol=1e-3)
    np.testing.assert_allclose(fbox[:, 2] - fbox[:, 0], box[:, 2] - box[:, 0], atol=1e-3)
    # arms trade sides: the mirrored left wrist is the reflected right wrist
    np.testing.assert_allclose(flipped["arm"][t, 4, 0], W - rec["arm"][t, 5, 0])
    np.testing.assert_allclose(flipped["arm"][t, 4, 1:], rec["arm"][t, 5, 1:])
    assert flipped["is_right"] != rec["is_right"] and flipped["target"] == rec["target"]
    # hand-to-object geometry is unchanged, so distances and every baseline agree
    frames = sample_frames(rec["start"], t, 4)
    a, b = hand_features(rec, frames, t, 2), hand_features(flipped, frames, t, 2)
    np.testing.assert_allclose(a[..., -6:], b[..., -6:], atol=1e-5)  # distances, size, time, flag
    for kind in baselines.BASELINES:
        np.testing.assert_array_equal(baselines.predict(rec, frames, kind), baselines.predict(flipped, frames, kind))
    # mirroring twice gives the original back
    twice = mirror_record(flipped)
    for key in ("joint_2d", "joint_3d", "obj_center_2d", "obj_center_3d", "obj_box", "arm"):
        np.testing.assert_allclose(twice[key], rec[key], atol=1e-4)
    # frames without a hand annotation keep their -1 sentinel
    assert np.all(flipped["joint_2d"][~rec["hand_valid"]] == -1)


def test_model_ignores_padding_and_candidate_order(workspace):
    cfg = with_overrides(workspace, **{"model.modality": "arm+hand"})
    splits = load_splits(cfg)
    ds = ReachDataset(splits["train"], cfg, progress=0.5)
    for temporal in ("gru", "transformer", "mean"):
        model = build_model(with_overrides(cfg, **{"model.temporal": temporal})).eval()
        single = model(collate([ds[0]]))[0]
        batched = model(collate([ds[i] for i in range(len(ds))]))[0]
        n = len(single)
        torch.testing.assert_close(single, batched[:n], atol=1e-4, rtol=1e-4)
        assert torch.isinf(batched[n:]).all()
        item = ds[0]
        perm = torch.randperm(n)
        shuffled = model(collate([{**item, "arm": item["arm"][:, perm], "hand": item["hand"][:, perm]}]))[0]
        torch.testing.assert_close(single[perm], shuffled, atol=1e-4, rtol=1e-4)


def test_baselines_and_training_beat_chance(workspace):
    cfg = with_overrides(workspace, **{"train.epochs": 30, "model.modality": "arm+hand", "sweep.num_frames": [4]})
    splits = load_splits(cfg)
    rows = {r["name"]: r["acc"] for r in run_baselines(cfg, splits) if r["split"] == "test"}
    assert rows["nearest_hand_3d"][-1] > rows["chance"][-1]
    assert rows["heading_arm"][-1] > rows["chance"][-1]
    metrics = train_one(cfg, splits, verbose=False)
    assert len(metrics["test"]["acc"]) == len(cfg["eval"]["progress"])
    assert metrics["test"]["acc"][-1] > metrics["test"]["chance"]


def test_stream_features_and_model_are_causal():
    """A prediction at frame t must not change when later frames are altered."""
    import torch
    from before_contact import stream
    g = torch.Generator().manual_seed(0)
    B, T, N = 4, 20, 4
    for D in (2, 3):
        pts = torch.randn(B, T, 2, stream.NPTS, D, generator=g) * 0.3
        val = torch.rand(B, T, 2, stream.NPTS, generator=g) > 0.3
        val[:, :6, 0] = False                  # one side appears late
        val[0, :, 1] = False
        obj, osize = torch.randn(B, N, D, generator=g) * 0.3, torch.rand(B, N, 3, generator=g)
        omask = torch.ones(B, N, dtype=torch.bool)
        omask[1, 3] = False
        groups = ("dyn", "canon", "rel", "shape", "abs")
        up = torch.nn.functional.normalize(torch.randn(B, D, generator=g), dim=-1)
        x = stream.featurize(pts, val, obj, osize, omask, groups, up)
        model = stream.StreamModel(x.shape[-1], hidden=16, sides="pool", aux_side=True).eval()
        cut = 9
        pts2, val2 = pts.clone(), val.clone()
        pts2[:, cut + 1:] = torch.randn(B, T - cut - 1, 2, stream.NPTS, D, generator=g)
        val2[:, cut + 1:] = ~val[:, cut + 1:]
        x2 = stream.featurize(pts2, val2, obj, osize, omask, groups, up)
        assert torch.isfinite(x).all()
        assert torch.allclose(x[:, :cut + 1], x2[:, :cut + 1], atol=1e-6)
        for sides in ("pool", "concat"):
            model = stream.StreamModel(x.shape[-1], hidden=16, sides=sides).eval()
            with torch.no_grad():
                a, b = model(x, omask)[0], model(x2, omask)[0]
            assert torch.allclose(a[:, :cut + 1], b[:, :cut + 1], atol=1e-5)
            assert torch.isinf(a[1, :, 3]).all()
        for history, k in (("start", 8), ("recent", 8), ("recent", 1)):     # fixed-frame variants
            model = stream.StreamModel(x.shape[-1], hidden=16, history=history, hist_k=k).eval()
            with torch.no_grad():
                a, b = model(x, omask)[0], model(x2, omask)[0]
            assert torch.allclose(a[:, :cut + 1], b[:, :cut + 1], atol=1e-5)


def test_triangulation_recovers_points_and_pairing():
    """Two synthetic cameras: triangulation returns the 3D points and fixes a left/right swap in one view."""
    import numpy as np
    from before_contact import stream
    rng = np.random.default_rng(0)
    intr = np.array([600.0, 600.0, 320.0, 240.0])

    def look(cam_pos):   # camera-to-world [R | t] for a camera at cam_pos looking at the origin
        z = -cam_pos / np.linalg.norm(cam_pos)
        x = np.cross([0.0, 0.0, 1.0], z); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        return np.concatenate([np.stack([x, y, z], 1), cam_pos[:, None]], 1)

    Ea, Eb = look(np.array([1.0, 0.3, 0.8])), look(np.array([-0.2, 1.1, 0.9]))
    pts = rng.normal(0, 0.15, (5, 2, stream.NPTS, 3))

    def project(E, p):
        cam = (p - E[:, 3]) @ E[:, :3]
        return np.stack([cam[..., 0] / cam[..., 2] * intr[0] + intr[2], cam[..., 1] / cam[..., 2] * intr[1] + intr[3]], -1)

    pa, pb = project(Ea, pts), project(Eb, pts)[:, ::-1]          # camera B has left and right swapped
    val = np.ones(pts.shape[:-1], bool)
    out, ok = stream.triangulate_pair(pa, val, pb, val, Ea, Eb, intr, intr)
    assert ok.all() and np.abs(out - pts).max() < 1e-4
    # a hand that jumps to the other slot for one frame is put back
    seq = np.tile(pts[:1], (6, 1, 1, 1))
    seq[3] = seq[3, ::-1]
    fixed, _ = stream.stabilise_slots(seq, np.ones(seq.shape[:-1], bool), reach=0.1)
    assert np.allclose(fixed[3], pts[0])
