import copy

import numpy as np
import torch

from before_contact import baselines
from before_contact.config import with_overrides
from before_contact.data import (ReachDataset, box_features, collate, contact_frame, horizon_frames, kp_features,
                                 sample_frames)
from before_contact.engine import load_splits, run_baselines, train_one
from before_contact.models import build_model
from before_contact.preprocess import first_sustained, load_records

from conftest import CONTACT, SERIAL


def _records(cfg):
    return load_records(cfg["data"]["processed_dir"], [SERIAL])


def test_first_sustained():
    assert first_sustained(np.array([0, 1, 0, 1, 1, 1], bool), 2) == 3
    assert first_sustained(np.array([0, 1, 0], bool), 2) == -1


def test_contact_frame_is_recovered(workspace):
    for rec in _records(workspace):
        assert abs(contact_frame(rec, workspace["contact"]) - CONTACT) <= 1
        motion = contact_frame(rec, {**workspace["contact"], "method": "motion"})
        assert CONTACT <= motion <= CONTACT + 3  # the object can only move after it is touched


def test_sample_frames():
    assert sample_frames(20, 32, 1).tolist() == [20]
    for k in (4, 8, 16, 32):
        f = sample_frames(40, 32, k)
        assert len(f) == k and f[-1] == 40 and f[0] == 9 and np.all(np.diff(f) > 0)
    assert sample_frames(40, 32, 32).tolist() == list(range(9, 41))
    assert sample_frames(5, 32, 4)[0] < 0  # before the recording starts -> flagged, not wrapped


def test_horizon_frames():
    assert [horizon_frames(h) for h in (100, 200, 400)] == [3, 6, 12]


def test_no_information_after_cutoff(workspace):
    """Corrupting every frame after the cutoff must not change any model input or baseline output."""
    cfg = workspace
    for rec in _records(cfg)[:5]:
        t_end = contact_frame(rec, cfg["contact"]) - 6
        frames = sample_frames(t_end, 32, 8)
        bad = copy.deepcopy(rec)
        for key in ("joint_2d", "joint_3d", "obj_center_2d", "obj_center_3d", "obj_box", "obj_dist"):
            bad[key][t_end + 1:] = 1e3
        bad["hand_valid"][t_end + 1:] = False
        for dim in (2, 3):
            np.testing.assert_array_equal(kp_features(rec, frames, t_end, 32, dim), kp_features(bad, frames, t_end, 32, dim))
            for kind in baselines.BASELINES:
                np.testing.assert_array_equal(baselines.predict(rec, frames, kind, dim, 6),
                                              baselines.predict(bad, frames, kind, dim, 6))
        np.testing.assert_array_equal(box_features(rec, frames, t_end, 32), box_features(bad, frames, t_end, 32))


def test_dataset_never_reaches_contact(workspace):
    splits = load_splits(workspace)
    ds = ReachDataset(splits["train"], workspace, train=True)
    for _ in range(3):
        for i in range(len(ds)):
            rec = ds.records[i]
            assert ds.cutoff(rec) < rec["contact"]


def test_model_ignores_padding_and_candidate_order(workspace):
    cfg = with_overrides(workspace, **{"model.modality": "kp"})
    splits = load_splits(cfg)
    ds = ReachDataset(splits["train"], cfg, train=False)
    for temporal in ("gru", "transformer", "mean"):
        model = build_model(with_overrides(cfg, **{"model.temporal": temporal})).eval()
        single = model(collate([ds[0]]))[0]
        batched = model(collate([ds[i] for i in range(len(ds))]))[0]
        n = len(single)
        torch.testing.assert_close(single, batched[:n], atol=1e-4, rtol=1e-4)
        assert torch.isinf(batched[n:]).all()
        item = ds[0]
        perm = torch.randperm(n)
        shuffled = model(collate([{**item, "kp": item["kp"][:, perm]}]))[0]
        torch.testing.assert_close(single[perm], shuffled, atol=1e-4, rtol=1e-4)


def test_baselines_and_training_beat_chance(workspace):
    cfg = with_overrides(workspace, **{"train.epochs": 30, "sample.horizon_ms": 100})
    splits = load_splits(cfg)
    rows = {r["name"]: r["acc"] for r in run_baselines(cfg, splits["test"])}
    assert rows["nearest_surface"] > rows["chance"]
    metrics = train_one(cfg, splits, verbose=False)
    assert metrics["val"]["acc"] > metrics["val"]["chance"]
    assert 0 <= metrics["test"]["acc"] <= 1
