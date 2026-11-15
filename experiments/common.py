"""Shared set-up for the development experiments: cached datasets and layout groups."""
from __future__ import annotations

import numpy as np

from before_contact import dev, stream
from before_contact.config import load_config

cfg = load_config([])
_recs = None


def recs(need_wb: bool = True):
    global _recs
    if _recs is None:
        _recs = stream.load_all(cfg, need_wb=need_wb)
    return _recs


BUILDERS = {
    "gt2d": lambda: stream.build_2d(stream.load_all(cfg, need_wb=False), "gt"),
    "gt3d": lambda: stream.build_gt3d(stream.load_all(cfg, need_wb=False)),
    "wb2d": lambda: stream.build_2d(recs(), "wb"),
    "wb2d_raw": lambda: stream.build_2d(recs(), "wb", clean=False),
    "wb2d_s5": lambda: stream.build_2d(recs(), "wb", smooth=0.5),
    "wb2d_s3": lambda: stream.build_2d(recs(), "wb", smooth=0.3),
    "gt2d_j2": lambda: stream.build_2d(stream.load_all(cfg, need_wb=False), "gt", jitter_px=2.0),
    "gt2d_j4": lambda: stream.build_2d(stream.load_all(cfg, need_wb=False), "gt", jitter_px=4.0),
    "gt2d_j4_s3": lambda: stream.build_2d(stream.load_all(cfg, need_wb=False), "gt", jitter_px=4.0, smooth=0.3),
    "wb2d_st": lambda: stream.build_2d(recs(), "wb", stable=True),
    "tri3d_st": lambda: stream.build_two_view(recs(), cfg, stable=True),
    "tri3d": lambda: stream.build_two_view(recs(), cfg),
    "depth3d": lambda: stream.build_depth(recs(), cfg),
    "depth3d_near": lambda: stream.build_depth(recs(), cfg, near=True),
}


def _refined(which: int):
    from before_contact import refine
    def build():
        ds2, ds3, report = refine.build_refined(recs())
        print("refiner, out-of-fold, median / 90th percentile:", {k: (round(a, 3), round(b, 3)) for k, (a, b) in report.items()}, flush=True)
        return ds2, ds3, report
    return dev.cached("refined", build)[which]


def _refined_tri(which: int):
    """The lifter trained with two-camera triangulation as extra 3D targets (still one camera in, at test time)."""
    from before_contact import refine
    def build():
        ds2, ds3, report = refine.build_refined(recs(), tri=refine.triangulated_targets(recs(), cfg))
        print("lifter with triangulated targets, out-of-fold, median / 90th percentile:", {k: (round(a, 3), round(b, 3)) for k, (a, b) in report.items()}, flush=True)
        return ds2, ds3, report
    return dev.cached("refined_tri", build)[which]


BUILDERS["lift3d"] = lambda: _refined_tri(1)
BUILDERS["ref2d"] = lambda: _refined(0)
BUILDERS["ref3d"] = lambda: _refined(1)


def dataset(name: str) -> stream.ReachSet:
    if name in ("ref2d", "ref3d", "lift3d"):
        return BUILDERS[name]()
    return dev.cached(name, BUILDERS[name])


def dev_set(name: str):
    """Dev part of a dataset and its layout groups (predictable mask, layout log-probabilities)."""
    ds = dev.dev_part(dataset(name))
    base = name.split("_")[0]          # variants of the same input share its layout groups
    pred, logp = dev.cached(f"layout_{base}", lambda: dev.layout_groups(dev.dev_part(dataset(base))))
    return ds, pred, logp
