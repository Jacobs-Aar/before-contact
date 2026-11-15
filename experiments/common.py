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
    "tri3d": lambda: stream.build_two_view(recs(), cfg),
    "depth3d": lambda: stream.build_depth(recs(), cfg),
}


def dataset(name: str) -> stream.ReachSet:
    return dev.cached(name, BUILDERS[name])


def dev_set(name: str):
    """Dev part of a dataset and its layout groups (predictable mask, layout log-probabilities)."""
    ds = dev.dev_part(dataset(name))
    pred, logp = dev.cached(f"layout_{name}", lambda: dev.layout_groups(ds))
    return ds, pred, logp
