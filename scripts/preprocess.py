#!/usr/bin/env python
"""Build per-sequence records from raw DexYCB and print contact-timing statistics.

    python scripts/preprocess.py                     # uses configs/default.yaml
    python scripts/preprocess.py data.serials='[932122061900,932122060861]'
"""
from __future__ import annotations

import sys
from multiprocessing import Pool

import numpy as np
from tqdm import tqdm

from before_contact import dexycb
from before_contact.config import load_config
from before_contact.data import contact_frame
from before_contact.preprocess import load_records, process_sequence, record_path

_STATE: dict = {}


def _init(root, ycb_ids):
    _STATE["points"] = {i: dexycb.load_model_points(root, i) for i in ycb_ids}
    _STATE["intr"] = {}


def _work(job):
    root, out_dir, subject, sequence, serial, seq_index = job
    out = record_path(out_dir, serial, subject, sequence)
    if out.exists():
        return
    if serial not in _STATE["intr"]:
        _STATE["intr"][serial] = dexycb.load_intrinsics(root, serial)
    rec = process_sequence(root, subject, sequence, serial, seq_index, _STATE["points"], _STATE["intr"][serial])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.rename(out)


def main() -> None:
    cfg = load_config(sys.argv[1:])
    root, out_dir = cfg["data"]["root"], cfg["data"]["processed_dir"]
    serials = [str(s) for s in cfg["data"]["serials"]]

    jobs, seq_counter = [], {}
    for subject, sequence in dexycb.list_sequences(root):
        idx = seq_counter.get(subject, 0)
        seq_counter[subject] = idx + 1
        for serial in serials:
            if (dexycb.color_path(root, subject, sequence, serial, 0)).exists():
                jobs.append((root, out_dir, subject, sequence, serial, idx))
    if not jobs:
        raise SystemExit(f"no sequences for cameras {serials} under {root}; run scripts/download_dexycb.py first")
    for subject, n in seq_counter.items():
        if n != 100:
            print(f"WARNING: {subject} has {n} sequences on disk (expected 100); split indices will be off")

    with Pool(cfg["num_workers"], initializer=_init, initargs=(root, list(dexycb.YCB_CLASSES))) as pool:
        list(tqdm(pool.imap_unordered(_work, jobs, chunksize=2), total=len(jobs), desc="preprocess"))

    # ---- summary: how much pre-contact time is there to work with? ----
    records = load_records(out_dir, serials)
    c = np.array([contact_frame(r, cfg["contact"]) for r in records])
    found = c >= 0
    first_hand = np.array([np.argmax(r["hand_valid"]) if r["hand_valid"].any() else -1 for r in records])
    n_obj = np.array([len(r["ycb_ids"]) for r in records])
    print(f"\nrecords: {len(records)}  ({len(set(r['subject'] for r in records))} subjects, {len(serials)} camera(s))")
    print(f"candidates per scene: min {n_obj.min()}  mean {n_obj.mean():.2f}  max {n_obj.max()}   chance = {np.mean(1 / n_obj):.3f}")
    print(f"contact found ({cfg['contact']['method']}): {found.sum()}/{len(records)}")
    if found.any():
        q = np.percentile(c[found], [0, 5, 25, 50, 75, 95, 100]).astype(int)
        print(f"contact frame  min/5%/25%/50%/75%/95%/max: {q.tolist()}  (30 fps)")
        vis = (c - first_hand)[found & (first_hand >= 0)]
        q = np.percentile(vis, [0, 5, 25, 50, 75, 95, 100]).astype(int)
        print(f"frames with hand visible before contact:   {q.tolist()}")
        for h in cfg["sweep"]["horizons_ms"]:
            hf = round(h * dexycb.FPS / 1000)
            ok = found & (c - hf >= 0)
            seen = np.mean([r["hand_valid"][ci - hf] for r, ci, o in zip(records, c, ok) if o])
            print(f"horizon {h:4d} ms: {ok.sum()} usable samples, hand visible at cutoff in {100 * seen:.1f}%")


if __name__ == "__main__":
    main()
