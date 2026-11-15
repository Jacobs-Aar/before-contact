"""Final evaluation: every input trained with every bias remedy, five seeds, intervals over recordings.

    PYTHONPATH=experiments python experiments/final3.py <generation> [within]

Trains each configuration on all training subjects, predicts the unseen subjects and the held-out
recordings of seen subjects, saves the per-frame probabilities, and writes

    results/<generation>/summary.json     every row, both axes, with seed std and 95% intervals
    results/<generation>/summary.md       the tables

Progress axes (models always run causally from the first recorded frame; the axis only decides at
which frames they are scored):

    onset       0% = the reaching hand starts to move   (headline)
    recording   0% = first recorded frame

Configurations were fixed on the development folds, never on these sets.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

import evalkit as ek
from common import dataset, dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

SEEDS = (0, 1, 2, 3, 4)
G = ("dyn", "rel", "shape")
SIDE = dict(groups=G, aux_side=0.5)
TIME_AUG = dict(time_warp=0.25, start_crop=6, epochs=80)
CONFIGS = {  # input: (dataset, hyper-parameters)
    "rgb2d": ("wb2d", {**SIDE, "jitter": 0.2, **TIME_AUG}),
    "lift3d": ("ref3d", {**SIDE, **TIME_AUG}),
    "depth3d": ("depth3d_near", SIDE),
    "tri3d": ("tri3d", SIDE),
    "gt2d": ("gt2d", dict(groups=G)),
    "gt3d": ("gt3d", dict(groups=G)),
}
LAYOUT = {"layout_cam": "wb2d", "layout_rec": "tri3d"}       # layout-only reference models


def train_predict(name: str, hp: dict, method: str, cache: Path, within: str) -> None:
    if cache.exists():
        return
    ds = dataset(name)
    d, _, logp = dev_set(name)
    kw = {}
    if method == "loss":
        hp, kw = {**hp, "bias_weight": 1.0}, {"bias": logp}
    elif method == "weights":
        w = 1.0 / np.exp(logp[np.arange(d.M), d.y]).clip(0.05)
        kw = {"weights": w / w.mean()}
    elif method == "resample":
        hp = {**hp, "resample": 1.0, "resample_within": within}
    models = [stream.train_model(d, hp, s, device=dev.DEVICE, **kw) for s in SEEDS]
    out = {split: np.stack([stream.predict(m, ds.subset(ds.split == split), device=dev.DEVICE) for m in models]) for split in ek.SPLITS}
    np.savez_compressed(cache, **out)


def summarise(p: np.ndarray, ctx: ek.Context, level: str) -> dict:
    ds, g, on, cluster = ctx.view(level)
    masks = {"all": np.ones(ds.M, bool), "predictable": g, "hard": ~g}
    out = {"n": {k: int(m.sum()) for k, m in masks.items()}}
    for axis, frames in (("onset", ek.cut_onset(ds.length, on)), ("recording", ek.cut_recording(ds.length))):
        c = ek.credit(p, ds, frames)                                   # [seeds, M, 9]
        out[axis] = {}
        for k, m in masks.items():
            lo, hi = ek.bootstrap(c.mean(0), m, cluster)
            out[axis][k] = {"mean": c[:, m].mean((0, 1)).tolist(), "seed_std": c[:, m].mean(1).std(0).tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    return out


def main(gen: str, within: str) -> None:
    out_dir = Path("results") / gen
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for key, name in LAYOUT.items():
        train_predict(name, dev.SCENE_HP, "none", out_dir / f"probs_{key}_none.npz", within)
    for method in ek.METHODS:
        for key, (name, hp) in CONFIGS.items():
            train_predict(name, hp, method, out_dir / f"probs_{key}_{method}.npz", within)
            print(f"[{(time.time() - t0) / 60:5.1f} min] trained {key} / {method}", flush=True)

    results = []
    for split in ek.SPLITS:
        ctx = ek.Context(split)
        for method in ek.METHODS:
            for rid, sensor, label, p, level in ek.rows(ek.load_probs(gen, method, split), ctx):
                results.append({"split": split, "method": method, "id": rid, "sensor": sensor, "label": label, "level": level, **summarise(p, ctx, level)})
        for key, level in (("layout_cam", "cam"), ("layout_rec", "rec")):
            with np.load(out_dir / f"probs_{key}_none.npz") as z:
                results.append({"split": split, "method": "none", "id": key, "sensor": "no person", "label": "object layout only", "level": level,
                                **summarise(z[split], ctx, level)})
    meta = {"seeds": list(SEEDS), "progress": list(PROGRESS), "resample_within": within, "methods": ek.METHODS,
            "configs": {k: {"dataset": n, **{a: (list(b) if isinstance(b, tuple) else b) for a, b in hp.items()}} for k, (n, hp) in CONFIGS.items()}}
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "rows": results}, indent=1))
    write_tables(results, out_dir, gen)


def write_tables(results: list[dict], out_dir: Path, gen: str) -> None:
    head = " | ".join(f"{100 * q:.0f}%" for q in PROGRESS)
    lines = [f"# Results: {gen}", "",
             f"Top-1 accuracy (%) over the candidate objects at each reach completion; mean of {len(SEEDS)} seeds. Brackets give the 95% interval "
             "from resampling recordings (2,000 draws). \"Combined\" rows multiply the listed models' probabilities.", "",
             "\"Hard\" = samples where a layout-only model picks the wrong object, \"predictable\" = where it picks the right one. "
             "A model that reads the person rather than the table scores alike on both.", "",
             "Progress axes: **onset** (0% = the reaching hand starts to move) and **recording** (0% = first recorded frame). "
             "Models run causally from the first recorded frame in both cases.", ""]
    cell = lambda r, axis, k: " | ".join(f"{100 * m:.1f} [{100 * a:.0f}, {100 * b:.0f}]" for m, a, b in zip(r[axis][k]["mean"], r[axis][k]["lo"], r[axis][k]["hi"]))
    plain = lambda r, axis, k: " | ".join(f"{100 * m:.1f}" for m in r[axis][k]["mean"])
    for split, title in ek.SPLITS.items():
        for method, mname in ek.METHODS.items():
            part = [r for r in results if r["split"] == split and (r["method"] == method)]
            if method in ("resample", "loss"):
                for axis in ("onset", "recording"):
                    lines += [f"## {title} | bias remedy: {mname} | hard samples | {axis} axis", "", f"| sensors | input | n | {head} |", "|---|---|---|" + "---|" * len(PROGRESS)]
                    lines += [f"| {r['sensor']} | {r['label']} | {r['n']['hard']} | {cell(r, axis, 'hard')} |" for r in part]
                    lines.append("")
            lines += [f"## {title} | bias remedy: {mname} | predictable, hard, all | onset axis", "", f"| sensors | input | samples | {head} |", "|---|---|---|" + "---|" * len(PROGRESS)]
            for r in part:
                lines += [f"| {r['sensor']} | {r['label']} | {k} ({r['n'][k]}) | {plain(r, 'onset', k)} |" for k in ("predictable", "hard", "all")]
            lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines))
    print(f"written to {out_dir}/")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
