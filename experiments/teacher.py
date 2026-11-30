"""Teacher models for distillation: the final configuration (layout model in the loss), with weights saved.

    PYTHONPATH=experiments python experiments/teacher.py [input ...]      # default: rgb2d lift3d depth3d tri3d

The final run (final3.py) keeps only predictions. Distillation needs the models themselves, and
dev-fold experiments need teachers that never saw the student's held-out subjects. For every
input this trains, with exactly the hyper-parameters of final3.CONFIGS and the layout model in
the loss:

    results/teacher/full/<input>_s<seed>.pt       on all training-subject recordings (the final models)
    results/teacher/fold<k>/<input>_s<seed>.pt    on the six training subjects of dev fold k

A student trained on dev fold k imitates fold-k teachers on fold k's own training subjects, so no
teacher output carries information about the student's held-out subjects (the leak that sank the
earlier imitation study, notes/experiment_log.md "Generation 3").

Also written:
    results/teacher/probs_<input>_loss.npz   {split: [seeds, M, T, 5]} on both test sets, same format as final3
    results/teacher/oof_<input>.npy          [seeds, M_dev, T, 5] out-of-fold predictions of the fold teachers
    results/teacher/check.md                 test accuracy of the full teachers, to compare with docs/final_results.md

Seeds: BC_TEACHER_SEEDS (default 0,1,2,3,4).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import evalkit as ek
from common import dataset, dev, dev_set
from final3 import CONFIGS
from before_contact import stream
from before_contact.stream import PROGRESS

SEEDS = tuple(int(s) for s in os.environ.get("BC_TEACHER_SEEDS", "0,1,2,3,4").split(","))
OUT = Path("results/teacher")
LEVEL = {"rgb2d": "cam", "lift3d": "cam", "depth3d": "cam", "tri3d": "rec", "gt2d": "cam", "gt3d": "cam"}


def save(model: stream.StreamModel, path: Path, **info) -> None:
    hp = model.hp
    in_dim = model.enc[0].in_features - hp["class_dim"]
    feat_dim = in_dim // (2 if hp["sides"] == "concat" else 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "hp": hp, "feat_dim": feat_dim, **info}, path)


def load(path: str | Path, device: str = dev.DEVICE) -> stream.StreamModel:
    """Rebuild a saved teacher (eval mode)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    hp = ck["hp"]
    m = stream.StreamModel(ck["feat_dim"], hp["hidden"], hp["sides"], hp["dropout"], hp["layers"], hp["aux_side"] > 0,
                           hp["class_dim"], hp["history"], hp["hist_k"]).to(device)
    m.load_state_dict(ck["state"])
    m.hp = hp
    return m.eval()


def train_or_load(d, hp: dict, seed: int, logp: np.ndarray, path: Path, **info) -> stream.StreamModel:
    if path.exists():
        return load(path)
    m = stream.train_model(d, hp, seed, device=dev.DEVICE, bias=logp)
    save(m, path, seed=seed, **info)
    return m


PARTS = ["full", "fold0", "fold1", "fold2", "fold3"]


def prep(key: str) -> None:
    """Build and cache everything the training parts of one input share (dataset, layout groups, lifter)."""
    name, _ = CONFIGS[key]
    t0 = time.time()
    dataset(name)
    d, pred, _ = dev_set(name)
    print(f"[{(time.time() - t0) / 60:5.1f} min] {key}: caches ready ({name}: {d.M} dev samples, {int(pred.sum())} predictable)", flush=True)


def train_part(key: str, part: str) -> None:
    """part = "full" (all training subjects, scored on the test sets) or "fold<k>" (dev fold k, out-of-fold)."""
    name, hp = CONFIGS[key]
    hp = {**hp, "bias_weight": 1.0}
    d, _, logp = dev_set(name)
    t0 = time.time()
    if part == "full":
        probs_path = OUT / f"probs_{key}_loss.npz"
        if probs_path.exists():
            return
        ds = dataset(name)
        models = [train_or_load(d, hp, s, logp, OUT / "full" / f"{key}_s{s}.pt", input=key, dataset=name, fold=None) for s in SEEDS]
        out = {split: np.stack([stream.predict(m, ds.subset(ds.split == split), device=dev.DEVICE) for m in models]) for split in ek.SPLITS}
        np.savez_compressed(probs_path, **out)
    else:
        k = int(part.removeprefix("fold"))
        part_path = OUT / f"oof_{key}_fold{k}.npz"
        if part_path.exists():
            return
        held = dev.FOLDS[k]
        te = np.isin(d.subject, held)
        tr = ~te
        preds = np.stack([stream.predict(train_or_load(d.subset(tr), hp, s, logp[tr], OUT / f"fold{k}" / f"{key}_s{s}.pt",
                                                       input=key, dataset=name, fold=k, held_out=list(held)), d.subset(te), device=dev.DEVICE)
                          for s in SEEDS])
        np.savez_compressed(part_path, idx=np.flatnonzero(te), p=preds)
    print(f"[{(time.time() - t0) / 60:5.1f} min] {key} {part}: {len(SEEDS)} teachers done", flush=True)


def merge_oof(key: str) -> None:
    """Assemble the four fold parts into oof_<key>.npy and log the fold teachers' dev accuracy."""
    oof_path = OUT / f"oof_{key}.npy"
    parts = [OUT / f"oof_{key}_fold{k}.npz" for k in range(len(dev.FOLDS))]
    if oof_path.exists() or not all(p.exists() for p in parts):
        return
    name, hp = CONFIGS[key]
    d, pred, _ = dev_set(name)
    oof = np.zeros((len(SEEDS), d.M, d.T, stream.MAX_OBJ), np.float32)
    for p in parts:
        with np.load(p) as z:
            oof[:, z["idx"]] = z["p"]
    np.save(oof_path, oof)
    c = dev.curves(oof, d, pred)
    print(f"{key}: fold teachers, out-of-fold on dev\n    {'progress':12s}" + " ".join(f"{100 * q:5.0f}" for q in PROGRESS) + "\n" + dev.fmt(c), flush=True)
    dev.log(f"{key} | teacher (final config, layout model in the loss), out-of-fold", {"hp": {a: (list(b) if isinstance(b, tuple) else b) for a, b in {**hp, "bias_weight": 1.0}.items()},
                                                                                         "seeds": list(SEEDS), "n": d.M, **c})


def run_input(key: str) -> None:
    for part in PARTS:
        train_part(key, part)
    merge_oof(key)


def check(keys: list[str]) -> None:
    """Unseen subjects, onset axis: the numbers to compare with docs/final_results.md sections 1 and 3."""
    ctx = ek.Context("test")
    head = " | ".join(f"{100 * q:.0f}%" for q in PROGRESS)
    lines = ["# Teacher check: unseen subjects, onset axis, mean over seeds", "",
             f"| input | samples | {head} |", "|---|---|" + "---|" * len(PROGRESS)]
    summary = {}
    for key in keys:
        with np.load(OUT / f"probs_{key}_loss.npz") as z:
            p = z["test"]
        if LEVEL[key] == "rec":
            p = ctx.per_rec(p) if p.shape[1] == ctx.cam.M else p
        ds, g, on, _ = ctx.view(LEVEL[key])
        c = ek.credit(p, ds, ek.cut_onset(ds.length, on))          # [seeds, M, 9]
        summary[key] = {}
        for grp, m in (("hard", ~g), ("predictable", g), ("all", np.ones(ds.M, bool))):
            curve = c[:, m].mean((0, 1))
            summary[key][grp] = [round(float(x), 4) for x in curve]
            lines.append(f"| {key} | {grp} ({int(m.sum())}) | " + " | ".join(f"{100 * x:.1f}" for x in curve) + " |")
    # best teacher = highest hard-sample accuracy averaged over 10-90% of the reach (the project's headline measure)
    best = max(summary, key=lambda k: np.mean(summary[k]["hard"]))
    lines += ["", f"Best teacher by mean hard-sample accuracy over the reach: **{best}** ({100 * np.mean(summary[best]['hard']):.1f}%)"]
    (OUT / "check.md").write_text("\n".join(lines) + "\n")
    (OUT / "check.json").write_text(json.dumps({"progress": list(PROGRESS), "best": best, "inputs": summary}, indent=1))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    # teacher.py                     every input and part in this process, then the check
    # teacher.py tri3d ...           only these inputs, every part, no check
    # teacher.py prep <input>        build the input's caches (run once before parallel train jobs of that input)
    # teacher.py train <input> <part>   one part: full | fold0 | fold1 | fold2 | fold3 (one GPU job each)
    # teacher.py check               merge fold parts, log dev curves, test check for every input that has results
    ALL = ["rgb2d", "lift3d", "depth3d", "tri3d"]
    args = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    if args and args[0] == "prep":
        prep(args[1])
        print(f"TEACHER PREP COMPLETE {args[1]}", flush=True)
        sys.exit(0)
    if args and args[0] == "train":
        print(f"device {dev.DEVICE}, seeds {SEEDS}, {args[1]} {args[2]}", flush=True)
        train_part(args[1], args[2])
        print(f"TEACHER PART COMPLETE {args[1]} {args[2]}", flush=True)
        sys.exit(0)
    if args == ["check"]:
        for k in ALL:
            merge_oof(k)
        check([k for k in ALL if (OUT / f"probs_{k}_loss.npz").exists()])
        print("TEACHER CHECK COMPLETE", flush=True)
        sys.exit(0)
    keys = args or ALL
    print(f"device {dev.DEVICE}, seeds {SEEDS}, inputs {keys}", flush=True)
    for key in keys:
        run_input(key)
    if not args:
        check(keys)
    print(f"TEACHERS COMPLETE {' '.join(keys)}", flush=True)
