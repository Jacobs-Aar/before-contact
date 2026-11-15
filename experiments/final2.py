"""Final evaluation of the streaming pipeline on the two test sets.

    PYTHONPATH=experiments python experiments/final2.py <generation>

Trains each fixed configuration on all training subjects (3 seeds), predicts the unseen subjects
and the held-out recordings of seen subjects, and reports accuracy on all / layout-predictable /
hard samples on two progress axes:

    recording axis   0% = first recorded frame (the project's standing definition)
    onset axis       0% = the frame the reaching hand starts to move

Models always run causally from the first recorded frame; the axis only decides at which frames
they are scored. Configurations were chosen on the development folds, never on these sets.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import dataset, dev, dev_set
from final import layout_test_groups
from g11_onset import onset_frames  # noqa: E402  (module-level code there is guarded below)
from before_contact import stream
from before_contact.stream import PROGRESS

SEEDS = (0, 1, 2)
G = ("dyn", "rel", "shape")
TARGETS = {0.2: 35, 0.3: 60, 0.5: 80, 0.6: 100}
row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
gm = lambda *ps: np.exp(np.mean([np.log(np.clip(p, 1e-6, None)) for p in ps], 0))


def train_predict(name: str, hp: dict, debias: str, cache: Path) -> dict:
    """{split: prob [seeds, M, T, 5]} for one input and training recipe."""
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    ds = dataset(name)
    d, _, logp = dev_set(name)
    kw = {}
    if debias == "loss":
        hp, kw = {**hp, "bias_weight": 1.0}, {"bias": logp}
    elif debias == "weights":
        w = 1.0 / np.exp(logp[np.arange(d.M), d.y]).clip(0.05)
        kw = {"weights": w / w.mean()}
    elif debias == "resample":
        hp = {**hp, "resample": 1.0}
    elif debias == "teacher":   # layout model in the label loss + imitation of the two-camera teacher (out-of-fold on the training subjects)
        hp, kw = {**hp, "bias_weight": 1.0, "teacher_weight": 0.8}, {"bias": logp, "teacher": np.load("data/cache/teacher_dev_wb2d.npy")}
    models = [stream.train_model(d, hp, s, device=dev.DEVICE, **kw) for s in SEEDS]
    out = {split: np.stack([stream.predict(m, ds.subset(ds.split == split), device=dev.DEVICE) for m in models]) for split in ("test", "test_seen")}
    np.savez_compressed(cache, **out)
    return out


def score_at(prob, ds, cut):
    idx = np.arange(ds.M)
    out = []
    for j in range(cut.shape[1]):
        p = prob[idx, cut[:, j]]
        top = p >= p.max(-1, keepdims=True) - 1e-6
        out.append(top[idx, ds.y] / top.sum(-1))
    return np.stack(out, 1)


def onset_cut(ds, on):
    return np.stack([np.minimum(on + np.floor(q * (ds.length - on)).astype(int), ds.length - 1) for q in PROGRESS], 1)


def summarise(prob_seeds, ds, groups, cuts) -> dict:
    """prob_seeds [seeds, M, T, 5] -> per axis: mean/std over seeds for all / predictable / hard, and the seed-combined model."""
    out = {}
    for axis, cut in cuts.items():
        c = np.stack([score_at(p, ds, cut) for p in prob_seeds])
        e = score_at(gm(*prob_seeds), ds, cut)
        out[axis] = {"all": c.mean((0, 1)).tolist(), "all_std": c.mean(1).std(0).tolist(),
                     "predictable": c[:, groups].mean((0, 1)).tolist(), "hard": c[:, ~groups].mean((0, 1)).tolist(),
                     "hard_std": c[:, ~groups].mean(1).std(0).tolist(),
                     "combined_all": e.mean(0).tolist(), "combined_hard": e[~groups].mean(0).tolist(), "combined_predictable": e[groups].mean(0).tolist()}
    return out


def main(gen: str) -> None:
    out_dir = Path("results") / gen
    out_dir.mkdir(parents=True, exist_ok=True)
    side = dict(groups=G, aux_side=0.5)
    plain = dict(groups=G)
    singles = {  # key: (dataset, hyper-parameters, debiasing)
        "rgb2d": ("wb2d", side, "loss"), "lift3d": ("ref3d", side, "loss"), "depth3d": ("depth3d", side, "loss"), "tri3d": ("tri3d", side, "loss"),
        "gt2d": ("gt2d", plain, "loss"), "gt3d": ("gt3d", plain, "loss"),
        "rgb2d_student": ("wb2d", side, "teacher"), "lift3d_student": ("ref3d", side, "teacher"),
        "rgb2d_none": ("wb2d", side, "none"), "rgb2d_weights": ("wb2d", side, "weights"), "rgb2d_resample": ("wb2d", side, "resample"),
    }
    probs = {}
    for key, (name, hp, debias) in singles.items():
        probs[key] = train_predict(name, hp, debias, out_dir / f"probs_{key}.npz")
        print(f"trained {key}", flush=True)

    results = []
    for split in ("test", "test_seen"):
        wb = dataset("wb2d"); wb = wb.subset(wb.split == split)
        tri = dataset("tri3d"); tri = tri.subset(tri.split == split)
        g_cam, g_rec = layout_test_groups("wb2d")[split], layout_test_groups("tri3d")[split]
        on = onset_frames(wb)
        rec = np.array(["/".join(k.split("/")[1:]) for k in wb.key]); trec = np.array(["/".join(k.split("/")[1:]) for k in tri.key])
        on_t = np.array([int(np.round(on[rec == r].mean())) for r in trec])
        cuts_cam = {"recording": wb.cut, "onset": onset_cut(wb, on)}
        cuts_rec = {"recording": tri.cut, "onset": onset_cut(tri, on_t)}
        per_rec = lambda p: np.stack([np.stack([gm(*ps[rec == r]) for r in trec]) for ps in p])       # [seeds, recordings, T, 5]
        P = {k: v[split] for k, v in probs.items()}
        layout = np.load(out_dir / f"layout_logp_{split}.npy") if (out_dir / f"layout_logp_{split}.npy").exists() else None
        rows = [
            ("one RGB camera", "estimated 2D keypoints", P["rgb2d"], wb, g_cam, cuts_cam),
            ("one RGB camera", "learned 3D lift of the hand", P["lift3d"], wb, g_cam, cuts_cam),
            ("one RGB camera", "2D + learned 3D lift (combined)", gm(P["rgb2d"], P["lift3d"]), wb, g_cam, cuts_cam),
            ("one RGB camera", "2D, trained to imitate the two-camera model", P["rgb2d_student"], wb, g_cam, cuts_cam),
            ("one RGB camera", "2D + learned lift, both imitating the two-camera model (combined)", gm(P["rgb2d_student"], P["lift3d_student"]), wb, g_cam, cuts_cam),
            ("one RGB-D camera", "keypoints lifted with the depth image", P["depth3d"], wb, g_cam, cuts_cam),
            ("one RGB-D camera", "depth lift + 2D + learned lift (combined)", gm(P["depth3d"], P["rgb2d"], P["lift3d"]), wb, g_cam, cuts_cam),
            ("two RGB cameras", "triangulated 3D keypoints", P["tri3d"], tri, g_rec, cuts_rec),
            ("two RGB cameras", "triangulated 3D + both cameras' 2D (combined)", gm(P["tri3d"], per_rec(P["rgb2d"])), tri, g_rec, cuts_rec),
            ("two RGB cameras", "triangulated 3D + both cameras' 2D and lifts (combined)", gm(P["tri3d"], per_rec(P["rgb2d"]), per_rec(P["lift3d"])), tri, g_rec, cuts_rec),
            ("ceiling: dataset hand annotation", "2D", P["gt2d"], wb, g_cam, cuts_cam),
            ("ceiling: dataset hand annotation", "3D", P["gt3d"], wb, g_cam, cuts_cam),
            ("bias study, one RGB camera", "no debiasing", P["rgb2d_none"], wb, g_cam, cuts_cam),
            ("bias study, one RGB camera", "layout-only model added to the logits in training", P["rgb2d"], wb, g_cam, cuts_cam),
            ("bias study, one RGB camera", "loss weighted by 1 / layout probability", P["rgb2d_weights"], wb, g_cam, cuts_cam),
            ("bias study, one RGB camera", "distractors resampled from target positions (no layout model)", P["rgb2d_resample"], wb, g_cam, cuts_cam),
        ]
        for sensor, label, p, ds, groups, cuts in rows:
            r = {"split": split, "sensor": sensor, "label": label, "n": int(ds.M), "n_hard": int((~groups).sum()), "n_predictable": int(groups.sum()),
                 **summarise(p, ds, groups, cuts)}
            results.append(r)
            if split == "test":
                print(f"{sensor:34s} {label:58s} hard: rec {row(r['recording']['hard'])} | onset {row(r['onset']['hard'])}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=1))
    write_report(results, out_dir, gen)


def write_report(results: list[dict], out_dir: Path, gen: str) -> None:
    head = " | ".join(f"{100 * q:.0f}%" for q in PROGRESS)
    lines = [f"# Results: {gen}", "",
             "Top-1 accuracy (%) over the candidate objects at each reach completion. Mean ± std over 3 seeds; "
             "\"combined\" rows average the listed models. \"Hard\" = samples where a layout-only model picks the wrong object, "
             "\"predictable\" = where it picks the right one; a model that reads the person scores alike on both.", "",
             "Two progress axes: **onset** (0% = the reaching hand starts to move) and **recording** (0% = first recorded frame). "
             "Models run causally from the first recorded frame in both cases.", ""]
    titles = {"test": "Unseen subjects", "test_seen": "Seen subjects, unseen recordings"}
    for split in ("test", "test_seen"):
        part = [r for r in results if r["split"] == split]
        for axis in ("onset", "recording"):
            lines += [f"## {titles[split]} - hard samples - {axis} axis", "", f"| sensors | input | n | {head} |", "|---|---|---|" + "---|" * len(PROGRESS)]
            for r in part:
                cells = [f"{100 * m:.1f} ± {100 * s:.1f}" for m, s in zip(r[axis]["hard"], r[axis]["hard_std"])]
                lines.append(f"| {r['sensor']} | {r['label']} | {r['n_hard']} | " + " | ".join(cells) + " |")
            lines.append("")
        lines += [f"## {titles[split]} - predictable vs hard vs all - onset axis", "", f"| sensors | input | samples | {head} |", "|---|---|---|" + "---|" * len(PROGRESS)]
        for r in part:
            for key, name in (("predictable", f"predictable ({r['n_predictable']})"), ("hard", f"hard ({r['n_hard']})"), ("all", f"all ({r['n']})")):
                lines.append(f"| {r['sensor']} | {r['label']} | {name} | " + " | ".join(f"{100 * v:.1f}" for v in r["onset"][key]) + " |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines))
    pick = ["estimated 2D keypoints", "2D + learned lift, both imitating the two-camera model (combined)", "depth lift + 2D + learned lift (combined)",
            "triangulated 3D + both cameras' 2D (combined)", "3D"]
    colors = ["#2a78d6", "#1baf7a", "#eda100", "#eb6834", "#898781"]
    for axis in ("onset", "recording"):
        fig, ax = plt.subplots(figsize=(7.8, 4.8))
        fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
        x = [100 * q for q in PROGRESS]
        for label, color in zip(pick, colors):
            r = next(r for r in results if r["split"] == "test" and r["label"] == label)
            m, s = np.array(r[axis]["hard"]) * 100, np.array(r[axis]["hard_std"]) * 100
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="#fcfcfb",
                    linestyle="--" if r["sensor"].startswith("ceiling") else "-", label=f"{r['sensor']}: {label}")
        ax.scatter([100 * q for q in TARGETS], list(TARGETS.values()), marker="*", s=140, color="#0b0b0b", zorder=5, label="target")
        ax.axhline(26, color="#898781", linestyle=(0, (6, 3, 1, 3)), linewidth=1.2, label="chance")
        ax.set_xlabel(f"Reach completed (%), {'from motion onset' if axis == 'onset' else 'from first recorded frame'}")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Unseen subjects, hard samples (layout alone predicts wrongly)", loc="left", fontsize=10)
        ax.set_ylim(15, 102); ax.grid(axis="y", color="#e1e0d9", linewidth=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(length=0, colors="#898781")
        fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0.17, 1, 1))
        fig.savefig(out_dir / f"accuracy_hard_test_{axis}.png", dpi=180); plt.close(fig)
    notes = Path("notes/results") / gen
    notes.mkdir(parents=True, exist_ok=True)
    for f in ("summary.md", "summary.json", "accuracy_hard_test_onset.png", "accuracy_hard_test_recording.png"):
        shutil.copy(out_dir / f, notes / f)
    print(f"written to {out_dir}/ and {notes}/")


if __name__ == "__main__":
    main(sys.argv[1])
