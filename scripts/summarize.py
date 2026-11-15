#!/usr/bin/env python
"""Collect finished runs into tables and figures.

    python scripts/summarize.py

Writes to results/:
    summary.csv                          one row per (split, method, frame budget, reach completion)
    summary.md                           accuracy tables (frame budget x reach completion) per split and method
    accuracy_vs_progress_<split>.png     accuracy against reach completion, one panel per frame budget
    accuracy_vs_frames_<split>.png       accuracy against frame budget, one panel per reach completion
    summary_layout.csv                   the same accuracies split by whether the table layout alone predicts the target
    accuracy_by_layout_<split>.png       accuracy against reach completion on all / layout-predictable / hard samples

The layout split uses the `scene` runs (candidate boxes only, no person): a sample is
"predictable" when most of them pick its target and "hard" otherwise. A method that reads
the person scores about the same on both; one that leans on the layout collapses on "hard".

Splits: test = unseen subjects, test_seen = held-out recordings of training subjects, val = validation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from before_contact.config import load_config

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
MODEL_STYLE = {  # fixed colour per method, independent of which methods are present
    "scene": ("#6250d6", "P", "Objects only (no person)"),
    "arm": ("#2a78d6", "o", "Arm"),
    "hand": ("#eb6834", "s", "Hand"),
    "arm+hand": ("#1baf7a", "D", "Arm + hand"),
    "arm+rgb": ("#eda100", "^", "Arm + RGB"),
    "arm+hand+rgb": ("#e87ba4", "v", "Arm + hand + RGB"),
}
BASELINE_STYLE = {
    "heading_hand_2d": ("#52514e", (0, (4, 2)), "Heading of hand (no training)"),
    "heading_arm": ("#52514e", (0, (1, 1.5)), "Heading of wrist (no training)"),
    "chance": (MUTED, (0, (6, 3, 1, 3)), "Chance"),
}
SPLIT_TITLES = {"test": "unseen subjects", "test_seen": "seen subjects, unseen recordings", "val": "validation"}
PANEL_PROGRESS = (0.3, 0.5, 0.7)
SUBSETS = {"all": "All samples", "predictable": "Layout alone predicts the target", "hard": "Layout alone predicts wrongly"}


def method_name(m: dict) -> str:
    name = m["modality"] + (" (3D hand)" if m["hand_dim"] == 3 and "hand" in m["modality"] else "")
    return name if m["temporal"] == "gru" else f"{name} [{m['temporal']}]"


def load(cfg: dict) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(cfg["out_dir"]).glob("*/metrics.json")):
        m = json.loads(path.read_text())
        method = method_name(m)
        for split in SPLIT_TITLES:
            for q, acc in zip(m.get(split, {}).get("progress", []), m.get(split, {}).get("acc", [])):
                rows.append({"split": split, "kind": "model", "method": method, "num_frames": m["num_frames"],
                             "seed": m["seed"], "progress": q, "acc": acc, "n": m[split]["n"]})
    base = Path(cfg["results_dir"]) / "baselines.json"
    if base.exists():
        for b in json.loads(base.read_text()):
            for q, acc in zip(b["progress"], b["acc"]):
                rows.append({"split": b["split"], "kind": "baseline", "method": b["name"], "num_frames": b["num_frames"],
                             "seed": 0, "progress": q, "acc": acc, "n": b["n"]})
    if not rows:
        raise SystemExit(f"no finished runs under {cfg['out_dir']}")
    df = pd.DataFrame(rows)
    return (df.groupby(["split", "kind", "method", "num_frames", "progress"], sort=False)
            .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), seeds=("seed", "nunique"), n=("n", "first"))
            .reset_index().fillna({"acc_std": 0.0}))


def load_by_layout(cfg: dict) -> pd.DataFrame:
    """Accuracy on all / layout-predictable / hard samples. Empty when there are no `scene` runs."""
    runs = [json.loads(p.read_text()) for p in sorted(Path(cfg["out_dir"]).glob("*/metrics.json"))]
    base = Path(cfg["results_dir"]) / "baselines.json"
    baselines = [b for b in json.loads(base.read_text()) if "correct" in b] if base.exists() else []
    rows = []
    for split in SPLIT_TITLES:
        votes = [m[split]["correct"][0] for m in runs if m["modality"] == "scene" and split in m]
        if not votes:
            continue
        predictable = np.mean(votes, axis=0) > 0.5
        masks = {"all": np.ones_like(predictable), "predictable": predictable, "hard": ~predictable}
        entries = [("model", method_name(m), m["num_frames"], m["seed"], m[split]) for m in runs if split in m]
        entries += [("baseline", b["name"], b["num_frames"], 0, b) for b in baselines if b["split"] == split]
        for kind, method, k, seed, res in entries:
            correct = np.asarray(res["correct"], float)  # [progress, sample]
            for subset, mask in masks.items():
                if mask.any():
                    rows += [{"split": split, "kind": kind, "method": method, "num_frames": k, "seed": seed, "subset": subset,
                              "progress": q, "acc": float(c[mask].mean()), "n": int(mask.sum())}
                             for q, c in zip(res["progress"], correct)]
    if not rows:
        return pd.DataFrame()
    return (pd.DataFrame(rows).groupby(["split", "kind", "method", "num_frames", "subset", "progress"], sort=False)
            .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), seeds=("seed", "nunique"), n=("n", "first"))
            .reset_index().fillna({"acc_std": 0.0}))


def layout_tables(df: pd.DataFrame, k: int) -> list[str]:
    lines = [f"# Does a method read the person or the table layout? ({k} frames)", "",
             "Samples are split by whether the layout-only `scene` models pick the target. A method that "
             "reads the person scores about the same in both rows; one that leans on the layout collapses on `hard`.", ""]
    for split, title in SPLIT_TITLES.items():
        part = df[(df.split == split) & (df.num_frames == k)]
        if part.empty or split == "val":
            continue
        sizes = part.groupby("subset", sort=False).n.first()
        lines += [f"## {split}: {title} (" + ", ".join(f"{s} {n}" for s, n in sizes.items()) + ")", ""]
        qs = sorted(part.progress.unique())
        lines += ["| method | samples | " + " | ".join(f"{100 * q:.0f}%" for q in qs) + " |", "|---|---|" + "---|" * len(qs)]
        for (kind, method), g in part.groupby(["kind", "method"], sort=False):
            for subset in ("predictable", "hard"):
                row = g[g.subset == subset].sort_values("progress")
                if len(row):
                    lines.append(f"| {method} | {subset} | " + " | ".join(f"{100 * a:.0f}" for a in row.acc_mean) + " |")
        lines.append("")
    return lines


def write_tables(df: pd.DataFrame, cfg: dict, out: Path) -> None:
    df.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    lines = ["# Results", "", "Top-1 accuracy (%), mean ± std over seeds. Rows: frames observed. "
             "Columns: how much of the reach has been completed when the model must answer.", ""]
    timing = out / "timing.json"
    if timing.exists():
        rows = json.loads(timing.read_text())
        lines += ["## What each reach completion means", "", "| reach completed | " + " | ".join(f"{100 * r['progress']:.0f}%" for r in rows) + " |",
                  "|---|" + "---|" * len(rows),
                  "| median time before contact (ms) | " + " | ".join(f"{r['ms_before_contact_median']:.0f}" for r in rows) + " |",
                  "| cutoff frames that have a hand annotation (%) | " + " | ".join(f"{100 * r['hand_annotated']:.0f}" for r in rows) + " |", ""]
    for split, title in SPLIT_TITLES.items():
        part = df[df.split == split]
        if part.empty:
            continue
        lines += [f"## {split}: {title} (n = {int(part.n.iloc[0])})", ""]
        for (kind, method), g in part.groupby(["kind", "method"], sort=False):
            cell = g.assign(cell=[f"{100 * m:.1f}" + (f" ± {100 * s:.1f}" if n > 1 else "")
                                  for m, s, n in zip(g.acc_mean, g.acc_std, g.seeds)])
            table = cell.pivot(index="num_frames", columns="progress", values="cell").fillna("-")
            lines += [f"**{method}** ({kind})", "", "| frames | " + " | ".join(f"{100 * q:.0f}%" for q in table.columns) + " |",
                      "|---|" + "---|" * len(table.columns)]
            lines += [f"| {k} | " + " | ".join(str(v) for v in row) + " |" for k, row in zip(table.index, table.values)]
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines))


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0, labelsize=9)


def plot(df: pd.DataFrame, x: str, panel: str, panels: list, xlabel: str, panel_title, tick, path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) + 0.6, 4.3), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    ticks = sorted(df[x].unique())
    pos = {v: i for i, v in enumerate(ticks)}
    for ax, p in zip(axes[0], panels):
        _style(ax)
        d = df[df[panel] == p]
        for name, (color, dash, label) in BASELINE_STYLE.items():
            g = d[d.method == name].sort_values(x)
            if len(g):
                ax.plot(g[x].map(pos), 100 * g.acc_mean, color=color, linestyle=dash, linewidth=1.4, label=label)
        for name, (color, marker, label) in MODEL_STYLE.items():
            g = d[d.method == name].sort_values(x)
            if len(g):
                xs = g[x].map(pos)
                ax.fill_between(xs, 100 * (g.acc_mean - g.acc_std), 100 * (g.acc_mean + g.acc_std), color=color, alpha=0.15, linewidth=0)
                ax.plot(xs, 100 * g.acc_mean, color=color, marker=marker, markersize=6, linewidth=2,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        ax.set_xticks(range(len(ticks)), [tick(t) for t in ticks])
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
        ax.set_title(panel_title(p), color=INK, fontsize=10, loc="left")
    axes[0][0].set_ylabel("Accuracy (%)", color=INK, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config(sys.argv[1:])
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = load(cfg)
    write_tables(df, cfg, out)
    for split, title in SPLIT_TITLES.items():
        part = df[df.split == split]
        if part.empty or split == "val":
            continue
        plot(part, "progress", "num_frames", sorted(part.num_frames.unique()), f"Reach completed ({title})",
             lambda k: f"{k} frame{'s' if k > 1 else ''}", lambda q: f"{100 * q:.0f}%", out / f"accuracy_vs_progress_{split}.png")
        panels = [q for q in PANEL_PROGRESS if (part.progress - q).abs().min() < 1e-9]
        if panels:
            plot(part, "num_frames", "progress", panels, f"Frames observed ({title})",
                 lambda q: f"{100 * q:.0f}% of the reach completed", str, out / f"accuracy_vs_frames_{split}.png")
    layout = load_by_layout(cfg)
    if len(layout):
        layout.to_csv(out / "summary_layout.csv", index=False, float_format="%.4f")
        frames = sorted(layout.num_frames.unique())
        k = cfg["sample"]["num_frames"] if cfg["sample"]["num_frames"] in frames else frames[-1]
        with open(out / "summary.md", "a") as f:
            f.write("\n" + "\n".join(layout_tables(layout, k)))
        for split, title in SPLIT_TITLES.items():
            part = layout[(layout.split == split) & (layout.num_frames == k)]
            if part.empty or split == "val":
                continue
            sizes = part.groupby("subset", sort=False).n.first()
            plot(part, "progress", "subset", list(sizes.index), f"Reach completed ({title}, {k} frames)",
                 lambda s: f"{SUBSETS[s]} (n = {sizes[s]})", lambda q: f"{100 * q:.0f}%", out / f"accuracy_by_layout_{split}.png")
    print((out / "summary.md").read_text())
    print(f"tables and figures written to {out}/")


if __name__ == "__main__":
    main()
