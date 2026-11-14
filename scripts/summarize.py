#!/usr/bin/env python
"""Collect finished runs into tables and figures.

    python scripts/summarize.py

Writes to results/:
    summary.csv               one row per (method, frame budget, horizon): mean / std over seeds
    summary.md                the same as accuracy tables (frame budget x horizon) per method
    accuracy_vs_frames.png    accuracy against frame budget, one panel per horizon
    accuracy_vs_horizon.png   accuracy against horizon, one panel per frame budget
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from before_contact.config import load_config

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
MODEL_STYLE = {  # fixed colour per method, independent of which methods are present
    "kp": ("#2a78d6", "o", "Keypoints"),
    "rgb": ("#eb6834", "s", "RGB"),
    "kp+rgb": ("#1baf7a", "D", "Keypoints + RGB"),
}
BASELINE_STYLE = {
    "nearest_2d": ("#52514e", (0, (4, 2)), "Nearest object (2D)"),
    "extrapolate_2d": ("#52514e", (0, (1, 1.5)), "Extrapolated hand (2D)"),
    "chance": (MUTED, (0, (6, 3, 1, 3)), "Chance"),
}


def load(cfg: dict) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(cfg["out_dir"]).glob("*/metrics.json")):
        m = json.loads(path.read_text())
        method = m["modality"] + ("" if m["kp_dim"] == 2 or "kp" not in m["modality"] else " (3D)")
        if m["temporal"] != "gru":
            method += f" [{m['temporal']}]"
        rows.append({"method": method, "kind": "model", "num_frames": m["num_frames"], "horizon_ms": m["horizon_ms"],
                     "seed": m["seed"], "acc": m["test"]["acc"], "n_test": m["test"]["n"]})
    base = Path(cfg["results_dir"]) / "baselines.json"
    if base.exists():
        for b in json.loads(base.read_text()):
            rows.append({"method": b["name"], "kind": "baseline", "num_frames": b["num_frames"],
                         "horizon_ms": b["horizon_ms"], "seed": 0, "acc": b["acc"], "n_test": b["n"]})
    if not rows:
        raise SystemExit(f"no finished runs under {cfg['out_dir']}")
    df = pd.DataFrame(rows)
    return (df.groupby(["kind", "method", "num_frames", "horizon_ms"])
            .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), seeds=("seed", "nunique"), n_test=("n_test", "first"))
            .reset_index().fillna({"acc_std": 0.0}))


def write_tables(df: pd.DataFrame, out: Path) -> None:
    df.to_csv(out / "summary.csv", index=False, float_format="%.4f")
    lines = ["# Results", "", "Test top-1 accuracy (%), mean ± std over seeds. Rows: frames observed. Columns: time before contact.", ""]
    for (kind, method), g in df.groupby(["kind", "method"], sort=False):
        cell = g.assign(cell=[f"{100 * m:.1f}" + (f" ± {100 * s:.1f}" if n > 1 else "")
                              for m, s, n in zip(g.acc_mean, g.acc_std, g.seeds)])
        table = cell.pivot(index="num_frames", columns="horizon_ms", values="cell").fillna("-")
        lines += [f"## {method} ({kind})", "", "| frames | " + " | ".join(f"{h} ms" for h in table.columns) + " |",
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


def plot(df: pd.DataFrame, x: str, panel: str, xlabel: str, panel_title: str, path: Path) -> None:
    panels = sorted(df[panel].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 0.6, 3.9), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    ticks = sorted(df[x].unique())
    pos = {v: i for i, v in enumerate(ticks)}  # evenly spaced categories (budgets double each step)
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
        ax.set_xticks(range(len(ticks)), [str(t) for t in ticks])
        ax.set_xlabel(xlabel, color=INK, fontsize=10)
        ax.set_title(panel_title.format(p), color=INK, fontsize=10, loc="left")
    axes[0][0].set_ylabel("Test accuracy (%)", color=INK, fontsize=10)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    cfg = load_config(sys.argv[1:])
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df = load(cfg)
    write_tables(df, out)
    plot(df, "num_frames", "horizon_ms", "Frames observed", "{} ms before contact", out / "accuracy_vs_frames.png")
    plot(df, "horizon_ms", "num_frames", "Time before contact (ms)", "{} frame(s)", out / "accuracy_vs_horizon.png")
    print((out / "summary.md").read_text())
    print(f"tables and figures written to {out}/")


if __name__ == "__main__":
    main()
