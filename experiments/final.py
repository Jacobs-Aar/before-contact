"""Train fixed configurations on all training subjects and report the two test sets.

    PYTHONPATH=experiments python experiments/final.py <generation> <config-set>

Writes results/<generation>/{summary.md, summary.json, probs_*.npz, accuracy_hard_test.png} and
copies the table and figure to notes/results/<generation>/.

Nothing here is used to choose between ideas; configurations are fixed on the development folds
first (see before_contact/dev.py).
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
from before_contact import stream
from before_contact.stream import PROGRESS

SEEDS = (0, 1, 2)
TARGETS = {0.2: 35, 0.3: 60, 0.5: 80, 0.6: 100}
SENSORS = {"wb2d": "one RGB camera", "depth3d": "one RGB-D camera", "tri3d": "two RGB cameras",
           "gt2d": "dataset hand annotation, 2D (ceiling)", "gt3d": "dataset hand annotation, 3D (ceiling)"}
COLORS = ["#2a78d6", "#1baf7a", "#eb6834", "#6250d6", "#eda100", "#e87ba4", "#52514e", "#898781"]


def layout_test_groups(name: str) -> dict:
    """Layout-only model trained on the dev set, applied to both test sets."""
    def build():
        ds = dataset(name)
        d = dev.dev_part(ds)
        out = {}
        models = [stream.train_model(d, dev.SCENE_HP, s, device=dev.DEVICE) for s in SEEDS]
        for split in ("test", "test_seen"):
            t = ds.subset(ds.split == split)
            p = np.stack([stream.predict(m, t, device=dev.DEVICE)[:, 0] for m in models])
            out[split] = (p.argmax(-1) == t.y).mean(0) > 0.5
        return out
    return dev.cached(f"layout_test_{name}", build)


def run(label: str, name: str, hp: dict, debias: str = "loss") -> dict:
    ds = dataset(name)
    d, _, logp = dev_set(name)
    kw = {}
    if debias == "loss":
        hp = {**hp, "bias_weight": 1.0}
        kw["bias"] = logp
    elif debias == "weights":
        w = 1.0 / np.exp(logp[np.arange(d.M), d.y]).clip(0.05)
        kw["weights"] = w / w.mean()
    groups = layout_test_groups(name)
    models = [stream.train_model(d, hp, s, device=dev.DEVICE, **kw) for s in SEEDS]
    res = {"label": label, "dataset": name, "sensor": SENSORS.get(name, name), "hp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in hp.items()},
           "debias": debias}
    probs = {}
    for split in ("test", "test_seen"):
        t = ds.subset(ds.split == split)
        prob = np.stack([stream.predict(m, t, device=dev.DEVICE) for m in models])
        probs[split] = prob
        corr = np.stack([stream.correct_at_progress(p, t) for p in prob])              # [seeds, M, 9]
        ens = stream.correct_at_progress(np.exp(np.log(prob.clip(1e-9)).mean(0)), t)    # seeds averaged into one model
        g = groups[split]
        res[split] = {"n": int(t.M), "n_predictable": int(g.sum()), "n_hard": int((~g).sum()),
                      "all": corr.mean((0, 1)).tolist(), "all_std": corr.mean(1).std(0).tolist(),
                      "predictable": corr[:, g].mean((0, 1)).tolist(), "hard": corr[:, ~g].mean((0, 1)).tolist(),
                      "hard_std": corr[:, ~g].mean(1).std(0).tolist(),
                      "ens_all": ens.mean(0).tolist(), "ens_hard": ens[~g].mean(0).tolist(), "ens_predictable": ens[g].mean(0).tolist()}
    return res, probs


def table(results: list[dict], split: str, title: str) -> list[str]:
    head = "| input | training / features | samples | " + " | ".join(f"{100 * q:.0f}%" for q in PROGRESS) + " |"
    lines = [f"## {title}", "", head, "|---|---|---|" + "---|" * len(PROGRESS)]
    for r in results:
        s = r[split]
        for key, name in (("all", f"all ({s['n']})"), ("predictable", f"predictable ({s['n_predictable']})"), ("hard", f"hard ({s['n_hard']})"),
                          ("ens_hard", "hard, 3 seeds averaged")):
            cells = [f"{100 * v:.1f}" for v in s[key]]
            if key in ("all", "hard"):
                cells = [f"{c} ± {100 * e:.1f}" for c, e in zip(cells, s[key + "_std"])]
            lines.append(f"| {r['sensor']} | {r['label']} | {name} | " + " | ".join(cells) + " |")
    return lines + [""]


def figure(results: list[dict], path: Path, key: str = "hard", title: str = "Hard samples (layout alone predicts wrongly), unseen subjects") -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    x = [100 * q for q in PROGRESS]
    for i, r in enumerate(results):
        ax.plot(x, [100 * v for v in r["test"][key]], color=COLORS[i % len(COLORS)], linewidth=2, marker="o", markersize=5,
                markeredgecolor="#fcfcfb", label=f"{r['sensor']}: {r['label']}")
    ax.scatter([100 * q for q in TARGETS], list(TARGETS.values()), marker="*", s=130, color="#0b0b0b", zorder=5, label="target")
    ax.axhline(26, color="#898781", linestyle=(0, (6, 3, 1, 3)), linewidth=1.2, label="chance")
    ax.set_xlabel("Reach completed (%)"); ax.set_ylabel("Accuracy (%)"); ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylim(15, 102); ax.grid(axis="y", color="#e1e0d9", linewidth=0.8); ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, colors="#898781")
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04 + 0.035 * ((len(results) + 3) // 2), 1, 1))
    fig.savefig(path, dpi=180); plt.close(fig)


def main(gen: str, configs: list[tuple]) -> None:
    out = Path("results") / gen
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for cfg in configs:
        label, name, hp = cfg[:3]
        debias = cfg[3] if len(cfg) > 3 else "loss"
        r, probs = run(label, name, hp, debias)
        results.append(r)
        np.savez_compressed(out / f"probs_{len(results):02d}.npz", **probs)
        print(f"{r['sensor']} | {label}\n    all   " + " ".join(f"{100 * v:5.1f}" for v in r["test"]["all"]) + "\n    hard  " +
              " ".join(f"{100 * v:5.1f}" for v in r["test"]["hard"]) + "\n    pred. " + " ".join(f"{100 * v:5.1f}" for v in r["test"]["predictable"]), flush=True)
    (out / "summary.json").write_text(json.dumps(results, indent=1))
    lines = [f"# Results: {gen}", "", "Top-1 accuracy (%) at each reach completion; mean ± std over 3 seeds. \"Hard\" = samples where the "
             "layout-only model picks the wrong object.", ""]
    lines += table(results, "test", "Unseen subjects") + table(results, "test_seen", "Seen subjects, unseen recordings")
    (out / "summary.md").write_text("\n".join(lines))
    figure(results, out / "accuracy_hard_test.png")
    figure(results, out / "accuracy_all_test.png", "all", "All samples, unseen subjects")
    notes = Path("notes/results") / gen
    notes.mkdir(parents=True, exist_ok=True)
    for f in ("summary.md", "accuracy_hard_test.png", "accuracy_all_test.png", "summary.json"):
        shutil.copy(out / f, notes / f)
    print(f"written to {out}/ and {notes}/")


if __name__ == "__main__":
    import configs_final
    main(sys.argv[1], getattr(configs_final, sys.argv[2]))
