"""Every figure for the report and the slides, rebuilt from saved results (no training).

    PYTHONPATH=experiments python experiments/figures.py <generation>

Writes docs/figures/<name>.png (300 dpi) and .pdf for each figure and docs/figures/index.md with a
caption and the source of every figure. Final-result figures read results/<generation>/; the
figures that tell how the project got there read the development log (results/dev/log.jsonl), the
earlier generations (notes/results/g*/) and the v1 baseline (results/v1/).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evalkit as ek
from before_contact import dexycb
from before_contact.stream import PROGRESS

OUT = Path("docs/figures")
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#6b6a66", "#e4e3dd", "#ffffff"
BLUE, GREEN, ORANGE, PURPLE, YELLOW, GREY = "#2a78d6", "#1baf7a", "#eb6834", "#6250d6", "#eda100", "#8a8984"
SENSOR = {"one RGB camera": BLUE, "one RGB-D camera": GREEN, "two RGB cameras": ORANGE, "ceiling: dataset hand annotation": GREY, "no person": GREY}
METHOD_COLOR = {"resample": INK, "loss": PURPLE, "weights": YELLOW, "none": GREY}
METHOD_SHORT = {"resample": "resampled distractors", "loss": "layout model in the loss", "weights": "inverse-layout weights", "none": "no remedy"}
TARGETS = {20: 35, 30: 60, 50: 80, 60: 100}
X = [100 * q for q in PROGRESS]
HEAD = ("rgb_2d_lift", "rgbd_all", "two_tri_2d")          # the main row of each sensor set-up
CAPTIONS: list[tuple[str, str, str]] = []                  # (file, caption, source)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "pdf.fonttype": 42})


def style(ax, xlabel: str | None = None, ylabel: str | None = "Accuracy (%)", ylim=(0, 102)) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)


def save(fig, name: str, caption: str, source: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    CAPTIONS.append((name, caption, source))
    print(name, flush=True)


def line(ax, y, color, label, lo=None, hi=None, x=X, **kw) -> None:
    kw = {"linewidth": 2, "marker": "o", "markersize": 4.5, "markeredgecolor": SURFACE, "markeredgewidth": 0.8, **kw}
    if lo is not None:
        ax.fill_between(x, 100 * np.asarray(lo), 100 * np.asarray(hi), color=color, alpha=0.14, linewidth=0)
    ax.plot(x, 100 * np.asarray(y), color=color, label=label, **kw)


def chance_line(ax, value: float, label: str = "chance") -> None:
    ax.axhline(100 * value, color=MUTED, linestyle=(0, (5, 3)), linewidth=1, label=label, zorder=1)


def targets(ax) -> None:
    ax.scatter(list(TARGETS), list(TARGETS.values()), marker="*", s=110, color=INK, zorder=5, label="project target", edgecolors=SURFACE, linewidths=0.6)


AXIS_LABEL = {"onset": "Reach completed (%)  —  0% = hand starts to move, 100% = contact",
              "recording": "Recording completed (%)  —  0% = first recorded frame, 100% = contact"}


class Final:
    def __init__(self, gen: str):
        d = json.loads((Path("results") / gen / "summary.json").read_text())
        self.gen, self.meta = gen, d["meta"]
        self.rows = {(r["split"], r["method"], r["id"]): r for r in d["rows"]}
        self._ctx, self._p = {}, {}

    def row(self, rid: str, method: str = ek.HEADLINE, split: str = "test") -> dict:
        return self.rows[(split, method, rid)]

    def ctx(self, split: str = "test") -> ek.Context:
        if split not in self._ctx:
            self._ctx[split] = ek.Context(split)
        return self._ctx[split]

    def probs(self, method: str = ek.HEADLINE, split: str = "test") -> dict:
        """{row id: (probabilities [seeds, M, T, 5], level)}"""
        if (method, split) not in self._p:
            ctx = self.ctx(split)
            self._p[(method, split)] = {rid: (p, level) for rid, _, _, p, level in ek.rows(ek.load_probs(self.gen, method, split), ctx)}
        return self._p[(method, split)]

    def chance(self, level: str = "cam", group: str = "all", split: str = "test") -> float:
        ds, g, _, _ = self.ctx(split).view(level)
        m = {"all": np.ones(ds.M, bool), "hard": ~g, "predictable": g}[group]
        return float((1 / ds.omask[m].sum(1)).mean())


def nice(r: dict) -> str:
    return f"{r['sensor']}: {r['label']}"


# ============================================================================ final results
def fig_headline(F: Final) -> None:
    for group, title in (("hard", "Unseen subjects, hard samples (object layout alone picks the wrong object)"), ("all", "Unseen subjects, all samples")):
        for axis in ("onset", "recording"):
            fig, ax = plt.subplots(figsize=(7.2, 4.3))
            for rid in HEAD:
                r = F.row(rid); s = r[axis][group]
                line(ax, s["mean"], SENSOR[r["sensor"]], nice(r), s["lo"], s["hi"])
            c = F.row("gt_3d")[axis][group]
            line(ax, c["mean"], GREY, "ceiling: dataset 3D hand annotation, one camera", linestyle=(0, (4, 2)), marker=None, linewidth=1.5)
            if group == "all":
                lay = F.row("layout_cam", "none")[axis][group]
                line(ax, lay["mean"], GREY, "object layout only (no person)", linestyle=(0, (1, 2)), marker=None, linewidth=1.5)
            chance_line(ax, F.chance(group=group))
            if group == "hard":
                targets(ax)
            style(ax, AXIS_LABEL[axis], ylim=(15, 102)); ax.set_title(title); ax.set_xticks(X)
            fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17))
            n = F.row("rgbd_all")["n"][group], F.row("two_tri_2d")["n"][group]
            save(fig, f"final_headline_{group}_{axis}",
                 f"Main result. Top-1 accuracy over the candidate objects against reach completion ({'from motion onset' if axis == 'onset' else 'from the first recorded frame'}), "
                 f"unseen subjects, {group} samples ({n[0]} camera samples / {n[1]} recordings). Lines: mean of {len(F.meta['seeds'])} seeds; bands: 95% interval from resampling recordings. "
                 "Bias remedy: layout model in the loss." + (" Stars: the targets set at the start of the project." if group == "hard" else ""),
                 f"results/{F.gen}/summary.json")


def fig_predictable_vs_hard(F: Final) -> None:
    """The test of whether the model learned the layout: the same model on predictable, hard and all samples."""
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), sharey=True)
    for ax, rid in zip(axes, HEAD):
        r = F.row(rid); c = SENSOR[r["sensor"]]; o = r["onset"]
        line(ax, o["hard"]["mean"], c, f"hard samples ({r['n']['hard']})", o["hard"]["lo"], o["hard"]["hi"])
        line(ax, o["predictable"]["mean"], c, f"predictable samples ({r['n']['predictable']})", o["predictable"]["lo"], o["predictable"]["hi"], linestyle=(0, (4, 2)), alpha=0.8)
        line(ax, o["all"]["mean"], INK, "all samples", marker=None, linewidth=1.2)
        n = F.row(rid.replace("rgb_2d_lift", "rgb_2d").replace("rgbd_all", "rgbd_depth").replace("two_tri_2d", "two_tri"), "none")["onset"]
        line(ax, n["predictable"]["mean"], GREY, "predictable samples, same input trained with no remedy", marker=None, linewidth=1.3, linestyle=(0, (1, 2)))
        chance_line(ax, F.chance(level=r["level"]))
        style(ax, "Reach completed (%), from motion onset", "Accuracy (%)" if ax is axes[0] else None, ylim=(15, 102)); ax.set_title(f"{r['sensor']}\n{r['label']}", fontsize=8.5); ax.set_xticks(X[::2])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7)
    save(fig, "final_predictable_vs_hard", "Did the model learn the table layout? Each panel scores one final model (trained with the layout model in the loss, run on its own at test time) on the samples where "
         "the layout points at the target (predictable, dashed), where it points elsewhere (hard, solid) and on all samples (black). Bands: 95% interval over recordings. A model that reads the person scores alike on both groups. "
         "The grey dotted line is what a model trained with no remedy scores on predictable samples. The two groups agree from about 30% of the reach; in the first tenth a difference remains.",
         f"results/{F.gen}/summary.json")


def fig_all_rows(F: Final) -> None:
    order = ("rgb_2d", "rgb_lift", "rgb_2d_lift", "rgbd_depth", "rgbd_all", "two_tri", "two_tri_2d", "two_all")
    for group in ("hard", "all"):
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
        for ax, sensor in zip(axes, ("one RGB camera", "one RGB-D camera", "two RGB cameras")):
            rows = [F.row(i) for i in order if F.row(i)["sensor"] == sensor]
            for k, r in enumerate(rows):
                last = k == len(rows) - 1
                line(ax, r["onset"][group]["mean"], SENSOR[sensor], r["label"], alpha=1.0 if last else 0.45 + 0.2 * k,
                     linestyle="-" if last or "combined" in r["label"] else (0, (4, 2)), linewidth=2.2 if last else 1.5)
            chance_line(ax, F.chance(group=group))
            style(ax, "Reach completed (%), from motion onset", "Accuracy (%)" if ax is axes[0] else None); ax.set_title(sensor); ax.set_xticks(X[::2])
            ax.legend(loc="lower right", fontsize=7)
        save(fig, f"final_inputs_per_sensor_{group}",
             f"Every input and combination per sensor set-up, unseen subjects, {group} samples, onset axis. The solid line is a combination of the dashed inputs (product of probabilities).",
             f"results/{F.gen}/summary.json")


def fig_axis_and_split(F: Final) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), sharey=True)
    for ax, rid in zip(axes, ("rgbd_all", "two_tri_2d")):
        r = F.row(rid); c = SENSOR[r["sensor"]]
        line(ax, r["onset"]["hard"]["mean"], c, "from motion onset", r["onset"]["hard"]["lo"], r["onset"]["hard"]["hi"])
        line(ax, r["recording"]["hard"]["mean"], c, "from first recorded frame", linestyle=(0, (4, 2)), alpha=0.75)
        style(ax, "Completed (%)", "Accuracy (%)" if ax is axes[0] else None); ax.set_title(r["sensor"]); ax.legend(loc="lower right"); ax.set_xticks(X)
    save(fig, "final_axis_comparison", "The same models scored on the two progress axes (unseen subjects, hard samples). Recordings start before the reach does, "
         "so a given percentage of the recording is earlier in the motion than the same percentage of the reach.", f"results/{F.gen}/summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for ax, rid in zip(axes, HEAD):
        a, b = F.row(rid), F.row(rid, split="test_seen"); c = SENSOR[a["sensor"]]
        line(ax, a["onset"]["all"]["mean"], c, "unseen subjects", a["onset"]["all"]["lo"], a["onset"]["all"]["hi"])
        line(ax, b["onset"]["all"]["mean"], c, "seen subjects, unseen recordings", linestyle=(0, (4, 2)), alpha=0.75)
        style(ax, "Reach completed (%), from motion onset", "Accuracy (%)" if ax is axes[0] else None); ax.set_title(a["sensor"]); ax.legend(loc="lower right"); ax.set_xticks(X[::2])
    save(fig, "final_seen_vs_unseen", "Generalisation to new people: unseen subjects against held-out recordings of training subjects (all samples, onset axis).",
         f"results/{F.gen}/summary.json")


def fig_targets(F: Final) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    marks = [20, 30, 50, 60]
    w = 0.2
    for k, rid in enumerate(HEAD):
        r = F.row(rid); s = r["onset"]["hard"]
        idx = [X.index(m) for m in marks]
        y = [100 * s["mean"][i] for i in idx]
        err = [[y[j] - 100 * s["lo"][i] for j, i in enumerate(idx)], [100 * s["hi"][i] - y[j] for j, i in enumerate(idx)]]
        xs = np.arange(len(marks)) + (k - 1) * (w + 0.02)
        ax.bar(xs, y, width=w, color=SENSOR[r["sensor"]], label=r["sensor"], yerr=err, error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
        for x0, v in zip(xs, y):
            ax.text(x0, 2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
    for j, m in enumerate(marks):
        ax.plot([j - 0.36, j + 0.36], [TARGETS[m]] * 2, color=INK, linewidth=1.6, label="project target" if j == 0 else None)
    ax.set_xticks(range(len(marks))); ax.set_xticklabels([f"{m}% of the reach" for m in marks])
    style(ax, None); ax.set_title("Against the targets: unseen subjects, hard samples"); ax.legend(loc="upper left", ncol=2)
    save(fig, "final_vs_targets", "Accuracy on hard samples at the four reach completions for which targets were set (onset axis; whiskers: 95% interval over recordings).",
         f"results/{F.gen}/summary.json")


def fig_ceiling(F: Final) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for rid, color, lab, st in (("rgb_2d", BLUE, "one RGB camera: estimated 2D keypoints", "-"), ("gt_2d", BLUE, "dataset 2D hand annotation", (0, (4, 2))),
                                ("rgbd_depth", GREEN, "one RGB-D camera: keypoints lifted with depth", "-"), ("two_tri", ORANGE, "two RGB cameras: triangulated keypoints", "-"),
                                ("gt_3d", GREY, "dataset 3D hand annotation (one camera frame)", (0, (4, 2)))):
        line(ax, F.row(rid)["onset"]["hard"]["mean"], color, lab, linestyle=st)
    chance_line(ax, F.chance(group="hard")); style(ax, AXIS_LABEL["onset"]); ax.set_xticks(X)
    ax.set_title("Estimated keypoints against the dataset's hand annotation (hard samples)")
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.17))
    save(fig, "final_estimated_vs_annotation", "Single inputs against the dataset's own hand annotation used as the model input (dashed). In 2D the estimated keypoints match the annotation; "
         "the gap that remains is between 2D and 3D. Note the annotation covers one hand and only frames where it is inside the capture volume, while the estimator sees both arms from the first frame.",
         f"results/{F.gen}/summary.json")


# ---------------------------------------------------------------------------- bias
def fig_bias(F: Final) -> None:
    sensors = (("rgb_2d", "one RGB camera, 2D"), ("rgbd_depth", "one RGB-D camera, depth lift"), ("two_tri", "two RGB cameras, triangulated"))
    fig, axes = plt.subplots(3, 4, figsize=(12.2, 8.2), sharex=True, sharey=True)
    for i, (rid, sname) in enumerate(sensors):
        for j, method in enumerate(("none", "weights", "loss", "resample")):
            ax, r = axes[i, j], F.row(rid, method)
            c = SENSOR[r["sensor"]]
            line(ax, r["onset"]["predictable"]["mean"], c, "predictable samples", linestyle=(0, (4, 2)), alpha=0.8)
            line(ax, r["onset"]["hard"]["mean"], c, "hard samples", r["onset"]["hard"]["lo"], r["onset"]["hard"]["hi"])
            ax.fill_between(X, 100 * np.array(r["onset"]["hard"]["mean"]), 100 * np.array(r["onset"]["predictable"]["mean"]), color=c, alpha=0.07, linewidth=0)
            style(ax, "Reach completed (%)" if i == 2 else None, "Accuracy (%)" if j == 0 else None)
            ax.set_title(f"{sname}\n{METHOD_SHORT[method]}", fontsize=8.5); ax.set_xticks(X[::2])
            if i == 0 and j == 0:
                ax.legend(loc="lower right")
    save(fig, "bias_predictable_vs_hard_grid", "Layout bias and its remedies. Each panel shows one input trained with one remedy, scored on the samples a layout-only model gets right "
         "(predictable, dashed) and wrong (hard, solid; band: 95% interval). A model that reads the person, not the table, scores alike on both: the shaded gap should close. "
         "Unseen subjects, onset axis.", f"results/{F.gen}/summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    for ax, (rid, sname) in zip(axes, sensors):
        for method in ("none", "weights", "loss", "resample"):
            r = F.row(rid, method)
            line(ax, r["onset"]["hard"]["mean"], METHOD_COLOR[method], METHOD_SHORT[method], linestyle=(0, (4, 2)) if method == "none" else "-")
        chance_line(ax, F.chance(level=F.row(rid)["level"], group="hard"))
        style(ax, "Reach completed (%), from motion onset", "Accuracy (%)" if ax is axes[0] else None); ax.set_title(sname); ax.set_xticks(X[::2])
    axes[0].legend(loc="upper left")
    save(fig, "bias_hard_by_method", "Hard-sample accuracy of each bias remedy for the three single inputs (unseen subjects, onset axis).", f"results/{F.gen}/summary.json")

    # predictable-minus-hard gap, averaged over 10-60% of the reach, with a paired interval over recordings
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    early = slice(0, 6)
    ctx = F.ctx()
    table = []
    for j, method in enumerate(("none", "weights", "loss", "resample")):
        P = F.probs(method)
        for i, (rid, sname) in enumerate(sensors):
            p, level = P[rid]
            ds, g, on, cluster = ctx.view(level)
            c = ek.credit(p, ds, ek.cut_onset(ds.length, on)).mean(0)[:, early].mean(1)       # [M]
            rng = np.random.default_rng(0)
            R = cluster.max() + 1
            cnt = rng.multinomial(R, np.full(R, 1 / R), size=2000)[:, cluster]
            gap = (cnt * g) @ c / (cnt * g).sum(1) - (cnt * ~g) @ c / (cnt * ~g).sum(1)
            mean = c[g].mean() - c[~g].mean()
            lo, hi = np.percentile(gap, [2.5, 97.5])
            x0 = j + (i - 1) * 0.24
            ax.bar(x0, 100 * mean, width=0.22, color=SENSOR[F.row(rid)["sensor"]], label=sname if j == 0 else None,
                   yerr=[[100 * (mean - lo)], [100 * (hi - mean)]], error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
            table.append((METHOD_SHORT[method], sname, 100 * mean, 100 * lo, 100 * hi))
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(["no remedy", "inverse-layout\nweights", "layout model\nin the loss", "resampled\ndistractors"])
    style(ax, None, "Predictable minus hard accuracy (points)", ylim=None); ax.set_title("How much of the layout bias is left (mean over 10-60% of the reach)"); ax.legend()
    save(fig, "bias_gap_summary", "Residual layout bias: accuracy on predictable samples minus accuracy on hard samples, averaged over 10-60% of the reach "
         "(unseen subjects; whiskers: 95% interval over recordings). Zero means the model does no better where the layout gives the answer away.", f"results/{F.gen}/summary.json")
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    with open(OUT / "tables" / "bias_gap.csv", "w", newline="") as f:
        csv.writer(f).writerows([("remedy", "input", "gap_points", "lo", "hi")] + [(a, b, f"{c:.1f}", f"{d:.1f}", f"{e:.1f}") for a, b, c, d, e in table])


def fig_layout_positions(F: Final) -> None:
    """Where targets and distractors sit in the image of camera 1: the bias itself."""
    from common import dataset
    ds = dataset("wb2d")
    m = np.isin(ds.split, ("train", "val")) & np.array([k.split("/")[0] == ds.key[0].split("/")[0] for k in ds.key])
    obj, om, y = ds.obj[m], ds.omask[m], ds.y[m]
    is_t = np.zeros_like(om); is_t[np.arange(len(y)), y] = True
    to_px = lambda p: p * (dexycb.IMG_W / 2) + np.array([dexycb.IMG_W / 2, dexycb.IMG_H / 2])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True)
    for ax, mask, title, c in ((axes[0], is_t, "Targets", ORANGE), (axes[1], om & ~is_t, "Other objects on the table", BLUE)):
        p = to_px(obj[mask])
        ax.scatter(p[:, 0], p[:, 1], s=7, color=c, alpha=0.35, linewidths=0)
        ax.set_xlim(0, dexycb.IMG_W); ax.set_ylim(dexycb.IMG_H, 0); ax.set_aspect("equal"); ax.set_title(f"{title} (n = {int(mask.sum())})")
        ax.set_xlabel("image x (pixels)"); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    axes[0].set_ylabel("image y (pixels)")
    save(fig, "bias_object_positions", "The layout bias in the data: image positions of the object that is grasped (left) and of the other objects (right), training subjects, camera 1. "
         "Targets sit in a narrower region, so position alone identifies the target more often than chance.", "data/cache/wb2d.pkl")
    lay, ch = F.row("layout_cam", "none")["onset"]["all"]["mean"][0], F.chance()
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    vals = [100 * ch, 100 * lay]
    ax.bar(["chance", "object layout only\n(no person in the input)"], vals, color=[GREY, PURPLE], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontweight="bold")
    style(ax, None, "Accuracy (%)", ylim=(0, 100)); ax.set_title("What the table alone gives away (unseen subjects)")
    save(fig, "bias_layout_only_accuracy", "A model that sees only where the objects are, and nothing of the person, against chance (unseen subjects, all samples).", f"results/{F.gen}/summary.json")


# ---------------------------------------------------------------------------- time
def fig_premotion(F: Final) -> None:
    ctx, P = F.ctx(), F.probs()
    ks = np.arange(-15, 31)
    lay = ek.load_probs(F.gen, "none", "test", ("layout_cam",))["layout_cam"]
    for group in ("all", "hard"):
        fig, (ax, an) = plt.subplots(2, 1, figsize=(7.6, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.08))
        rows_out = []
        for rid in HEAD:
            p, level = P[rid]
            ds, g, on, _ = ctx.view(level)
            m0 = np.ones(ds.M, bool) if group == "all" else ~g
            acc, n = [], []
            for k in ks:
                t = on + k
                ok = m0 & (t >= 0) & (t < ds.length)
                c = ek.credit(p[:, ok], ds.subset(ok), t[ok][:, None])[..., 0] if ok.sum() else np.zeros(1)
                acc.append(c.mean() if ok.sum() >= 25 else np.nan); n.append(int(ok.sum()))
            r = F.row(rid)
            ax.plot(ks / dexycb.FPS, 100 * np.array(acc), color=SENSOR[r["sensor"]], linewidth=2, label=nice(r))
            rows_out.append((r["sensor"], acc, n))
            if rid == "rgbd_all":
                an.bar(ks / dexycb.FPS, n, width=0.9 / dexycb.FPS, color=GREY)
        ds, g, on, _ = ctx.view("cam")
        if group == "all":
            ax.axhline(100 * ek.credit(lay, ds, np.zeros((ds.M, 1), int)).mean(), color=GREY, linestyle=(0, (1, 2)), linewidth=1.5, label="object layout only (no person)")
        chance_line(ax, F.chance(group=group))
        ax.axvline(0, color=INK, linewidth=0.8); ax.text(-0.012, 97, "hand starts to move", fontsize=8, color=INK, va="top", ha="right")
        ax.axvspan(ks[0] / dexycb.FPS, 0, color=GRID, alpha=0.45, linewidth=0)
        style(ax, None); ax.set_title(f"Before and after the hand starts to move (unseen subjects, {group} samples)"); fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5)
        style(an, "Time relative to motion onset (s)", "camera samples\nwith a frame", ylim=None)
        save(fig, f"time_before_motion_{group}", f"Is there anything to read before the hand moves? Accuracy at fixed times relative to motion onset (unseen subjects, {group} samples, "
             "bias remedy: layout model in the loss). Lower panel: number of camera samples that have a recorded frame at that time; three quarters of the recordings start with the hand already moving, "
             "so the part before onset rests on few samples and points with fewer than 25 are omitted.", f"results/{F.gen}/probs_*_{ek.HEADLINE}.npz")
        with open(OUT / "tables" / f"before_motion_{group}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["seconds_from_onset"] + [f"{s} accuracy" for s, _, _ in rows_out] + [f"{s} n" for s, _, _ in rows_out])
            for i, k in enumerate(ks):
                w.writerow([f"{k / dexycb.FPS:.3f}"] + [f"{100 * a[i]:.1f}" for _, a, _ in rows_out] + [n[i] for _, _, n in rows_out])


def fig_time_to_contact(F: Final) -> None:
    ctx, P = F.ctx(), F.probs()
    ks = np.arange(1, 46)
    for group in ("hard", "all"):
        fig, ax = plt.subplots(figsize=(7.2, 4.1))
        for rid in HEAD:
            p, level = P[rid]
            ds, g, on, _ = ctx.view(level)
            m0 = ~g if group == "hard" else np.ones(ds.M, bool)
            acc = []
            for k in ks:
                ok = m0 & (ds.length - k >= on)          # only frames at or after motion onset
                c = ek.credit(p[:, ok], ds.subset(ok), (ds.length - k)[ok][:, None])[..., 0]
                acc.append(c.mean() if ok.sum() >= 15 else np.nan)
            r = F.row(rid)
            ax.plot(-ks / dexycb.FPS, 100 * np.array(acc), color=SENSOR[r["sensor"]], linewidth=2, label=nice(r))
        chance_line(ax, F.chance(group=group))
        style(ax, "Time before contact (s)"); ax.set_title(f"How long before contact is the target known? (unseen subjects, {group} samples)")
        ax.legend(loc="upper left", fontsize=7.5)
        save(fig, f"time_before_contact_{group}", f"Accuracy against time remaining until contact, counting only frames after motion onset (unseen subjects, {group} samples). "
             "Points resting on fewer than 15 samples are omitted. The median reach lasts about 0.7 s from onset to contact.", f"results/{F.gen}/probs_*_{ek.HEADLINE}.npz")


def fig_settled(F: Final) -> None:
    ctx, P = F.ctx(), F.probs()
    grid = np.linspace(0, 0.99, 100)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, group in zip(axes, ("hard", "all")):
        for rid in HEAD:
            p, level = P[rid]
            ds, g, on, _ = ctx.view(level)
            pm = ek.gm(*p)
            s = np.ones(ds.M)
            for i in range(ds.M):
                ok = pm[i, on[i]: ds.length[i], : ds.omask[i].sum()].argmax(-1) == ds.y[i]
                wrong = np.flatnonzero(~ok)
                s[i] = 0.0 if len(wrong) == 0 else (wrong[-1] + 1) / max(1, len(ok))
            m = ~g if group == "hard" else np.ones(ds.M, bool)
            r = F.row(rid)
            ax.plot(100 * grid, [100 * (s[m] <= q).mean() for q in grid], color=SENSOR[r["sensor"]], linewidth=2, label=r["sensor"])
        style(ax, "Reach completed (%), from motion onset", "Recordings decided for good (%)" if ax is axes[0] else None)
        ax.set_title(f"{group.capitalize()} samples"); ax.legend(loc="upper left")
    save(fig, "time_decided_for_good", "Share of reaches for which the prediction is correct and never changes again, against reach completion (seeds combined into one model; unseen subjects). "
         "This is stricter than accuracy at a moment: a model that flickers between objects is not counted until it settles. Reaches still wrong at the last frame before contact never count, so the curve ends below 100%.", f"results/{F.gen}/probs_*_{ek.HEADLINE}.npz")


def fig_onset_stats(F: Final) -> None:
    from common import dataset
    ds = dataset("wb2d")
    from g11_onset import onset_frames
    on = onset_frames(ds)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    axes[0].hist(100 * on / ds.length, bins=np.arange(0, 101, 5), color=BLUE, edgecolor=SURFACE, linewidth=1)
    style(axes[0], "Motion onset, as % of the recording up to contact", "Camera samples", ylim=None); axes[0].set_title("Where in the recording the reach starts")
    axes[1].hist(on / dexycb.FPS, bins=np.arange(0, 1.55, 0.1), color=BLUE, edgecolor=SURFACE, linewidth=1)
    style(axes[1], "Recorded time before motion onset (s)", None, ylim=None); axes[1].set_title("Stillness recorded before the reach")
    axes[2].hist((ds.length - on) / dexycb.FPS, bins=np.arange(0, 2.05, 0.1), color=BLUE, edgecolor=SURFACE, linewidth=1)
    style(axes[2], "Motion onset to contact (s)", None, ylim=None); axes[2].set_title("Duration of the reach")
    q = np.percentile(100 * on / ds.length, [25, 50, 75]); d = np.median((ds.length - on) / dexycb.FPS)
    save(fig, "data_motion_onset", f"Motion onset in the data (all {ds.M} camera samples). The reach starts at a median of {q[1]:.0f}% of the recording-to-contact timeline "
         f"(quartiles {q[0]:.0f}-{q[2]:.0f}%); median duration from onset to contact {d:.2f} s. Onset: the last frame before the hand's peak speed at which it is slower than 10% of that peak.",
         "data/cache/wb2d.pkl, experiments/g11_onset.py")


def fig_breakdowns(F: Final) -> None:
    ctx, P = F.ctx(), F.probs()
    from common import recs
    from before_contact import stream
    i50 = PROGRESS.index(0.5)
    # by number of candidates
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax = axes[0]
    for k, rid in enumerate(HEAD):
        p, level = P[rid]
        ds, g, on, _ = ctx.view(level)
        c = ek.credit(p, ds, ek.cut_onset(ds.length, on)).mean(0)[:, i50]
        n = ds.omask.sum(1)
        vals = [100 * c[n == v].mean() for v in (3, 4, 5)]
        ax.bar(np.arange(3) + (k - 1) * 0.26, vals, width=0.24, color=SENSOR[F.row(rid)["sensor"]], label=F.row(rid)["sensor"])
        if k == 1:
            ax.set_xticks(range(3)); ax.set_xticklabels([f"{v} objects\n(n = {int((n == v).sum())})" for v in (3, 4, 5)])
    for j, v in enumerate((3, 4, 5)):
        ax.plot([j - 0.4, j + 0.4], [100 / v] * 2, color=MUTED, linestyle=(0, (5, 3)), linewidth=1, label="chance" if j == 0 else None)
    style(ax, None); ax.set_title("By number of objects on the table (50% of the reach)"); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.legend(loc="upper right", fontsize=7.5, ncol=2)
    # by target object
    ax = axes[1]
    p, level = P["rgbd_all"]
    ds, g, on, _ = ctx.view(level)
    c = ek.credit(p, ds, ek.cut_onset(ds.length, on)).mean(0)[:, i50]
    cls = ds.ocls[np.arange(ds.M), ds.y]
    names = {int(v): dexycb.YCB_CLASSES[int(v)].split("_", 1)[1].replace("_", " ") for v in np.unique(cls)}
    vals = sorted(((100 * c[cls == v].mean(), names[v], int((cls == v).sum())) for v in names), reverse=True)
    ax.barh([f"{n} ({k})" for _, n, k in vals], [v for v, _, _ in vals], color=GREEN, height=0.7)
    ax.invert_yaxis(); ax.tick_params(labelsize=6.5, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.set_xlim(0, 100)
    ax.set_xlabel("Accuracy (%) at 50% of the reach"); ax.set_title("By target object, one RGB-D camera (n in brackets)")
    save(fig, "final_breakdowns", "Accuracy at half-reach broken down by the number of candidate objects (left) and by which object is the target (right, one RGB-D camera). "
         "Unseen subjects, all samples; per-object counts are small.", f"results/{F.gen}/probs_*_{ek.HEADLINE}.npz")


def fig_calibration(F: Final) -> None:
    ctx, P = F.ctx(), F.probs()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    bins = np.linspace(0.2, 1.0, 9)
    for rid in HEAD:
        p, level = P[rid]
        ds, g, on, _ = ctx.view(level)
        pm = ek.gm(*p); pm = pm / pm.sum(-1, keepdims=True)
        cut = ek.cut_onset(ds.length, on)
        conf, hit = [], []
        for j in range(cut.shape[1]):
            q = pm[np.arange(ds.M), cut[:, j]]
            conf.append(q.max(-1)); hit.append(q.argmax(-1) == ds.y)
        conf, hit = np.concatenate(conf), np.concatenate(hit)
        b = np.digitize(conf, bins) - 1
        xs = [conf[b == k].mean() for k in range(len(bins) - 1) if (b == k).sum() >= 20]
        ys = [hit[b == k].mean() for k in range(len(bins) - 1) if (b == k).sum() >= 20]
        c = SENSOR[F.row(rid)["sensor"]]
        axes[0].plot(100 * np.array(xs), 100 * np.array(ys), color=c, linewidth=2, marker="o", markersize=4.5, markeredgecolor=SURFACE, label=F.row(rid)["sensor"])
        axes[1].plot(X, [100 * pm[np.arange(ds.M), cut[:, j]].max(-1).mean() for j in range(cut.shape[1])], color=c, linewidth=2, label=F.row(rid)["sensor"])
    axes[0].plot([20, 100], [20, 100], color=MUTED, linestyle=(0, (5, 3)), linewidth=1, label="perfectly calibrated")
    style(axes[0], "Model's confidence in its top choice (%)", "How often that choice is right (%)"); axes[0].set_title("Is the confidence trustworthy?"); axes[0].legend(loc="upper left")
    style(axes[1], "Reach completed (%), from motion onset", "Mean confidence in the top choice (%)"); axes[1].set_title("Confidence grows as the reach unfolds"); axes[1].set_xticks(X)
    save(fig, "final_confidence", "Left: reliability of the predicted probability (all nine reach completions pooled, unseen subjects, seeds combined). Right: mean confidence against reach completion. "
         "Combined rows multiply their members' probabilities and are renormalised.", f"results/{F.gen}/probs_*_{ek.HEADLINE}.npz")


# ============================================================================ how we got here
def dev_log() -> list[dict]:
    return [json.loads(l) for l in open("results/dev/log.jsonl")]


def last(log: list[dict], name: str) -> dict:
    return [r for r in log if r["name"] == name][-1]


def fig_v1() -> None:
    rows = list(csv.DictReader(open("results/v1/summary_layout.csv")))
    get = lambda method, subset, k="8": [float(r["acc_mean"]) for r in rows if r["split"] == "test" and r["method"] == method and r["num_frames"] == k and r["subset"] == subset]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, subset in zip(axes, ("predictable", "hard")):
        for method, c, lab in (("arm+hand", PURPLE, "detected arm + dataset hand keypoints"), ("hand", BLUE, "dataset hand keypoints"), ("arm", ORANGE, "detected arm"),
                               ("scene", GREY, "object layout only")):
            line(ax, get(method, subset), c, lab, linestyle=(0, (4, 2)) if method == "scene" else "-")
        chance_line(ax, get("chance", subset, "1")[0])
        style(ax, "Recording completed (%)", "Accuracy (%)" if ax is axes[0] else None); ax.set_title(f"First version: {subset} samples"); ax.set_xticks(X)
    axes[1].legend(loc="upper left", fontsize=7.5)
    save(fig, "journey_v1_layout_bias", "The finding that redirected the project. The first models (8 observed frames, unseen subjects) look strong where the object layout gives the answer away "
         "and are at or below chance early in the reach where it does not: they had learned the table, not the person.", "results/v1/summary_layout.csv")


def fig_journey(F: Final) -> None:
    rows = list(csv.DictReader(open("results/v1/summary_layout.csv")))
    v1 = [float(r["acc_mean"]) for r in rows if r["split"] == "test" and r["method"] == "arm+hand" and r["num_frames"] == "8" and r["subset"] == "hard"]
    gens = {g: json.loads(Path(f"notes/results/{g}/summary.json").read_text()) for g in ("g2", "g4", "g5")}
    pick = lambda d, label: next(r for r in d if r["split"] == "test" and r["label"] == label)["recording"]["hard"]
    stages = ["first\nversion", "streaming model,\nestimated pose,\nbias remedy", "+ sturdier\ndepth lift", "+ augmentation\nstack", "final: 5 seeds,\nall remedies\ncompared"]
    series = {"one RGB camera": ("2D + learned 3D lift (combined)", "rgb_2d_lift"), "one RGB-D camera": ("depth lift + 2D + learned lift (combined)", "rgbd_all"),
              "two RGB cameras": ("triangulated 3D + both cameras' 2D (combined)", "two_tri_2d")}
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2), sharey=True)
    for ax, q in zip(axes, (0.3, 0.5)):
        i = PROGRESS.index(q)
        for sensor, (label, rid) in series.items():
            y = [pick(gens[g], label)[i] for g in ("g2", "g4", "g5")] + [F.row(rid)["recording"]["hard"]["mean"][i]]
            ax.plot(range(1, 5), 100 * np.array(y), color=SENSOR[sensor], linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE, label=sensor)
            ax.plot([0, 1], [100 * v1[i], 100 * y[0]], color=SENSOR[sensor], linewidth=1.2, linestyle=(0, (2, 2)))
        ax.scatter([0], [100 * v1[i]], color=PURPLE, s=45, zorder=4, label="first version")
        ax.axhline(TARGETS[int(100 * q)], color=INK, linewidth=1.2, linestyle=(0, (5, 3)), label="project target")
        ax.set_xticks(range(5)); ax.set_xticklabels(stages, fontsize=7)
        style(ax, None, "Hard-sample accuracy (%)" if ax is axes[0] else None); ax.set_title(f"At {100 * q:.0f}% of the recording")
    axes[0].legend(loc="upper left", fontsize=7.5)
    save(fig, "journey_generations", "Progress across versions: hard-sample accuracy on unseen subjects at 30% and 50% of the recording-to-contact timeline (the axis the first version was scored on). "
         "The first version used a fixed number of frames and the dataset's hand annotation; every later point uses estimated keypoints only. Earlier versions: 3 seeds, layout model in the loss.",
         "results/v1/summary_layout.csv, notes/results/g{2,4,5}/summary.json, results/final/summary.json")


def fig_dev_studies() -> None:
    log = dev_log()
    xs = X

    def panel(ax, entries, title, key="hard"):
        for name, lab, c, st in entries:
            r = last(log, name)
            ax.plot(xs, 100 * np.array(r[key]), color=c, linestyle=st, linewidth=1.8, marker="o", markersize=3.5, markeredgecolor=SURFACE, label=lab)
        style(ax, "Recording completed (%)", "Hard-sample accuracy (%)", ylim=(20, 100)); ax.set_title(title); ax.set_xticks(xs[::2]); ax.legend(fontsize=7, loc="lower right")

    D = (0, (4, 2))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.0), gridspec_kw=dict(hspace=0.38, wspace=0.22))
    panel(axes[0, 0], [("gt2d | dyn+rel+shape (reference)", "motion + offsets to objects + hand shape", INK, "-"), ("gt2d | dyn+shape (no offsets)", "without offsets to objects", ORANGE, "-"),
                       ("gt2d dyn only", "motion only", BLUE, "-"), ("gt2d dyn+rel+shape+abs", "+ absolute position", PURPLE, D)], "Which features (dataset 2D hand)")
    panel(axes[0, 1], [("wb2d | dyn+rel+shape | debiased", "reference", INK, "-"), ("wb2d | dyn+canon+rel+shape | debiased", "+ body-centred coordinates", ORANGE, "-"),
                       ("wb2d | dyn+canon+rel+shape + class | debiased", "+ object class", PURPLE, "-"), ("wb2d | + predict which hand reaches (aux 0.5)", "+ predict which hand reaches", GREEN, "-")],
          "Additions to the one-camera model")
    panel(axes[0, 2], [("gt2d | jitter study", "dataset 2D hand", INK, "-"), ("gt2d_j2 | jitter study", "+ 2 px noise", BLUE, "-"), ("gt2d_j4 | jitter study", "+ 4 px noise", ORANGE, "-"),
                       ("wb2d | jitter study", "estimated keypoints", GREEN, D)], "Sensitivity to keypoint noise")
    panel(axes[1, 0], [("depth3d | layout model in the loss + side loss", "depth at the keypoint (median)", INK, "-"), ("depth3d_near | layout model in the loss + side loss", "nearest-quartile depth", GREEN, "-")],
          "Depth lifting: sturdier variant")
    panel(axes[1, 1], [("wb2d | ref: debiased + aux side", "reference, 40 epochs", INK, "-"), ("wb2d | jitter 0.2", "+ scene jitter", BLUE, "-"),
                       ("wb2d | jitter 0.2 + time warp + late start, 80 epochs", "+ scene jitter + time augmentation, 80 epochs", GREEN, "-"),
                       ("wb2d | time warp 0.25 + start crop 6", "time augmentation alone", ORANGE, D)], "Augmentation stack (one RGB camera)")
    panel(axes[1, 2], [("wb2d | ref: debiased + aux side", "reference", INK, "-"), ("wb2d | student of the two-camera teacher, weight 0.8", "imitating the two-camera model", ORANGE, "-"),
                       ("wb2d | control: labels softened towards uniform early (no teacher)", "control: softened labels", GREY, D)], "Imitation (gain did not hold on test)")
    save(fig, "journey_development_studies", "Six of the development studies that decided what went into the final models (subject-wise cross-validation inside the training subjects, hard samples, "
         "recording axis, layout model in the loss). Bottom right is a negative result: the apparent gain came from the teacher having seen the held-out fold, and it reversed on the test subjects.",
         "results/dev/log.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    for ax, name, title, c in ((axes[0], "wb2d", "One RGB camera, 2D", BLUE), (axes[1], "tri3d", "Two RGB cameras, triangulated", ORANGE)):
        for k, a in ((2, 0.4), (4, 0.7), (6, 1.0)):
            r = last(log, f"learning curve | {name} | {k} subjects")
            ax.plot(xs, 100 * np.array(r["hard"]), color=c, alpha=a, linewidth=2, marker="o", markersize=4, markeredgecolor=SURFACE, label=f"{k} training subjects")
        style(ax, "Recording completed (%)", "Hard-sample accuracy (%)" if ax is axes[0] else None); ax.set_title(title); ax.legend(loc="lower right"); ax.set_xticks(xs)
    save(fig, "journey_learning_curve", "More people help: held-out accuracy when training on 2, 4 or 6 subjects (development folds, hard samples). The curve has not levelled off, "
         "so the models are limited by the number of subjects.", "results/dev/log.jsonl")

    pools = [r for r in log if "resampled distractors, pool:" in r["name"]]
    if pools:
        names = sorted({r["name"].split(" | ")[0] for r in pools})
        title = {"depth3d_near": "One RGB-D camera, depth lift", "tri3d": "Two RGB cameras, triangulated", "ref3d": "One RGB camera, learned lift", "wb2d": "One RGB camera, 2D"}
        fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.6), sharey=True)
        for ax, n in zip(np.atleast_1d(axes), names):
            for pool, c, st in (("all", GREY, D), ("camera", BLUE, "-"), ("session", ORANGE, "-")):
                rs = [r for r in pools if r["name"] == f"{n} | resampled distractors, pool: {pool}"]
                if rs:
                    m = (np.array(rs[-1]["hard"]) + np.array(rs[-1]["predictable"])) / 2
                    ax.plot(xs, 100 * m, color=c, linestyle=st, linewidth=1.8, marker="o", markersize=3.5, markeredgecolor=SURFACE, label=f"pool: {pool}")
            style(ax, "Recording completed (%)", "Mean of predictable and hard (%)" if ax is np.atleast_1d(axes)[0] else None); ax.set_title(title.get(n, n), fontsize=8.5)
            ax.legend(fontsize=7, loc="lower right"); ax.set_xticks(xs[::2])
        save(fig, "journey_resampling_pool", "Where resampled distractors are drawn from: the targets of all training samples, of the same camera, or of the same camera and subject "
             "(development folds; mean of predictable-sample and hard-sample accuracy, the selection rule used throughout).", "results/dev/log.jsonl")


def fig_frame_rate(F: Final) -> None:
    path = Path("results") / F.gen / "frame_rate.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, (name, title, c) in zip(axes, (("wb2d", "One RGB camera, 2D", BLUE), ("tri3d", "Two RGB cameras, triangulated", ORANGE))):
        for s, a in zip((1, 2, 4, 8, 16), (1.0, 0.8, 0.62, 0.46, 0.3)):
            ax.plot(X, 100 * np.array(d[name][str(s)]["hard"]), color=c, alpha=a, linewidth=2, marker="o", markersize=4, markeredgecolor=SURFACE, label=f"{30 / s:g} frames per second")
        style(ax, "Reach completed (%), from motion onset", "Hard-sample accuracy (%)" if ax is axes[0] else None); ax.set_title(title); ax.legend(loc="lower right", fontsize=7.5); ax.set_xticks(X)
    save(fig, "final_frame_rate", "Frame budget: one model per input, trained with the frame rate varied per sample and tested at each rate (unseen subjects, hard samples, onset axis). "
         "The median reach lasts about 20 frames at 30 frames per second.", f"results/{F.gen}/frame_rate.json")


def fig_pose_error(F: Final) -> None:
    path = Path("results") / F.gen / "pose_error.json"
    if not path.exists():
        return
    d = json.loads(path.read_text())
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    keys = [("lift", "one RGB camera:\nlearned 3D lift", BLUE), ("depth", "one RGB-D camera:\ndepth lift", GREEN), ("tri", "two RGB cameras:\ntriangulation", ORANGE)]
    for i, (k, lab, c) in enumerate(keys):
        q = d[k]
        ax.bar(i, q["p90"], width=0.5, color=c, alpha=0.3); ax.bar(i, q["median"], width=0.5, color=c)
        ax.text(i, q["median"] + 0.2, f"{q['median']:.1f} cm", ha="center", fontsize=8, color=INK, fontweight="bold")
        ax.text(i, q["p90"] + 0.2, f"90%: {q['p90']:.1f} cm", ha="center", fontsize=7.5, color=MUTED)
    ax.set_xticks(range(3)); ax.set_xticklabels([l for _, l, _ in keys])
    style(ax, None, "3D error of the hand centre (cm)", ylim=None); ax.set_title("How well each set-up locates the hand in 3D")
    save(fig, "final_hand_position_error", "3D position error of the reaching hand's centre against the dataset annotation, on the frames the dataset annotates (unseen subjects). "
         "Solid: median; pale: 90th percentile. The order matches the order of the accuracy curves: depth is what the single RGB camera lacks.", f"results/{F.gen}/pose_error.json")


def fig_history() -> None:
    """Recurrent model against fixed sets of frames (experiments/g27_history.py)."""
    log = [r for r in dev_log() if r["name"].startswith("history | ")]
    if not log:
        return
    inputs = (("rgb2d", "one RGB camera, 2D", BLUE), ("lift3d", "one RGB camera, learned lift", BLUE), ("depth3d", "one RGB-D camera, depth lift", GREEN), ("tri3d", "two RGB cameras, triangulated", ORANGE))
    variants = (("recurrent", "recurrent: every frame so far (model in use)", "-", 2.2, 1.0), ("static, 8 frames from the start", "fixed: 8 frames spread from the first frame to now", (0, (5, 2)), 1.6, 0.85),
                ("static, last 8 frames", "fixed: the last 8 frames (0.27 s)", (0, (2, 2)), 1.6, 0.7), ("current frame only", "fixed: the current frame only", (0, (1, 3)), 1.6, 0.55))
    for group in ("hard", "all"):
        fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.7), sharey=True)
        for ax, (key, title, c) in zip(axes, inputs):
            for v, lab, ls, lw, al in variants:
                rs = [r for r in log if r["name"] == f"history | {key} | {v}"]
                if rs:
                    line(ax, rs[-1][group], c, lab, linestyle=ls, linewidth=lw, alpha=al, marker="o" if v == "recurrent" else None)
            style(ax, "Reach completed (%), recording axis", "Accuracy (%)" if ax is axes[0] else None, ylim=(15, 102)); ax.set_title(title, fontsize=9); ax.set_xticks(X[::2])
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1), fontsize=8)
        save(fig, f"journey_history_{group}", f"How much of the past the model needs ({group} samples, development folds, 2 seeds, layout model in the loss). The recurrent model reads every frame from the first one to the "
             "current one. It is compared with models given a fixed set of frames: 8 spread over the whole history, the last 8, or only the current one. Per-frame features already include velocities over the last 1-8 frames "
             "and the displacement since the hand was first seen.", "results/dev/log.jsonl (experiments/g27_history.py)")


# ============================================================================ diagrams
def box(ax, x, y, w, h, text, color=GRID, ink=INK, size=8):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=color, edgecolor="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=ink)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.1, shrinkA=0, shrinkB=0))


def fig_diagrams() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 3.5)); ax.set_xlim(0, 11.6); ax.set_ylim(0, 3.5); ax.axis("off")
    pale = {BLUE: "#dbe8f8", GREEN: "#d6f1e6", ORANGE: "#fbe2d6"}
    box(ax, 0.1, 2.45, 1.7, 0.75, "one RGB camera", pale[BLUE]); box(ax, 0.1, 1.38, 1.7, 0.75, "one RGB-D camera", pale[GREEN]); box(ax, 0.1, 0.3, 1.7, 0.75, "two RGB cameras\n+ calibration", pale[ORANGE])
    box(ax, 2.3, 1.2, 1.75, 1.1, "whole-body pose\nestimator, per frame\n(both arms, both hands)")
    for y in (2.82, 1.75, 0.68):
        arrow(ax, 1.8, y, 2.3, 1.75)
    box(ax, 4.55, 2.45, 1.9, 0.75, "2D keypoints\n+ learned 3D lift", pale[BLUE]); box(ax, 4.55, 1.38, 1.9, 0.75, "keypoints lifted\nwith the depth image", pale[GREEN])
    box(ax, 4.55, 0.3, 1.9, 0.75, "keypoints triangulated\nto 3D", pale[ORANGE])
    for y in (2.82, 1.75, 0.68):
        arrow(ax, 4.05, 1.75, 4.55, y)
    box(ax, 6.95, 1.2, 1.9, 1.1, "features per candidate:\nhand motion, offset and\nheading to the object,\nhand shape")
    for y in (2.82, 1.75, 0.68):
        arrow(ax, 6.45, y, 6.95, 1.75)
    box(ax, 6.95, 0.1, 1.9, 0.7, "object positions\n(from the dataset)", "#f1f0ea"); arrow(ax, 7.9, 0.8, 7.9, 1.2)
    box(ax, 9.3, 1.2, 2.2, 1.1, "causal recurrent model,\none score per candidate\nat every frame")
    arrow(ax, 8.85, 1.75, 9.3, 1.75)
    box(ax, 9.3, 2.65, 2.2, 0.6, "probability over the objects,\nupdated every frame", "#f1f0ea"); arrow(ax, 10.4, 2.3, 10.4, 2.65)
    save(fig, "diagram_pipeline", "The pipeline. A whole-body pose estimator runs on every RGB frame; depending on the sensors its keypoints stay 2D (plus a learned lift), are lifted with the depth image, "
         "or are triangulated from two calibrated cameras. Per-candidate features feed a causal recurrent model that outputs a probability over the objects at every frame.", "drawn by experiments/figures.py")

    fig, ax = plt.subplots(figsize=(9.6, 2.3)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.3); ax.axis("off")
    ax.plot([0.4, 9.6], [1.1, 1.1], color=MUTED, linewidth=1.2)
    ax.add_patch(plt.Rectangle((0.4, 0.95), 2.2, 0.3, color=GRID)); ax.add_patch(plt.Rectangle((2.6, 0.95), 5.6, 0.3, color="#dbe8f8"))
    for x, lab, sub in ((0.4, "recording starts", "0% on the recording axis"), (2.6, "hand starts to move", "0% of the reach (onset axis)"), (8.2, "contact", "100% on both axes")):
        ax.plot([x, x], [0.8, 1.4], color=INK, linewidth=1.4)
        ax.text(x, 1.5, lab, ha="center", fontsize=8.5, color=INK, fontweight="bold"); ax.text(x, 0.62, sub, ha="center", fontsize=7.5, color=MUTED)
    ax.text(1.5, 1.1, "person still", ha="center", va="center", fontsize=7.5, color=MUTED); ax.text(5.4, 1.1, "reach: the model predicts at every frame", ha="center", va="center", fontsize=8, color=INK)
    ax.text(8.9, 1.1, "grasp, lift", ha="center", va="center", fontsize=7.5, color=MUTED)
    ax.text(5.4, 0.2, "contact = first frame a hand joint is within 1 cm of the target object;  frames at or after contact are never shown to the model", ha="center", fontsize=7.5, color=MUTED)
    save(fig, "diagram_timeline", "Task timeline and the two progress axes. The model always runs from the first recorded frame; the axis decides only where its predictions are scored.", "drawn by experiments/figures.py")

    fig, ax = plt.subplots(figsize=(9.6, 3.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.0); ax.axis("off")
    def table(x0, title, pts, tgt, note):
        ax.add_patch(plt.Rectangle((x0, 0.55), 2.7, 1.75, facecolor="#f6f5f0", edgecolor=GRID))
        ax.text(x0 + 1.35, 2.5, title, ha="center", fontsize=8.5, fontweight="bold", color=INK)
        for k, (x, y) in enumerate(pts):
            ax.add_patch(plt.Circle((x0 + x, 0.55 + y), 0.13, color=ORANGE if k == tgt else BLUE))
        ax.text(x0 + 1.35, 0.25, note, ha="center", fontsize=7.5, color=MUTED)
    table(0.3, "recorded scene", [(1.35, 0.5), (0.5, 1.3), (2.2, 1.35)], 0, "target (orange) in the usual target spot")
    table(3.65, "same reach, epoch 1", [(1.35, 0.5), (1.1, 0.75 + 0.45), (1.9, 0.45)], 0, "other objects moved to usual target spots")
    table(7.0, "same reach, epoch 2", [(1.35, 0.5), (0.7, 0.45), (1.6, 1.05)], 0, "a new draw every epoch")
    arrow(ax, 3.05, 1.42, 3.6, 1.42); arrow(ax, 6.4, 1.42, 6.95, 1.42)
    save(fig, "diagram_resampling", "The alternative bias remedy (resampled distractors), reported next to the main one. In every training sample the reach and its target stay as recorded, and the other objects are moved to positions "
         "drawn from where targets sit. Position then carries no information about which object is the target, so the model has to read the person.", "drawn by experiments/figures.py")


    fig, ax = plt.subplots(figsize=(10.4, 3.6)); ax.set_xlim(0, 10.4); ax.set_ylim(0, 3.6); ax.axis("off")
    pale_p, pale_g = "#e9e2f6", "#f1f0ea"
    ax.text(0.1, 3.38, "Training", fontsize=9.5, fontweight="bold", color=INK); ax.text(0.1, 1.08, "Test", fontsize=9.5, fontweight="bold", color=INK)
    box(ax, 0.1, 2.45, 1.9, 0.7, "person keypoints\n+ object positions", "#dbe8f8"); box(ax, 2.5, 2.45, 2.0, 0.7, "main model\n(being trained)", "#dbe8f8")
    box(ax, 0.1, 1.45, 1.9, 0.7, "object positions only", pale_g); box(ax, 2.5, 1.45, 2.0, 0.7, "layout model\n(trained first, frozen)", pale_p)
    box(ax, 5.1, 1.95, 1.5, 0.7, "add the two\nsets of scores", pale_g); box(ax, 7.2, 1.95, 1.4, 0.7, "loss against\nthe true target", pale_g)
    box(ax, 9.0, 1.95, 1.3, 0.7, "update the\nmain model\nonly", "#dbe8f8")
    arrow(ax, 2.0, 2.8, 2.5, 2.8); arrow(ax, 2.0, 1.8, 2.5, 1.8); arrow(ax, 4.5, 2.8, 5.1, 2.4); arrow(ax, 4.5, 1.8, 5.1, 2.2); arrow(ax, 6.6, 2.3, 7.2, 2.3); arrow(ax, 8.6, 2.3, 9.0, 2.3)
    ax.text(5.85, 1.62, "what the layout already explains\nearns the main model nothing", ha="center", va="top", fontsize=7.5, color=MUTED)
    box(ax, 0.1, 0.15, 1.9, 0.7, "person keypoints\n+ object positions", "#dbe8f8"); box(ax, 2.5, 0.15, 2.0, 0.7, "main model alone", "#dbe8f8"); box(ax, 5.1, 0.15, 2.4, 0.7, "probability over the objects\nat every frame", pale_g)
    arrow(ax, 2.0, 0.5, 2.5, 0.5); arrow(ax, 4.5, 0.5, 5.1, 0.5)
    ax.text(7.7, 0.5, "the layout model is not used", fontsize=7.5, color=MUTED, va="center")
    save(fig, "diagram_layout_in_loss", "The bias remedy used for the main results. A model that sees only the object layout is trained first and frozen. While the main model trains, the layout model's "
         "log-probabilities are added to its scores before the loss, so the main model is only rewarded for what the layout cannot explain: the person. At test time the main model runs alone.", "drawn by experiments/figures.py")


def write_index(gen: str) -> None:
    lines = ["# Figures", "", f"Every figure exists as `.png` (300 dpi, for slides) and `.pdf` (vector, for LaTeX). Rebuild all of them with "
             f"`PYTHONPATH=experiments python experiments/figures.py {gen}` (no training needed once `results/{gen}/` exists).", "",
             "Prefixes: `final_` final results; `bias_` the layout bias and its remedies; `time_` what is known when; `data_` the dataset; "
             "`journey_` intermediate results that led to the final design; `diagram_` schematics. Qualitative frames and clips are in `qualitative/` (own index).", "",
             "Colours are fixed across figures: blue = one RGB camera, green = one RGB-D camera, orange = two RGB cameras, grey = references.", "",
             "| file | what it shows | data source |", "|---|---|---|"]
    lines += [f"| `{n}` | {c} | `{s}` |" for n, c, s in CAPTIONS]
    (OUT / "index.md").write_text("\n".join(lines) + "\n")


def main(gen: str) -> None:
    F = Final(gen)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    for f in (fig_headline, fig_predictable_vs_hard, fig_targets, fig_all_rows, fig_axis_and_split, fig_ceiling, fig_bias, fig_layout_positions, fig_premotion, fig_time_to_contact,
              fig_settled, fig_onset_stats, fig_breakdowns, fig_calibration, fig_frame_rate, fig_pose_error, fig_journey):
        f(F)
    fig_v1(); fig_dev_studies(); fig_history(); fig_diagrams()
    write_index(gen)


if __name__ == "__main__":
    if len(sys.argv) > 2:          # rebuild selected figures only: figures.py <generation> fig_history fig_bias ...
        F = Final(sys.argv[1])
        for name in sys.argv[2:]:
            f = globals()[name]
            f(F) if "F" in f.__code__.co_varnames[:f.__code__.co_argcount] else f()
    else:
        main(sys.argv[1])
