"""Figures and slide tables for Part 2 (distillation), in the style of figures.py and make_tables.py.

    PYTHONPATH=experiments python experiments/distill_figures.py

Reads results/distill/ (written by distill.py). The smallest two-camera students (4 hidden units) are
re-scored one run at a time from their saved weights, because distill.py keeps the curve averaged over
the five runs and only the mean of each run; the per-run curves are cached in
results/distill/tri3d_5seeds/per_run_h4.json.

Writes
    docs/figures/distill_*.png / .pdf             figures (300 dpi, white background)
    docs/figures/tables/slides/distill_*.png/.csv  slide tables
    docs/distillation/figures.md                  caption and source of every figure above
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figures as F
from figures import GREY, INK, MUTED, ORANGE, SURFACE, X, arrow, box, style
from make_tables import table_png

R = Path("results/distill")
KEY, H = "tri3d", 4
RUNS = R / f"{KEY}_5seeds" / f"per_run_h{H}.json"
DOCS = Path("docs/distillation/figures.md")
PALE_ORANGE, PALE = "#fbe2d6", "#f1f0ea"
NO_TEACHER, WITH_TEACHER = GREY, ORANGE
# objectives shown on the slides, in order, with names for an audience
NAMES = {"plain": "no teacher: plain cross-entropy",
         "label": "no teacher: Part 1 recipe (cross-entropy + layout model)",
         "logit_kl": "teacher: match its probabilities (KL)",
         "logit_l2": "teacher: match its scores (L2)",
         "feat_l2": "teacher: match its hidden state (L2)",
         "feat_cos": "teacher: match its hidden state (cosine)",
         "logit_kl+feat_l2": "teacher: probabilities + hidden state"}
INPUTS = (("tri3d", "two RGB cameras, triangulated"), ("depth3d", "one RGB-D camera, depth lift"),
          ("lift3d", "one RGB camera, learned lift"), ("rgb2d", "one RGB camera, 2D"))


def rows(key: str, tag: str = "") -> dict:
    return {(r["hidden"], r["objective"]): r for p in sorted((R / f"{key}{tag}").glob("rows_h*.json")) for r in json.loads(p.read_text())}


def teacher(key: str) -> dict:
    return json.loads((R / key / "teacher.json").read_text())


def runs(r: dict) -> np.ndarray:
    return 100 * np.array(r["per_seed_mean"]["hard"])


def per_run_curves() -> dict:
    """{objective: [hard-sample curve of each run]} for the 4-unit two-camera students, re-scored from saved weights."""
    if RUNS.exists():
        return json.loads(RUNS.read_text())
    import distill
    from common import dataset
    from final3 import CONFIGS
    from teacher import load
    from before_contact import dev, stream
    import evalkit as ek
    ds = dataset(CONFIGS[KEY][0]); test = ds.subset(ds.split == "test"); ctx = ek.Context("test")
    five = rows(KEY, "_5seeds")
    out = {}
    for obj in NAMES:
        r = five[H, obj]
        curves = []
        for s in r["seeds"]:
            m = load(R / f"{KEY}_5seeds" / "students" / f"{obj.replace('+', '_')}_h{H}_s{s}.pt", dev.DEVICE)
            curves.append(distill.score(stream.predict(m, test, device=dev.DEVICE)[None], KEY, ctx)["hard"])
        got, saved = 100 * np.mean(curves, 1), runs(r)
        assert np.allclose(got, saved, atol=0.05), (obj, got, saved)          # same numbers as the saved run means
        out[obj] = curves
        print(obj, np.round(got, 1), flush=True)
    distill.atomic_write(RUNS, json.dumps(out))
    return out


# ---------------------------------------------------------------------------- figures
def fig_diagram() -> None:
    t, s = teacher(KEY), rows(KEY, "_5seeds")[H, "logit_kl"]
    fig, ax = plt.subplots(figsize=(10.4, 4.3)); ax.set_xlim(0, 10.4); ax.set_ylim(0, 4.3); ax.axis("off")
    ax.text(0.1, 4.12, "Training", fontsize=10, fontweight="bold", color=INK, va="center")
    box(ax, 0.1, 2.35, 1.9, 0.8, "two-camera keypoints\n+ object positions", PALE_ORANGE)
    box(ax, 2.5, 2.95, 2.2, 0.8, f"teacher: the Part 1 model\n{t['params']:,} parameters, frozen", PALE)
    box(ax, 2.5, 1.75, 2.2, 0.8, f"student: same design,\n4 hidden units instead of 128\n{s['params']:,} parameters", PALE_ORANGE)
    arrow(ax, 2.0, 2.75, 2.5, 3.35); arrow(ax, 2.0, 2.75, 2.5, 2.15)
    box(ax, 5.2, 2.95, 2.4, 0.8, "match the teacher:\nits probabilities (KL)\nor its hidden state", PALE)
    box(ax, 5.2, 1.75, 2.4, 0.8, "loss against the true target\n+ layout model (as in Part 1)", PALE)
    arrow(ax, 4.7, 3.35, 5.2, 3.35); arrow(ax, 4.7, 2.15, 5.2, 2.15); arrow(ax, 4.7, 2.3, 5.2, 3.15)
    box(ax, 8.1, 2.35, 2.2, 0.8, "add the two losses,\nupdate the student only", PALE_ORANGE)
    arrow(ax, 7.6, 3.35, 8.1, 2.95); arrow(ax, 7.6, 2.15, 8.1, 2.55)
    ax.text(6.4, 1.5, "the teacher runs on the same training batch; nothing new is labelled", ha="center", fontsize=7.5, color=MUTED)
    ax.text(0.1, 1.12, "Test", fontsize=10, fontweight="bold", color=INK, va="center")
    box(ax, 0.1, 0.1, 1.9, 0.8, "two-camera keypoints\n+ object positions", PALE_ORANGE)
    box(ax, 2.5, 0.1, 2.2, 0.8, f"student alone\n{s['params']:,} parameters", PALE_ORANGE)
    box(ax, 5.2, 0.1, 2.4, 0.8, "probability over the objects\nat every frame", PALE)
    arrow(ax, 2.0, 0.5, 2.5, 0.5); arrow(ax, 4.7, 0.5, 5.2, 0.5)
    ax.text(7.85, 0.5, f"{s['cpu_ms_per_seq']:.1f} ms per reach on one CPU thread\n(teacher: {t['cpu_ms_per_seq']:.1f} ms)", fontsize=8, color=MUTED, va="center")
    save(fig, "distill_diagram", f"Distillation set-up. The teacher is the Part 1 two-camera model ({t['params']:,} parameters), frozen. The student has the same "
         f"design with 4 hidden units ({s['params']:,} parameters) and is trained with the Part 1 loss plus a term that matches the teacher. At test time the student runs alone.",
         "drawn by experiments/distill_figures.py; sizes and timings from results/distill/tri3d*/")


def fig_runs() -> None:
    five, t = rows(KEY, "_5seeds"), teacher(KEY)
    objs = list(NAMES)
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for i, obj in enumerate(objs):
        y = len(objs) - 1 - i - (0.0 if obj in ("plain", "label") else 0.5)
        v = runs(five[H, obj])
        c = NO_TEACHER if obj in ("plain", "label") else WITH_TEACHER
        ax.scatter(v, [y] * len(v), s=46, color=c, edgecolors=SURFACE, linewidths=0.8, zorder=3)
        ax.plot([v.mean()] * 2, [y - 0.28, y + 0.28], color=INK, linewidth=1.6, zorder=4)
        ax.text(81.5, y, f"{v.mean():.1f}", va="center", ha="right", fontsize=8.5, color=INK, fontweight="bold")
        ax.text(87.5, y, f"{v.min():.0f}", va="center", ha="right", fontsize=8.5, color=INK if v.min() > 60 else "#b3261e")
        for x in v[v < 55]:
            ax.text(x, y + 0.3, f"{x:.0f}", ha="center", va="bottom", fontsize=7.5, color="#b3261e")
    ax.text(81.5, len(objs) - 0.15, "mean", ha="right", fontsize=7.5, color=MUTED); ax.text(87.5, len(objs) - 0.15, "lowest", ha="right", fontsize=7.5, color=MUTED)
    ty = 100 * np.mean(t["hard"])
    ax.axvline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1.2, zorder=1)
    ax.text(ty - 0.6, len(objs) - 0.15, f"teacher ({t['params']:,} parameters): {ty:.1f}", fontsize=7.5, color=INK, ha="right")
    ys = [len(objs) - 1 - i - (0.0 if o in ("plain", "label") else 0.5) for i, o in enumerate(objs)]
    ax.set_yticks(ys); ax.set_yticklabels([NAMES[o] for o in objs])
    for lab, o in zip(ax.get_yticklabels(), objs):
        lab.set_color(MUTED if o in ("plain", "label") else INK)
    ax.set_xlim(25, 88); ax.set_ylim(-0.9, len(objs) + 0.1); ax.set_xticks(range(30, 80, 10))
    style(ax, xlabel="Hard samples, mean accuracy over 10-90% of the reach (%); one dot per training run", ylabel=None, ylim=None)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=F.GRID, linewidth=0.8)
    ax.set_title(f"Two RGB cameras, students with {five[H, 'label']['params']:,} parameters: five runs each (unseen people)")
    save(fig, "distill_h4_runs", f"Five training runs of the {five[H, 'label']['params']:,}-parameter two-camera student per loss (seeds 0-4: same starting weights and data order "
         "across losses). Each dot is one run's hard-sample accuracy averaged over 10-90% of the reach on the unseen test subjects; the black tick is the mean over runs.",
         "results/distill/tri3d_5seeds/rows_h4.json")


def fig_over_reach(curves: dict) -> None:
    t = teacher(KEY)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=True)
    for ax, obj, c, title in ((axes[0], "label", NO_TEACHER, "No teacher (Part 1 recipe)"), (axes[1], "logit_kl", WITH_TEACHER, "Learning from the teacher (KL)")):
        C = 100 * np.array(curves[obj])
        for k, y in enumerate(C):
            ax.plot(X, y, color=c, linewidth=1.1, alpha=0.75, label="one training run" if k == 0 else None)
        ax.plot(X, C.mean(0), color=c, linewidth=2.4, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8, label="mean of the five runs")
        ax.plot(X, 100 * np.array(t["hard"]), color=INK, linestyle=(0, (4, 2)), linewidth=1.4, label=f"teacher ({t['params']:,} parameters)")
        style(ax, xlabel="Reach completed (%)", ylabel="Accuracy on hard samples (%)" if ax is axes[0] else None)
        ax.set_xticks(X[::2]); ax.set_title(title)
        lo = int(np.argmin(C[:, -1]))
        ax.text(X[-1] + 1, C[lo, -1], f"{C[lo, -1]:.0f}", fontsize=7.5, color=INK, va="center")
        ax.legend(loc="lower right", fontsize=7.5)
    fig.suptitle(f"Two RGB cameras, {rows(KEY, '_5seeds')[H, 'label']['params']:,}-parameter students, unseen people", x=0.01, ha="left", fontsize=9.5, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "distill_h4_over_reach", "Accuracy over the reach on hard samples of the unseen test subjects for the smallest two-camera student, five runs per loss. "
         "Left: trained like the Part 1 model, without a teacher. Right: the same runs (same starting weights and data order) with the teacher's probabilities added to the loss. "
         "Dashed: the teacher.", f"{RUNS} (re-scored from results/distill/tri3d_5seeds/students/)")


def fig_sizes() -> None:
    one, five, t = rows(KEY), rows(KEY, "_5seeds"), teacher(KEY)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    for obj, c, lab in (("label", NO_TEACHER, "no teacher (Part 1 recipe)"), ("logit_kl", WITH_TEACHER, "learning from the teacher (KL)")):
        xs, ys, es, filled = [], [], [], []
        for h in (4, 8, 16, 32, 64):
            if (h, obj) in five:
                v = runs(five[h, obj]); xs.append(five[h, obj]["params"]); ys.append(v.mean()); es.append(v.std()); filled.append(True)
            elif (h, obj) in one:
                xs.append(one[h, obj]["params"]); ys.append(100 * np.mean(one[h, obj]["hard"])); es.append(0); filled.append(False)
        ax.plot(xs, ys, color=c, linewidth=2, label=lab, zorder=3)
        ax.errorbar(xs, ys, yerr=es, fmt="none", ecolor=c, elinewidth=1.2, capsize=3, zorder=3)
        for x, y, f in zip(xs, ys, filled):
            ax.scatter([x], [y], s=34, color=c if f else SURFACE, edgecolors=c, linewidths=1.4, zorder=4)
    ty = 100 * np.mean(t["hard"])
    ax.scatter([t["params"]], [ty], marker="D", s=40, color=INK, zorder=4)
    ax.axhline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1, zorder=1)
    ax.text(t["params"], ty + 1.2, f"teacher\n{t['params']:,}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xscale("log"); ax.set_xticks([782, 2106, 6386, 21474, 77762, t["params"]]); ax.set_xticklabels(["782", "2.1K", "6.4K", "21K", "78K", "295K"])
    ax.minorticks_off()
    style(ax, xlabel="Parameters (log scale)", ylabel="Hard samples, mean over the reach (%)", ylim=(50, 82))
    ax.set_title("Two RGB cameras: student size against accuracy (unseen people)")
    ax.legend(loc="lower right")
    ax.text(0.01, 0.97, "filled: mean ± sd of five runs;  hollow: one run", transform=ax.transAxes, fontsize=7.5, color=MUTED, va="top")
    save(fig, "distill_sizes", "Hard-sample accuracy (mean over 10-90% of the reach, unseen test subjects) against the number of parameters for two-camera students trained "
         "without a teacher (Part 1 recipe) and with the teacher's probabilities in the loss (KL). 4, 8 and 16 hidden units: mean and standard deviation of five runs; 32 and 64: one run.",
         "results/distill/tri3d/rows_h*.json, results/distill/tri3d_5seeds/rows_h*.json")


def fig_small() -> None:
    """The two smallest students only: five runs without and with the teacher (KL)."""
    five, t = rows(KEY, "_5seeds"), teacher(KEY)
    fig, ax = plt.subplots(figsize=(8.2, 2.7))
    ys, labels = [], []
    for k, h in enumerate((8, 4)):
        for j, (obj, c, name) in enumerate((("label", NO_TEACHER, "no teacher"), ("logit_kl", WITH_TEACHER, "with teacher (KL)"))):
            y = 3.6 - 2.2 * k - j
            v = runs(five[h, obj])
            ax.scatter(v, [y] * 5, s=60, color=c, edgecolors=SURFACE, linewidths=0.8, zorder=3)
            ax.plot([v.mean()] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=1.8, zorder=4)
            ax.text(82, y, f"mean {v.mean():.1f}   lowest {v.min():.0f}", va="center", fontsize=8.5, color=INK)
            ys.append(y); labels.append(f"{five[h, obj]['params']:,} parameters, {name}")
    ty = 100 * np.mean(t["hard"])
    ax.axvline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1.2, zorder=1)
    ax.text(ty - 0.4, 4.2, f"teacher ({t['params']:,} parameters): {ty:.1f}", ha="right", fontsize=8, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_ylim(0.0, 4.5); ax.set_xlim(44, 81)
    style(ax, xlabel="Accuracy on hard samples, unseen people (%), one dot per training run", ylabel=None, ylim=None)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", color=F.GRID, linewidth=0.8)
    save(fig, "distill_small_runs", "The two smallest two-camera students, five training runs each, without a teacher (Part 1 recipe) and with the teacher's probabilities (KL). "
         "Hard-sample accuracy averaged over 10-90% of the reach on the unseen test subjects; black tick = mean.", "results/distill/tri3d_5seeds/rows_h8.json, rows_h4.json")


def fig_objectives() -> None:
    """Where each distillation objective reads the two models (the taps in distill.py)."""
    fig, ax = plt.subplots(figsize=(11.8, 4.9)); ax.set_xlim(0, 11.8); ax.set_ylim(0, 4.9); ax.axis("off")
    blocks = [(0.1, 1.45, "features per\ncandidate"), (1.85, 1.15, "encoder\n(per candidate)"), (3.3, 1.0, "GRU 1"),
              (4.75, 1.55, "mix across\ncandidates\n(mean, max)"), (6.75, 1.0, "GRU 2"), (8.2, 1.25, "head: one\nscore per\ncandidate"),
              (9.95, 1.75, "softmax:\nprobability over\nthe candidates")]
    taps = {1: 4.55, 2: 8.0, 3: 10.83}
    for y, label, fill in ((3.75, "Teacher: the Part 1 two-camera model, 128 hidden units, frozen", PALE), (0.25, "Student: same design, 8 or 4 hidden units", PALE_ORANGE)):
        ax.text(0.1, y + 0.98 if y > 1 else y - 0.15, label, fontsize=9, fontweight="bold", color=INK, va="center")
        for k, (x, w, txt) in enumerate(blocks):
            box(ax, x, y, w, 0.8, txt, fill, size=7.5)
            if k:
                px, pw, _ = blocks[k - 1]
                arrow(ax, px + pw, y + 0.4, x, y + 0.4)
        for n, x in taps.items():
            ax.add_patch(plt.Circle((x, y + 0.4), 0.15, color=INK, zorder=5))
            ax.text(x, y + 0.4, str(n), ha="center", va="center", fontsize=7.5, color=SURFACE, fontweight="bold", zorder=6)
    for x in taps.values():
        ax.plot([x, x], [1.2, 3.6], color=MUTED, linestyle=(0, (3, 2)), linewidth=1, zorder=1)
    box(ax, 2.6, 1.6, 3.7, 1.65, "Features (hints), at 1 and 2\n\nstudent state  →  learned linear map (4 → 128)\ncompared with the teacher's state by\nL2, layer-normalised L2, cosine or L1", "#fdf1ea", size=7.5)
    box(ax, 6.55, 1.6, 2.35, 1.65, "Relation, at 2\n\nhow similar each pair\nof candidates is (cosine,\nN × N) must match", "#fdf1ea", size=7.5)
    box(ax, 9.2, 1.6, 2.5, 1.65, "Output, at 3\n\nKL between the\nprobabilities (T = 2),\nor L2 between the\ncentred scores", "#fdf1ea", size=7.5)
    ax.text(5.9, 0.0, "Each term is added to the Part 1 loss (cross-entropy + layout model): output terms as ½ Part 1 + ½ term, feature and relation terms as Part 1 + term.",
            ha="center", fontsize=7.5, color=MUTED, va="bottom")
    save(fig, "distill_objectives", "Where the distillation objectives read the two models. 1: the per-candidate state after the first GRU; 2: the per-candidate state the head reads; "
         "3: the scores and probabilities. Feature terms map the student state to the teacher's width with a learned linear layer and average over taps 1 and 2.",
         "drawn by experiments/distill_figures.py from experiments/distill.py (Taps, train_student)")


def fig_equations() -> None:
    """Every training loss of distill.py: name, one sentence, equation."""
    L = r"\mathcal{L}_{\mathrm{label}}"
    rows_ = [
        ("No teacher (Part 1)", "Learn from the true target, with the layout model's guess\nadded to the scores during training.", rf"${L} = \langle\, \mathrm{{CE}}(\mathrm{{softmax}}(z^S + \lambda\, b),\ y)\, \rangle$", False),
        ("Plain cross-entropy", "Learn from the true target only, no layout model.", rf"${L}$ with $\lambda = 0$", False),
        ("KL", "Match the teacher's softened probabilities over the objects.", rf"$\mathcal{{L}} = (1-\alpha)\, {L} + \alpha\, \tau^2 \langle\, \mathrm{{KL}}(p^T \,\|\, p^S)\, \rangle,\ \ p = \mathrm{{softmax}}(z/\tau)$", True),
        ("Score L2", "Match the teacher's raw scores, each frame's mean removed.", rf"$\mathcal{{L}} = (1-\alpha)\, {L} + \alpha\, \langle\, \frac{{1}}{{N}} \| c(z^S) - c(z^T) \|^2 \rangle,\ \ c(z) = z - \bar{{z}}$", True),
        ("Feature L2", "Map the student's hidden state up to the teacher's size\nand match it number by number.", rf"$\mathcal{{L}} = {L} + \frac{{\beta}}{{2}} \sum_{{k=1}}^{{2}} \langle\, d(W_k h^S_k + c_k,\ h^T_k)\, \rangle,\ \ d = \frac{{1}}{{H}}\|a - b\|^2$", True),
        ("Feature, layer-norm", "The same after normalising both states: pattern, not scale.", r"$d = \frac{1}{H}\, \|\mathrm{LN}(a) - \mathrm{LN}(b)\|^2$", True),
        ("Feature cosine", "Match only the direction of the hidden state.", r"$d = 1 - \frac{a^{\top} b}{\|a\|\,\|b\|}$", True),
        ("Feature L1", "Feature L2 with absolute differences.", r"$d = \frac{1}{H}\, \|a - b\|_1$", True),
        ("Relation", "Match how similar the teacher finds each pair of objects.", rf"$\mathcal{{L}} = {L} + \gamma\, \langle\, (G^S_{{nm}} - G^T_{{nm}})^2 \rangle,\ \ G_{{nm}} = \frac{{h_n^{{\top}} h_m}}{{\|h_n\|\,\|h_m\|}}$", True),
        ("KL + feature L2", "Both terms at once.", r"$(1-\alpha)\, \mathcal{L}_{\mathrm{label}}$ + KL term + feature L2 term", True),
        ("KL + relation", "Both terms at once.", r"$(1-\alpha)\, \mathcal{L}_{\mathrm{label}}$ + KL term + relation term", True),
    ]
    with plt.rc_context({"mathtext.fontset": "cm"}):
        n = len(rows_); fig = plt.figure(figsize=(13, 0.5 * n + 0.9)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.set_xlim(0, 1); ax.set_ylim(-1.3, n + 0.2)
        for k, (name, sent, eq, teacher_) in enumerate(rows_):
            y = n - 1 - k + 0.5
            ax.text(0.01, y, name, va="center", fontsize=11, fontweight="bold", color=INK if teacher_ else MUTED)
            ax.text(0.165, y, sent, va="center", fontsize=10, color=MUTED, linespacing=1.25)
            ax.text(0.54, y, eq, va="center", fontsize=13.5, color=INK)
            if k in (1, 3, 7, 8):
                ax.plot([0.01, 0.99], [y - 0.5, y - 0.5], color=F.GRID, linewidth=0.9)
        ax.text(0.01, -0.45, r"$S$ student, $T$ teacher (frozen).  $z$: one score per object.  $y$: target.  $b$: layout model's log-probabilities.  "
                r"$h$: per-object hidden state at tap 1 (after GRU 1) and tap 2 (into the head); relation uses tap 2.", va="center", fontsize=9, color=MUTED)
        ax.text(0.01, -0.95, r"$W_k$: learned linear map, student width (8 or 4) to 128.  $\langle\cdot\rangle$: mean over frames and objects.  "
                r"$\tau = 2,\ \alpha = 0.5,\ \beta = \gamma = 1$.  At test time the student runs alone.", va="center", fontsize=9, color=MUTED)
        save(fig, "distill_equations", "Every training loss used for distillation, as implemented in experiments/distill.py, with a one-sentence explanation each.",
             "experiments/distill.py (train_student, feature_distance)")


def fig_bars() -> None:
    """Slide bar chart: the two smallest students, each loss; bar = mean of five runs, whisker = lowest to highest run."""
    five, t = rows(KEY, "_5seeds"), teacher(KEY)
    losses = [("label", "no teacher", GREY), ("logit_kl", "KL", ORANGE), ("logit_l2", "score L2", "#f3a27f"),
              ("feat_l2", "feature L2", "#6250d6"), ("feat_cos", "feature cosine", "#a99cf0"), ("logit_kl+feat_l2", "KL + feature L2", "#8f3412")]
    w = 0.13
    with plt.rc_context({"font.size": 12, "legend.fontsize": 10.5}):
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
        for g, h in enumerate((4, 8)):
            for j, (obj, lab, c) in enumerate(losses):
                v = runs(five[h, obj]); x = g + (j - (len(losses) - 1) / 2) * w
                ax.bar(x, v.mean(), width=w * 0.92, color=c, label=lab if g == 0 else None, zorder=2)
                ax.errorbar(x, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none", ecolor=INK, elinewidth=1.3, capsize=3.5, zorder=3)
                ax.text(x, 3, f"{v.mean():.1f}", ha="center", va="bottom", rotation=90, fontsize=10.5, fontweight="bold", color=SURFACE, zorder=4)
        ty = 100 * np.mean(t["hard"])
        ax.axhline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1.3, zorder=1)
        ax.text(1.5, ty + 1, f"full model {ty:.1f}", ha="right", va="bottom", fontsize=11, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"{t['params'] / five[h, 'label']['params']:.0f}× smaller" for h in (4, 8)], fontsize=13)
        ax.set_xlim(-0.5, 1.5)
        style(ax, ylabel="Accuracy on hard samples (%)", ylim=(0, 90))
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.16), handlelength=1.2, columnspacing=1.2)
        ax.text(1.0, 1.13, "bar: mean of 5 runs\nwhisker: lowest to highest run", transform=ax.transAxes, ha="right", va="center", fontsize=9.5, color=MUTED)
        save(fig, "distill_bars", "The two smallest two-camera students (377x and 140x fewer parameters than the full model), without a teacher and with each distillation loss. "
             "Bars: mean of five runs; whiskers: lowest to highest run. Hard samples of the unseen test subjects, mean over 10-90% of the reach.",
             "results/distill/tri3d_5seeds/rows_h4.json, rows_h8.json")


def fig_e2e() -> None:
    """End-to-end student (pixels -> answer), every loss: bar = mean of runs, whisker = lowest to highest run."""
    E = Path("results/e2e")
    if not list(E.glob("*_s*.json")):
        return
    t = teacher(KEY)
    order = [("label", "no teacher", GREY), (None, "output", None),
             ("logit_l2", "score L2", "#f3a27f"), ("kl_only", "KL only (no right answers)", "#c4501f"), ("logit_kl", "KL", ORANGE),
             (None, "features (hidden states)", None),
             ("feat_l2", "feature L2", "#6250d6"), ("feat_ln", "feature, layer-norm", "#8577e3"), ("feat_cos", "feature cosine", "#a99cf0"), ("feat_l1", "feature L1", "#4a3aa8"),
             (None, "relation", None), ("relation", "relation", F.YELLOW),
             (None, "combinations", None), ("logit_kl+feat_l2", "KL + feature L2", "#8f3412"), ("logit_kl+relation", "KL + relation", "#b5653d")]
    runs_ = {}
    for p in E.glob("*_s*.json"):
        r = json.loads(p.read_text()); runs_.setdefault(r["objective"], []).append(100 * r["hard_mean"])
    params = json.loads(next(E.glob("label_s*.json")).read_text())["params"]
    with plt.rc_context({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(8.2, 6.2))
        y, ticks, labels = 0.0, [], []
        for obj, lab, c in order:
            if obj is None:
                y += 0.35
                ax.text(-0.015, -y, lab.upper(), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9, color=MUTED, fontweight="bold")
                y += 0.75
                continue
            if obj not in runs_:
                continue
            v = np.array(runs_[obj])
            ax.barh(-y, v.mean(), height=0.72, color=c, zorder=2)
            ax.errorbar(v.mean(), -y, xerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none", ecolor=INK, elinewidth=1.3, capsize=3.5, zorder=3)
            ax.text(1.5, -y, f"{v.mean():.1f}", ha="left", va="center", fontsize=11, fontweight="bold", color=SURFACE, zorder=4)
            ticks.append(-y); labels.append(lab); y += 1
        ty = 100 * np.mean(t["hard"])
        ax.axvline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1.3, zorder=1)
        ax.text(ty - 0.8, 0.75, f"full pipeline {ty:.1f}", ha="right", va="center", fontsize=10.5, color=INK)
        ax.set_yticks(ticks); ax.set_yticklabels(labels); ax.set_ylim(-y + 0.3, 1.3); ax.set_xlim(0, 82)
        style(ax, xlabel="Accuracy on hard samples (%)", ylabel=None, ylim=None)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=F.GRID, linewidth=0.8)
        ax.set_title(f"End-to-end student (pixels to answer, {params:,} parameters)", fontsize=12)
        ax.text(1.0, -0.135, "bar: mean of 5 runs   whisker: lowest to highest run", transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
        save(fig, "distill_e2e_bars", f"End-to-end student ({params:,} parameters: a CNN on both cameras' frames, attention around each object, the Part 1 recurrent head), "
             "trained without a teacher and with each distillation loss from the full pipeline. Hard samples of the unseen test subjects, mean over 10-90% of the reach; "
             "five runs each with the same starting weights and data order.", "results/e2e/*_s*.json (experiments/e2e.py)")


# ---------------------------------------------------------------------------- tables
# weights of the teacher's person detector and pose estimator (rtmlib "performance": YOLOX-m + RTMW-x 384x288),
# counted from the ONNX initializers in ~/.cache/rtmlib/hub/checkpoints/
POSE_PARAMS = {"person detector": 25_338_489, "pose estimator": 57_321_208}


def fig_e2e_diagram(inputs_below: bool = True) -> None:
    """inputs_below: each frame's input enters its GRU cell from below (unrolled RNN); otherwise one arrow into the first cell."""
    import e2e
    from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
    m = e2e.Student()
    n = lambda *mods: sum(p.numel() for mod in mods for p in mod.parameters())
    cnn, pool, gru, total = n(m.cnn), n(m.att_f, m.att_r, m.tok), n(m.temporal), n(m)
    full = sum(POSE_PARAMS.values()) + teacher(KEY)["params"]
    fig, ax = plt.subplots(figsize=(10.9, 2.7)); ax.set_xlim(0, 10.9); ax.set_ylim(0, 2.7); ax.set_aspect("equal"); ax.axis("off")
    yc, side, edge = 1.8, matplotlib.colors.to_hex(np.array(matplotlib.colors.to_rgb(ORANGE)) * 0.75), dict(edgecolor=SURFACE, linewidth=0.8)
    xs = [1.0, 3.1, 5.2, 7.8, 9.9]

    # input: two camera frames with the objects marked
    x = xs[0]
    for dx, dy, fc in [(-0.62, 0.02, PALE), (-0.38, -0.2, SURFACE)]:
        ax.add_patch(Rectangle((x + dx, yc + dy - 0.3), 1.0, 0.72, facecolor=fc, edgecolor=MUTED, linewidth=1))
    for u, v in [(0.25, 0.25), (0.5, 0.1), (0.75, 0.3), (0.4, 0.45)]:
        ax.add_patch(Circle((x - 0.38 + u, yc - 0.5 + v), 0.045, facecolor=ORANGE, edgecolor="none"))
    # CNN: stacked feature maps, smaller and deeper
    x = xs[1] - 0.68
    for h, w in [(1.0, 0.07), (0.78, 0.11), (0.58, 0.16), (0.42, 0.22)]:
        y0, d = yc - h / 2, 0.12
        ax.add_patch(Polygon([(x, y0 + h), (x + d, y0 + h + d), (x + w + d, y0 + h + d), (x + w, y0 + h)], facecolor=PALE_ORANGE, **edge))
        ax.add_patch(Polygon([(x + w, y0), (x + w + d, y0 + d), (x + w + d, y0 + h + d), (x + w, y0 + h)], facecolor=side, **edge))
        ax.add_patch(Rectangle((x, y0), w, h, facecolor=ORANGE, **edge))
        x += w + 0.24
    # pooling: a feature grid, the area around one object gathered into one vector
    x, g = xs[2] - 0.7, 0.2
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((x + i * g, yc - 0.4 + j * g), g, g, facecolor=PALE, edgecolor=SURFACE, linewidth=1))
    for r, al in [(0.26, 0.18), (0.17, 0.3)]:
        ax.add_patch(Circle((x + 0.5, yc + 0.05), r, facecolor=ORANGE, alpha=al, edgecolor="none"))
    ax.add_patch(Circle((x + 0.5, yc + 0.05), 0.05, facecolor=ORANGE, edgecolor="none"))
    arrow(ax, x + 0.85, yc, x + 1.1, yc)
    for j in range(4):
        ax.add_patch(Rectangle((x + 1.18, yc - 0.3 + j * 0.15), 0.15, 0.15, facecolor=ORANGE, **edge))
    # GRU: one cell unrolled over time
    for i, dx in enumerate([-0.55, 0.0, 0.55]):
        ax.add_patch(FancyBboxPatch((xs[3] + dx - 0.17, yc - 0.12), 0.34, 0.34, boxstyle="round,pad=0,rounding_size=0.07", facecolor=ORANGE, edgecolor="none"))
        if inputs_below:
            arrow(ax, xs[3] + dx, yc - 0.45, xs[3] + dx, yc - 0.12)
        if i:
            arrow(ax, xs[3] + dx - 0.38, yc + 0.05, xs[3] + dx - 0.17, yc + 0.05)
    for dx, t in [(-0.55, "t-2"), (0.0, "t-1"), (0.55, "t")]:
        ax.text(xs[3] + dx, yc + 0.35, t, ha="center", va="center", fontsize=8, color=MUTED)
    # output: a probability for each object
    x = xs[4] - 0.55
    for j, v in enumerate([0.12, 0.75, 0.22, 0.08, 0.05]):
        ax.add_patch(Rectangle((x, yc + 0.32 - j * 0.17), 1.1 * v, 0.12, facecolor=ORANGE if j == 1 else GREY, edgecolor="none"))
    ax.plot([x, x], [yc - 0.4, yc + 0.48], color=MUTED, linewidth=0.8)

    for i in range(4):
        if i == 2 and inputs_below:     # one line from the attention output, branching up into every GRU cell
            ax.plot([xs[2] + 0.7, xs[3] - 0.85, xs[3] - 0.85, xs[3] + 0.55], [yc, yc, yc - 0.45, yc - 0.45], color=MUTED, linewidth=1.1, solid_joinstyle="miter")
            continue
        arrow(ax, xs[i] + (0.7 if i == 2 else 0.78), yc, xs[i + 1] - 0.8, yc)
    xm = (xs[2] + 0.7 + xs[3] - 0.85) / 2 if inputs_below else (xs[2] + 0.63 + xs[3] - 0.8) / 2
    ax.text(xm, yc + 0.08, "96 numbers\nper object\n(48 per camera)", ha="center", va="bottom", fontsize=8, color=MUTED, linespacing=1.15)
    labels = [("2 camera frames", "+ object positions"), ("CNN", f"{cnn:,} params"), ("attention", f"{pool:,} params"),
              ("GRU over time", f"{gru:,} params"), ("which object", "will be grasped")]
    for x, (a, b) in zip(xs, labels):
        ax.text(x, 1.0, a, ha="center", va="center", fontsize=10, color=INK, fontweight="bold")
        ax.text(x, 0.74, b, ha="center", va="center", fontsize=9.5, color=MUTED)
    ax.text(5.45, 0.2, f"total {total:,} parameters   ·   full teacher {full / 1e6:.0f}M (pose estimation + model)   ·   {full / total:.0f}× smaller",
            ha="center", va="center", fontsize=10.5, color=INK)
    save(fig, "e2e_diagram" if inputs_below else "e2e_diagram_no_inputs", f"End-to-end student: pixels from the two cameras to a probability over the objects, {total:,} parameters "
         f"(CNN {cnn:,}, attention {pool:,}, GRU {gru:,}). The full teacher is {full:,} parameters, almost all in the person detector "
         f"({POSE_PARAMS['person detector']:,}) and the pose estimator ({POSE_PARAMS['pose estimator']:,}).",
         "drawn by experiments/distill_figures.py; student from experiments/e2e.py")


def fig_e2e_vbars() -> None:
    """Same style as distill_bars, for the end-to-end student: bar = mean of 5 runs, whisker = lowest to highest run."""
    E = Path("results/e2e")
    runs_ = {}
    for q in E.glob("*_s*.json"):
        r = json.loads(q.read_text()); runs_.setdefault(r["objective"], []).append(100 * r["hard_mean"])
    t = teacher(KEY)
    full = sum(POSE_PARAMS.values()) + t["params"]
    params = json.loads(next(E.glob("label_s*.json")).read_text())["params"]
    losses = [("label", "no teacher", GREY), ("logit_kl", "KL", ORANGE), ("logit_l2", "score L2", "#f3a27f"),
              ("feat_l2", "feature L2", "#6250d6"), ("feat_cos", "feature cosine", "#a99cf0"), ("logit_kl+feat_l2", "KL + feature L2", "#8f3412")]
    names = {"logit_kl+feat_l2": "KL +\nfeature L2"}
    with plt.rc_context({"font.size": 12}):
        fig, ax = plt.subplots(figsize=(9.6, 4.6))
        for x, (obj, lab, c) in enumerate(losses):
            v = np.array(runs_[obj])
            ax.bar(x, v.mean(), width=0.72, color=c, zorder=2)
            ax.errorbar(x, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none", ecolor=INK, elinewidth=1.3, capsize=5, zorder=3)
            ax.text(x, 3, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=13, fontweight="bold", color=SURFACE, zorder=4)
        ty = 100 * np.mean(t["hard"])
        ax.axhline(ty, color=INK, linestyle=(0, (4, 2)), linewidth=1.3, zorder=1)
        ax.text(len(losses) - 0.5, ty + 1, f"full model {ty:.1f}", ha="right", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(len(losses))); ax.set_xticklabels([names.get(o, lab) for o, lab, _ in losses], fontsize=12)
        ax.set_xlim(-0.5, len(losses) - 0.5)
        style(ax, ylabel="Accuracy on hard samples (%)", ylim=(0, 90))
        ax.tick_params(axis="x", length=0)
        ax.set_title(f"End-to-end student  ·  {params:,} parameters  ·  {full / params:.0f}× smaller", loc="left", fontsize=13, fontweight="normal", color=INK, pad=10)
        ax.text(0.01, 0.99, "bar: mean of 5 runs\nwhisker: lowest to highest run", transform=ax.transAxes, ha="left", va="top", fontsize=9.5, color=MUTED)
        save(fig, "e2e_bars_vertical", f"The end-to-end student ({params:,} parameters, {full / params:.0f}x fewer than the full pipeline), without a teacher and with each distillation loss. "
             "Bars: mean of five runs; whiskers: lowest to highest run. Hard samples of the unseen test subjects, mean over 10-90% of the reach.",
             "results/e2e/*.json")

def tables() -> None:
    five, t = rows(KEY, "_5seeds"), teacher(KEY)
    body = []
    for obj in NAMES:
        v = runs(five[H, obj])
        body.append([NAMES[obj], " ".join(f"{x:.0f}" for x in v), f"{v.mean():.1f}", f"{v.std():.1f}", f"{v.min():.0f}"])
    body.append([f"teacher ({t['params']:,} parameters)", "", f"{100 * np.mean(t['hard']):.1f}", "", ""])
    table_png("distill_h4_runs_table", f"{five[H, 'label']['params']:,}-parameter two-camera students: hard samples, unseen people (accuracy %)",
              ["Loss", "five runs", "mean", "sd", "lowest"], body, bold_rows=(3,),
              note="Mean over 10-90% of the reach. Runs 1-5 share starting weights and data order across losses.")
    body = []
    for key, name in INPUTS:
        f, tt = rows(key, "_5seeds"), teacher(key)
        a, b = runs(f[H, "label"]), runs(f[H, "logit_kl"])
        body.append([name, f"{100 * np.mean(tt['hard']):.1f}", f"{f[H, 'label']['params']:,}", f"{a.mean():.1f} ({a.min():.0f})", f"{b.mean():.1f} ({b.min():.0f})", f"{b.mean() - a.mean():+.1f}"])
    table_png("distill_h4_inputs", "Smallest students (4 hidden units) for every input: hard samples, unseen people (accuracy %)",
              ["Input", "teacher", "student params", "no teacher (lowest run)", "with teacher, KL (lowest run)", "difference"], body,
              note="Five runs each; mean over 10-90% of the reach. Only the two-camera student collapses without a teacher.")


CAPTIONS: list[tuple[str, str, str]] = []


def save(fig, name: str, caption: str, source: str) -> None:
    F.save(fig, name, caption, source)
    CAPTIONS.append((name, caption, source))


def main() -> None:
    curves = per_run_curves()
    fig_diagram(); fig_equations(); fig_runs(); fig_small(); fig_bars(); fig_e2e(); fig_e2e_diagram(); fig_e2e_diagram(False); fig_e2e_vbars(); fig_over_reach(curves); fig_sizes(); tables()
    L = ["# Distillation figures", "", "Generated by `PYTHONPATH=experiments python experiments/distill_figures.py` from `results/distill/`. "
         "PNG (300 dpi) and PDF in [`../figures/`](../figures/); slide tables (PNG + CSV) in [`../figures/tables/slides/`](../figures/tables/slides/).", ""]
    for name, cap, src in CAPTIONS:
        L += [f"## `{name}`", "", f"![{name}](../figures/{name}.png)", "", cap, "", f"*Source: {src}*", ""]
    L += ["## Slide tables", "", "- `distill_h4_runs_table`: every run of the smallest two-camera student, per loss",
          "- `distill_h4_inputs`: the smallest students for all four inputs, with and without the teacher", ""]
    DOCS.write_text("\n".join(L))
    print("written", DOCS)


if __name__ == "__main__":
    main()
