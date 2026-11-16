"""Final tables for the documentation and the report, generated from the saved results.

    PYTHONPATH=experiments python experiments/make_tables.py <generation>

Writes
    docs/final_results.md                 every final number in one place
    docs/figures/tables/final_long.csv    every row / split / axis / group / progress as one long table
    docs/figures/tables/*.tex             booktabs tables ready for \\input{} in LaTeX
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

import evalkit as ek
from before_contact import dexycb
from before_contact.stream import PROGRESS

DOCS, TAB = Path("docs"), Path("docs/figures/tables")
MAIN = ("rgb_2d", "rgb_2d_lift", "rgbd_depth", "rgbd_all", "two_tri", "two_tri_2d", "gt_2d", "gt_3d")
HEAD = ("rgb_2d_lift", "rgbd_all", "two_tri_2d")
SINGLE = (("rgb_2d", "one RGB camera, 2D"), ("rgb_lift", "one RGB camera, learned lift"), ("rgbd_depth", "one RGB-D camera, depth lift"), ("two_tri", "two RGB cameras, triangulated"))
SHORT = {"resample": "resampled distractors", "loss": "layout model in the loss", "weights": "inverse-layout weights", "none": "no remedy"}
TARGETS = {0.2: 35, 0.3: 60, 0.5: 80, 0.6: 100}
HIST_INPUTS = (("rgb2d", "one RGB camera, 2D"), ("lift3d", "one RGB camera, learned lift"), ("depth3d", "one RGB-D camera, depth lift"), ("tri3d", "two RGB cameras, triangulated"))
HIST_VARIANTS = (("recurrent", "recurrent: every frame so far (in use)"), ("static, 8 frames from the start", "fixed: 8 frames spread from the first frame to now"),
                 ("static, last 8 frames", "fixed: the last 8 frames (0.27 s)"), ("current frame only", "fixed: the current frame only"))
SLIDE_Q = (0.2, 0.3, 0.5, 0.6, 0.8)                      # columns of the compact tables for slides
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3de"


def table_png(name: str, title: str, header: list[str], rows: list[list[str]], note: str = "", bold_rows=(), widths=None) -> None:
    """A table as an image for slides (PNG) plus the same cells as CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    widths = widths or [max(len(str(r[c])) for r in [header] + rows) + 2 for c in range(len(header))]
    widths[0] += max(0.0, max(len(note) * 0.66, len(title) * 1.0) + 2 - sum(widths))      # keep the title and the note inside the image
    W = sum(widths) * 0.095 + 0.4
    fig = plt.figure(figsize=(W, 0.36 * (len(rows) + 1) + 0.75 + (0.3 if note else 0)), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, sum(widths)); ax.set_ylim(-(len(rows) + 1) - (1.0 if note else 0.3), 1.6)
    ax.text(0.5, 0.9, title, fontsize=11, fontweight="bold", color=INK, va="center")
    x0 = np.concatenate([[0], np.cumsum(widths)])
    for r, cells in enumerate([header] + rows):
        y = -r - 0.5
        if r > 0:
            ax.plot([0.3, sum(widths) - 0.3], [-r, -r], color=INK if r == 1 else GRID, linewidth=1.0 if r == 1 else 0.6)
        for c, cell in enumerate(cells):
            left = c == 0
            ax.text(x0[c] + 0.5 if left else x0[c + 1] - 0.8, y, str(cell), ha="left" if left else "right", va="center", fontsize=9.5,
                    color=MUTED if r == 0 else INK, fontweight="bold" if (r - 1) in bold_rows else "normal")
    if note:
        ax.text(0.5, -(len(rows) + 1) - 0.5, note, fontsize=7.5, color=MUTED, va="center")
    (TAB / "slides").mkdir(parents=True, exist_ok=True)
    fig.savefig(TAB / "slides" / f"{name}.png", dpi=300); plt.close(fig)
    with open(TAB / "slides" / f"{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
PCT = [f"{100 * q:.0f}%" for q in PROGRESS]


def main(gen: str) -> None:
    d = json.loads((Path("results") / gen / "summary.json").read_text())
    meta = d["meta"]
    R = {(r["split"], r["method"], r["id"]): r for r in d["rows"]}
    row = lambda rid, method=ek.HEADLINE, split="test": R[(split, method, rid)]
    TAB.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ long csv
    with open(TAB / "final_long.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "bias_remedy", "row_id", "sensors", "input", "axis", "samples", "n", "reach_completed", "accuracy", "seed_std", "ci_lo", "ci_hi"])
        for r in d["rows"]:
            for axis in ("onset", "recording"):
                for g in ("all", "predictable", "hard"):
                    s = r[axis][g]
                    for i, q in enumerate(PROGRESS):
                        w.writerow([r["split"], r["method"], r["id"], r["sensor"], r["label"], axis, g, r["n"][g], q] +
                                   [f"{100 * s[k][i]:.2f}" for k in ("mean", "seed_std", "lo", "hi")])

    ci = lambda s: " | ".join(f"{100 * m:.1f} [{100 * a:.0f}–{100 * b:.0f}]" for m, a, b in zip(s["mean"], s["lo"], s["hi"]))
    pl = lambda s: " | ".join(f"{100 * m:.1f}" for m in s["mean"])
    hdr = lambda first: [f"| {first} | " + " | ".join(PCT) + " |", "|" + "---|" * (first.count("|") + 1 + len(PCT))]
    L = [f"# Final results ({gen})", "",
         "**This is the page to quote numbers from.** It is generated from `results/" + gen + "/summary.json` by `experiments/make_tables.py`; "
         "the same numbers as CSV and LaTeX tables are in `docs/figures/tables/`.", "",
         "## How to read the tables", "",
         f"- **Metric**: top-1 accuracy (%) over the candidate objects on the table (3 to 5 per scene). Mean of {len(meta['seeds'])} training seeds.",
         "- **Brackets**: 95% interval from resampling recordings 2,000 times (the two cameras of a recording are resampled together). "
         "It covers which recordings happen to be in the test set, not the choice of the two test subjects.",
         "- **Reach completed**: 0% = the reaching hand starts to move, 100% = first contact with the target (the *onset axis*). "
         "Tables on the *recording axis* (0% = first recorded frame) are given further down for comparison with the first version.",
         "- **Hard / predictable**: a model that sees only the object layout (no person) labels each sample. \"Predictable\" = it picks the target, "
         "\"hard\" = it does not. A model that reads the person scores alike on both.",
         "- **Bias remedy**: main tables use the *layout model in the loss*. A model that sees only the object layout is trained first and frozen. "
         "While the main model trains, the layout model's log-probabilities are added to its scores before the loss, so whatever the layout "
         "already explains earns the main model nothing and it has to learn from the person. At test time the layout model is removed and the "
         "main model runs on its own. The comparison with the other remedies is in its own section.",
         "- **Sensors**: every row states what it needs at test time. Object positions come from the dataset in all rows. "
         "No row uses the dataset's hand annotation at test time except the two ceiling rows.",
         "- **Test sets**: unseen subjects = subjects 8 and 9 (never used for training or for any choice); seen subjects = held-out recordings of the training subjects.", ""]

    r0 = row("rgbd_all")
    L += ["## 1. Main result: unseen subjects, hard samples, onset axis", "",
          f"{r0['n']['hard']} hard camera samples for one-camera rows, {row('two_tri')['n']['hard']} hard recordings for two-camera rows.", ""] + hdr("sensors | input")
    L += [f"| {row(i)['sensor']} | {row(i)['label']} | {ci(row(i)['onset']['hard'])} |" for i in MAIN] + [""]
    L += ["### Against the project targets (hard samples)", "", "| reach completed | target | one RGB camera | one RGB-D camera | two RGB cameras |", "|---|---|---|---|---|"]
    for q, t in TARGETS.items():
        i = PROGRESS.index(q)
        cells = []
        for rid in HEAD:
            s = row(rid)["onset"]["hard"]
            cells.append(f"{100 * s['mean'][i]:.0f} [{100 * s['lo'][i]:.0f}–{100 * s['hi'][i]:.0f}]{' ✓' if 100 * s['mean'][i] >= t else ''}")
        L.append(f"| {100 * q:.0f}% | {t} | " + " | ".join(cells) + " |")
    L += ["", "Rows used: " + "; ".join(f"{row(i)['sensor']} = {row(i)['label']}" for i in HEAD) + ".", ""]

    L += ["## 2. Unseen subjects, all samples, onset axis", ""] + hdr("sensors | input")
    L += [f"| {row(i)['sensor']} | {row(i)['label']} | {ci(row(i)['onset']['all'])} |" for i in MAIN]
    L += [f"| no person | object layout only | {pl(row('layout_cam', 'none')['onset']['all'])} |", ""]

    ctx = ek.Context("test")
    P = {m: {rid: (p, lvl) for rid, _, _, p, lvl in ek.rows(ek.load_probs(gen, m, "test"), ctx)} for m in (ek.HEADLINE, ek.ALTERNATIVE)}
    L += [f"## 3. Did the model learn the layout? Predictable against hard samples (unseen subjects, onset axis, {SHORT[ek.HEADLINE]})", "",
          "The layout model is not used at test time, so these are the main model's own predictions. If it had learned the layout shortcut it would "
          "score higher on predictable samples (where the layout points at the target) than on hard ones. \"Gap\" = predictable minus hard in points, "
          "with the 95% interval; an interval that contains zero means no layout advantage can be shown.", ""] + hdr("sensors | input | samples")
    for i in MAIN[:6]:
        for g in ("predictable", "hard", "all"):
            L.append(f"| {row(i)['sensor']} | {row(i)['label']} | {g} ({row(i)['n'][g]}) | {pl(row(i)['onset'][g])} |")
        ds, g, on, cluster = ctx.view(P[ek.HEADLINE][i][1])
        mean, (lo, hi) = ek.bootstrap_gap(ek.credit(P[ek.HEADLINE][i][0], ds, ek.cut_onset(ds.length, on)).mean(0), g, cluster)
        L.append(f"| | | **gap** | " + " | ".join(f"{100 * m:+.0f} [{100 * x:+.0f}, {100 * y:+.0f}]" for m, x, y in zip(mean, lo, hi)) + " |")
    L += ["", "For reference, the same inputs trained with no remedy (gap only):", ""] + hdr("sensors | input | samples")
    for rid, name in SINGLE:
        r = row(rid, "none")
        L.append(f"| {r['sensor']} | {r['label']} | gap, no remedy | " + " | ".join(f"{100 * (a - b):+.0f}" for a, b in zip(r["onset"]["predictable"]["mean"], r["onset"]["hard"]["mean"])) + " |")
    L.append("")

    # ------------------------------------------------------------------ bias remedies
    L += ["## 4. Bias remedies compared (unseen subjects, onset axis)", "",
          "Every single input was trained with each remedy. \"Gap\" = predictable minus hard, mean over 10–60% of the reach; zero means no layout advantage is left.", "",
          "| input | remedy | hard 20% | hard 30% | hard 50% | hard 60% | predictable 20% | predictable 30% | predictable 50% | predictable 60% | gap |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    idx = [PROGRESS.index(q) for q in (0.2, 0.3, 0.5, 0.6)]
    for rid, name in SINGLE:
        for m in ("none", "weights", "loss", "resample"):
            r = row(rid, m)
            h, p = np.array(r["onset"]["hard"]["mean"]), np.array(r["onset"]["predictable"]["mean"])
            L.append(f"| {name} | {SHORT[m]} | " + " | ".join(f"{100 * h[i]:.1f}" for i in idx) + " | " + " | ".join(f"{100 * p[i]:.1f}" for i in idx) + f" | {100 * (p[:6] - h[:6]).mean():+.1f} |")
    L.append("")

    # paired differences resample - loss on hard samples and on all samples
    L += ["### Resampled distractors minus layout model in the loss (paired over the same samples; points, 95% interval)", ""] + hdr("row | samples")
    for rid in ("rgb_2d", "rgb_2d_lift", "rgbd_depth", "rgbd_all", "two_tri", "two_tri_2d"):
        lvl = P["resample"][rid][1]
        ds, g, on, cluster = ctx.view(lvl)
        cut = ek.cut_onset(ds.length, on)
        a, b = ek.credit(P["resample"][rid][0], ds, cut).mean(0), ek.credit(P["loss"][rid][0], ds, cut).mean(0)
        for name, mask in (("hard", ~g), ("all", np.ones(ds.M, bool))):
            mean, (lo, hi) = ek.bootstrap_diff(a, b, mask, cluster)
            L.append(f"| {row(rid)['sensor']}: {row(rid)['label']} | {name} | " + " | ".join(f"{100 * m:+.1f} [{100 * x:+.0f}, {100 * y:+.0f}]" for m, x, y in zip(mean, lo, hi)) + " |")
    L.append("")

    for m in (ek.ALTERNATIVE,):
        L += [f"### Main rows with the other remedy ({SHORT[m]}), hard samples", ""] + hdr("sensors | input")
        L += [f"| {row(i, m)['sensor']} | {row(i, m)['label']} | {ci(row(i, m)['onset']['hard'])} |" for i in MAIN] + [""]

    # ------------------------------------------------------------------ other views
    L += [f"## 5. Seen subjects, unseen recordings (onset axis, {SHORT[ek.HEADLINE]})", ""] + hdr("sensors | input | samples")
    for i in MAIN[:6]:
        for g in ("all", "hard"):
            L.append(f"| {row(i)['sensor']} | {row(i)['label']} | {g} ({row(i, split='test_seen')['n'][g]}) | {pl(row(i, split='test_seen')['onset'][g])} |")
    L.append("")
    L += ["## 6. Recording axis (0% = first recorded frame), unseen subjects, hard samples", "",
          "For comparison with the first version of the project, which was scored on this axis.", ""] + hdr("sensors | input")
    L += [f"| {row(i)['sensor']} | {row(i)['label']} | {ci(row(i)['recording']['hard'])} |" for i in MAIN] + [""]
    L += ["## 7. All inputs and combinations (unseen subjects, hard samples, onset axis)", ""] + hdr("sensors | input")
    L += [f"| {r['sensor']} | {r['label']} | {pl(r['onset']['hard'])} |" for (s, m, _), r in R.items() if s == "test" and m == ek.HEADLINE] + [""]

    fr = Path("results") / gen / "frame_rate.md"
    if fr.exists():
        L += ["## 8. Frame budget", ""] + fr.read_text().replace("\n## ", "\n### ").split("\n")[2:] + [""]
    pe = Path("results") / gen / "pose_error.json"
    if pe.exists():
        e = json.loads(pe.read_text())
        L += ["## 9. 3D error of the reaching hand's centre (unseen subjects, annotated frames)", "", "| how 3D is obtained | median (cm) | 90th percentile (cm) | frames |", "|---|---|---|---|"]
        L += [f"| {n} | {e[k]['median']:.1f} | {e[k]['p90']:.1f} | {e[k]['frames']} |" for k, n in (("lift", "one RGB camera: learned lift"), ("depth", "one RGB-D camera: depth image"), ("tri", "two RGB cameras: triangulation"))] + [""]
    # ------------------------------------------------------------------ timing in seconds
    secs, timing = (0.5, 0.4, 0.3, 0.2, 0.1), []
    L += ["## 10. Timing in seconds (unseen subjects)", "",
          f"Accuracy at a fixed time before contact, counting only frames at or after motion onset. The median reach lasts "
          f"{np.median((ctx.cam.length - ctx.on_cam) / dexycb.FPS):.2f} s from onset to contact. \"Decided for good\" = the share of the reach after which the "
          "prediction (seeds combined) is on the target and never leaves it; \"never\" = still wrong at the last frame before contact.", "",
          "| sensors | samples | " + " | ".join(f"{x:g} s before" for x in secs) + " | decided for good, median | never |", "|---|---|" + "---|" * (len(secs) + 2)]
    for rid in HEAD:
        p, lvl = P[ek.HEADLINE][rid]
        ds, g, on, _ = ctx.view(lvl)
        top = ek.gm(*p).argmax(-1) == ds.y[:, None]
        settle = []
        for i in range(ds.M):
            wrong = np.flatnonzero(~top[i, : ds.length[i]])
            first = 0 if len(wrong) == 0 else wrong[-1] + 1
            settle.append(np.inf if first >= ds.length[i] else max(0.0, (first - on[i]) / max(1, ds.length[i] - on[i])))
        settle = np.array(settle)
        for name, mask in (("hard", ~g), ("all", np.ones(ds.M, bool))):
            acc = []
            for x in secs:
                k = int(round(x * dexycb.FPS)); ok = mask & (ds.length - k >= on)
                acc.append(100 * ek.credit(p[:, ok], ds.subset(ok), (ds.length - k)[ok][:, None]).mean())
            timing.append((row(rid)["sensor"], name, acc, 100 * np.median(settle[mask]), 100 * np.isinf(settle[mask]).mean()))
            L.append(f"| {row(rid)['sensor']} | {name} ({int(mask.sum())}) | " + " | ".join(f"{a:.0f}" for a in acc) + f" | {timing[-1][3]:.0f}% of the reach | {timing[-1][4]:.0f}% |")
    L.append("")

    # ------------------------------------------------------------------ history study (development folds)
    log = Path("results/dev/log.jsonl")
    hist = {}
    if log.exists():
        hist = {r["name"]: r for r in map(json.loads, log.read_text().splitlines()) if r["name"].startswith("history | ")}
    if hist:
        L += ["## 11. How the history is supplied (development folds, not the test subjects)", "",
              "The recurrent model reads every frame from the first recorded one to the current one. It is compared with models given a fixed set of "
              "frames instead. Subject-wise cross-validation inside the training subjects, 2 seeds, layout model in the loss, recording axis, hard samples "
              "(`experiments/g27_history.py`).", ""] + hdr("input | model")
        for key, name in HIST_INPUTS:
            for v, vn in HIST_VARIANTS:
                if f"history | {key} | {v}" in hist:
                    L.append(f"| {name} | {vn} | " + " | ".join(f"{100 * x:.1f}" for x in hist[f"history | {key} | {v}"]["hard"]) + " |")
        L.append("")
    L += ["## Configuration", "", "```json", json.dumps(meta, indent=1), "```", ""]
    (DOCS / "final_results.md").write_text("\n".join(L))

    # ------------------------------------------------------------------ LaTeX
    def tex(path: str, caption: str, label: str, rows: list[tuple[str, str, dict]], with_ci: bool = False) -> None:
        cols = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        out = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\resizebox{\\textwidth}{!}{", "\\begin{tabular}{ll" + "r" * len(cols) + "}", "\\toprule",
               "Sensors & Input & " + " & ".join(f"{100 * q:.0f}\\%" for q in cols) + " \\\\", "\\midrule"]
        prev = None
        for sensor, label_, s in rows:
            if prev is not None and sensor != prev:
                out.append("\\midrule")
            cells = [f"{100 * s['mean'][PROGRESS.index(q)]:.1f}" + (f"\\,{{\\scriptsize$\\pm${100 * (s['hi'][PROGRESS.index(q)] - s['lo'][PROGRESS.index(q)]) / 2:.0f}}}" if with_ci else "") for q in cols]
            out.append(f"{sensor if sensor != prev else ''} & {label_} & " + " & ".join(cells) + " \\\\")
            prev = sensor
        out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
        (TAB / path).write_text("\n".join(out).replace("%", "\\%").replace("\\\\%", "\\%"))

    esc = lambda s: s.replace("&", "\\&")
    rows_of = lambda g, axis="onset", method=ek.HEADLINE: [(esc(row(i, method)["sensor"].replace("ceiling: dataset hand annotation", "dataset hand (ceiling)")), esc(row(i, method)["label"]), row(i, method)[axis][g]) for i in MAIN]
    tex("main_hard_onset.tex", f"Top-1 accuracy (\\%) on hard samples of unseen subjects against reach completion (0\\% = motion onset). Mean of {len(meta['seeds'])} seeds; $\\pm$ half-width of the 95\\% interval over recordings.",
        "tab:main-hard", rows_of("hard"), with_ci=True)
    tex("main_all_onset.tex", "Top-1 accuracy (\\%) on all samples of unseen subjects against reach completion (0\\% = motion onset).", "tab:main-all", rows_of("all"), with_ci=True)
    tex("main_predictable_onset.tex", "Top-1 accuracy (\\%) on predictable samples of unseen subjects against reach completion (0\\% = motion onset); compare with Table~\\ref{tab:main-hard}.", "tab:main-predictable", rows_of("predictable"), with_ci=True)
    tex("main_hard_recording.tex", "Top-1 accuracy (\\%) on hard samples of unseen subjects on the recording axis (0\\% = first recorded frame).", "tab:main-hard-recording", rows_of("hard", "recording"))
    bias = []
    for rid, name in SINGLE:
        for m in ("none", "weights", "loss", "resample"):
            for g in ("predictable", "hard"):
                bias.append((name, f"{SHORT[m]}, {g}", row(rid, m)["onset"][g]))
    tex("bias_remedies.tex", "Bias remedies: accuracy (\\%) on predictable and hard samples of unseen subjects for each single input (0\\% = motion onset).", "tab:bias", bias)
    # ------------------------------------------------------------------ compact tables for slides (PNG + CSV)
    qi = [PROGRESS.index(q) for q in SLIDE_Q]
    qh = [f"{100 * q:.0f}%" for q in SLIDE_Q]
    short = {"rgb_2d_lift": "One RGB camera", "rgbd_all": "One RGB-D camera", "two_tri_2d": "Two RGB cameras", "gt_3d": "Ceiling: dataset 3D hand"}
    cells = lambda s: [f"{100 * s['mean'][i]:.0f}" for i in qi]
    v1 = Path("results/v1/summary_layout.csv")
    first = []
    if v1.exists():
        vr = [float(r["acc_mean"]) for r in csv.DictReader(open(v1)) if r["split"] == "test" and r["method"] == "arm+hand" and r["num_frames"] == "8" and r["subset"] == "hard"]
        first = [["First version (recording axis)"] + [f"{100 * vr[i]:.0f}" for i in qi]]
    tgt = [["Target set at the start"] + [f"{TARGETS[q]}" if q in TARGETS else "" for q in SLIDE_Q]]
    for g, title in (("hard", "Accuracy (%) on hard samples, unseen subjects"), ("all", "Accuracy (%) on all samples, unseen subjects")):
        body = [[short[i]] + cells(row(i)["onset"][g]) for i in short]
        extra = (tgt + first) if g == "hard" else [["Object layout only (no person)"] + cells(row("layout_cam", "none")["onset"]["all"])]
        table_png(f"main_{g}", title, ["Reach completed"] + qh, extra + body, bold_rows=[len(extra) + 2],
                  note=f"Mean of {len(meta['seeds'])} seeds. Reach completed is measured from the moment the hand starts to move. 95% interval about ±7 (one camera), ±9 (two cameras).")
    gaps = []
    for i in HEAD:
        ds, g, on, cluster = ctx.view(P[ek.HEADLINE][i][1])
        mean, _ = ek.bootstrap_gap(ek.credit(P[ek.HEADLINE][i][0], ds, ek.cut_onset(ds.length, on)).mean(0), g, cluster)
        gaps.append([short[i]] + [f"{100 * mean[k]:+.0f}" for k in qi])
    r = row("rgb_2d", "none")
    gaps.append(["No remedy (one RGB camera, 2D)"] + [f"{100 * (r['onset']['predictable']['mean'][k] - r['onset']['hard']['mean'][k]):+.0f}" for k in qi])
    table_png("layout_gap", "Layout advantage left: predictable minus hard accuracy (points)", ["Reach completed"] + qh, gaps,
              note="0 = the model does no better where the table layout gives the answer away. 95% interval about ±10 points.")
    table_png("predictable_hard_all", "The same models on predictable, hard and all samples (accuracy %, unseen subjects)", ["Reach completed"] + qh,
              [[f"{short[i]}: {g}"] + cells(row(i)["onset"][g]) for i in HEAD for g in ("predictable", "hard", "all")],
              note="Predictable = the layout alone points at the target; hard = it points at another object.")
    table_png("seconds_before_contact", "Accuracy (%) at a fixed time before contact, hard samples", ["Time before contact"] + [f"{x:g} s" for x in secs] + ["decided for good by"],
              [[short[rid]] + [f"{a:.0f}" for a in t[2]] + [f"{t[3]:.0f}% of reach"] for rid, t in zip(HEAD, [t for t in timing if t[1] == "hard"])],
              note="Decided for good = median share of the reach after which the prediction is right and never changes again.")
    if pe.exists():
        table_png("hand_position_error", "How well each set-up locates the hand in 3D", ["Set-up", "median error", "90th percentile"],
                  [[n, f"{e[k]['median']:.1f} cm", f"{e[k]['p90']:.1f} cm"] for k, n in (("lift", "One RGB camera: learned lift"), ("depth", "One RGB-D camera: depth image"), ("tri", "Two RGB cameras: triangulation"))])
    if hist:
        hq = [1, 2, 4, 6]
        table_png("history_study", "How the history is supplied (hard samples, development folds, accuracy %)", ["Input / model"] + [f"{100 * PROGRESS[i]:.0f}%" for i in hq],
                  [[f"{name}: {vn.split(':')[0] if v == 'recurrent' else vn.replace('fixed: ', '')}"] + [f"{100 * hist[f'history | {key} | {v}']['hard'][i]:.0f}" for i in hq]
                   for key, name in HIST_INPUTS for v, vn in HIST_VARIANTS], note="Recurrent = reads every frame from the first one to now (the model in use).")
    idx = [r for r in SINGLE]
    table_png("bias_remedies_gap", "Layout advantage by training scheme (points, mean over 10-60% of the reach)", ["Input", "no remedy", "inverse weights", "layout model in the loss", "resampled distractors"],
              [[name] + [f"{100 * (np.array(row(rid, m)['onset']['predictable']['mean'][:6]) - np.array(row(rid, m)['onset']['hard']['mean'][:6])).mean():+.0f}" for m in ("none", "weights", "loss", "resample")] for rid, name in idx])
    readme = ["# Tables", "", "Generated by `experiments/make_tables.py` from the saved predictions; do not edit by hand.", "",
              "| file | use | content |", "|---|---|---|",
              "| `final_long.csv` | analysis | every row, split, remedy, axis and sample group with seed spread and intervals, one line per number |",
              "| `*.tex` | report | `\\input{}`-ready `table*` environments; they need `booktabs` and `graphicx` (tables are scaled to the text width) |",
              "| `main_hard_onset.tex` | report | main table: hard samples, unseen subjects, with interval half-widths |",
              "| `main_predictable_onset.tex` | report | the same models on predictable samples |",
              "| `main_all_onset.tex` | report | the same models on all samples |",
              "| `main_hard_recording.tex` | report appendix | hard samples on the recording axis |",
              "| `bias_remedies.tex` | report appendix | every single input with every training scheme, predictable and hard |",
              "| `bias_gap.csv`, `before_motion_*.csv` | analysis | data behind `bias_gap_summary` and `time_before_motion_*` |",
              "| `slides/*.png` + `.csv` | slides | compact tables as images (300 dpi) with the same cells as CSV for pasting into a slide table |", ""]
    (TAB / "README.md").write_text("\n".join(readme))
    print("written", DOCS / "final_results.md", "and", TAB)


if __name__ == "__main__":
    main(sys.argv[1])
