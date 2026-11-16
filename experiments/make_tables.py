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
from before_contact.stream import PROGRESS

DOCS, TAB = Path("docs"), Path("docs/figures/tables")
MAIN = ("rgb_2d", "rgb_2d_lift", "rgbd_depth", "rgbd_all", "two_tri", "two_tri_2d", "gt_2d", "gt_3d")
HEAD = ("rgb_2d_lift", "rgbd_all", "two_tri_2d")
SINGLE = (("rgb_2d", "one RGB camera, 2D"), ("rgb_lift", "one RGB camera, learned lift"), ("rgbd_depth", "one RGB-D camera, depth lift"), ("two_tri", "two RGB cameras, triangulated"))
SHORT = {"resample": "resampled distractors", "loss": "layout model in the loss", "weights": "inverse-layout weights", "none": "no remedy"}
TARGETS = {0.2: 35, 0.3: 60, 0.5: 80, 0.6: 100}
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
    L += ["## Configuration", "", "```json", json.dumps(meta, indent=1), "```", ""]
    (DOCS / "final_results.md").write_text("\n".join(L))

    # ------------------------------------------------------------------ LaTeX
    def tex(path: str, caption: str, label: str, rows: list[tuple[str, str, dict]], with_ci: bool = False) -> None:
        cols = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        out = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\begin{tabular}{ll" + "r" * len(cols) + "}", "\\toprule",
               "Sensors & Input & " + " & ".join(f"{100 * q:.0f}\\%" for q in cols) + " \\\\", "\\midrule"]
        prev = None
        for sensor, label_, s in rows:
            if prev is not None and sensor != prev:
                out.append("\\midrule")
            cells = [f"{100 * s['mean'][PROGRESS.index(q)]:.1f}" + (f"\\,{{\\scriptsize$\\pm${100 * (s['hi'][PROGRESS.index(q)] - s['lo'][PROGRESS.index(q)]) / 2:.0f}}}" if with_ci else "") for q in cols]
            out.append(f"{sensor if sensor != prev else ''} & {label_} & " + " & ".join(cells) + " \\\\")
            prev = sensor
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""]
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
    print("written", DOCS / "final_results.md", "and", TAB)


if __name__ == "__main__":
    main(sys.argv[1])
