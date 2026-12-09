"""Build the presentation kit: one folder per slide with the material to show, plus worked examples.

    PYTHONPATH=experiments python experiments/presentation.py <generation> [--no-examples]

Writes

    presentation/README.md                  the slide-by-slide outline (what to show, what to say, why there)
    presentation/slides/NN_<name>/          the figures, tables and clips of slide NN, copied from docs/figures/
    presentation/backup/                    material for likely questions
    presentation/examples/<X>_.../          worked examples: one test reach each, as four still images at
                                            20 / 40 / 60 / 80% of the reach and a clip that pauses at those points
    presentation/tables/                    every slide table as an image and as CSV

Nothing here is new data: figures and tables are copies of the generated files in docs/figures/, and the
examples are drawn from the saved predictions of the final run (unseen subjects). The outline text lives in
SLIDES below, so the README and the folders cannot drift apart.

Examples are chosen by a fixed rule, not by eye: hard samples with at least four candidate objects, sorted by
the point from which the two-camera model's top guess is the target and stays the target. Example A is first
right at 20% of the reach, B at 40%, C at 60%, D at 80%.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evalkit as ek
from common import cfg, recs
from before_contact import dexycb, stream
from qualitative import INK, LETTERS, MUTED, OBJ_COLORS, SURFACE, Example, draw_scene

OUT, FIG = Path("presentation"), Path("docs/figures")
STEPS = (0.2, 0.4, 0.6, 0.8)
MODEL, MODEL_NAME = "two_tri_2d", "two RGB cameras"
GOOD, BAD = "#0e7a52", "#b3261e"


# ---------------------------------------------------------------------------- worked examples
def guess(ex: Example, t: int) -> int:
    return int(ex.p[MODEL][min(t, ex.length - 1)][: ex.n].argmax())


def render(ex: Example, t: int, path: Path, dpi: int, note: str = "", label: str = "") -> None:
    """One 16:9 frame: the camera image with keypoints and lettered objects, and the model's probabilities beside it."""
    seen = t < ex.length
    fig = plt.figure(figsize=(9.6, 5.4), facecolor=SURFACE)
    draw_scene(fig.add_axes([0.015, 0.05, 0.62, 0.78]), ex, min(t, ex.length + 5), observed=seen)
    tt = min(t, ex.length - 1)
    if seen:
        q = (t - ex.onset) / max(1, ex.length - ex.onset)
        head = "before the hand moves" if t < ex.onset else f"{100 * q:.0f}% of the reach"
        sub = f"{round((ex.length - t) * 1000 / dexycb.FPS)} ms before contact"
    else:
        head, sub = "contact", "the model never sees this frame"
    fig.text(0.015, 0.92, label or head, fontsize=20, fontweight="bold", color=INK, va="center")
    fig.text(0.635, 0.92, sub, fontsize=11, color=MUTED, va="center", ha="right")
    ax = fig.add_axes([0.80, 0.34, 0.185, 0.46])
    p, g = ex.p[MODEL][tt][: ex.n], guess(ex, tt)
    ax.barh(range(ex.n), p, color=[OBJ_COLORS[n] for n in range(ex.n)], alpha=0.9, height=0.62, linewidth=0)
    ax.set_xlim(0, 1); ax.set_ylim(ex.n - 0.5, -0.5)
    ax.axvline(1 / ex.n, color=MUTED, linewidth=0.7, linestyle=(0, (2, 2)))
    ax.set_yticks(range(ex.n)); ax.set_yticklabels([f"{LETTERS[n]}  {ex.names[n]}" for n in range(ex.n)], fontsize=9.5, color=INK)
    for n, lab in enumerate(ax.get_yticklabels()):
        lab.set_fontweight("bold" if n == g else "normal")
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"], fontsize=8, color=MUTED); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Model's probability per object", fontsize=10, color=INK, loc="left", pad=8, x=-0.55)
    ok = g == ex.y
    fig.text(0.655, 0.225, f"Guess: {LETTERS[g]}, {ex.names[g]}", fontsize=12, fontweight="bold", color=INK, va="center")
    fig.text(0.655, 0.17, "correct" if ok else f"wrong (target: {LETTERS[ex.y]}, {ex.names[ex.y]})", fontsize=10.5, color=GOOD if ok else BAD, va="center")
    fig.text(0.655, 0.075, f"Model: {MODEL_NAME}. Dotted line: chance.\nWhite skeleton: estimated keypoints.", fontsize=7.5, color=MUTED, va="center")
    if note:
        fig.text(0.015, 0.018, note, fontsize=8, color=MUTED, va="bottom")
    fig.savefig(path, dpi=dpi); plt.close(fig)


def example(ex: Example, folder: Path, label: str) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, q in enumerate(STEPS):
        t = ex.frame_at(q)
        render(ex, t, folder / f"step_{k + 1}_at_{100 * q:.0f}_percent.png", 150, label=f"{100 * q:.0f}% of the reach")
        rows.append("right" if guess(ex, t) == ex.y else f"wrong ({ex.names[guess(ex, t)]})")
    render(ex, ex.length, folder / "step_5_contact.png", 150)
    tmp = folder / "_frames"; tmp.mkdir(exist_ok=True)
    stops, k = {ex.frame_at(q): q for q in STEPS}, 0
    for t in range(0, ex.length + 8):
        hold = 15 if t in stops else 1                                   # 1.5 s still at each step (10 frames per second)
        note = f"paused at {100 * stops[t]:.0f}% of the reach" if t in stops else ""
        render(ex, t, tmp / f"{k:04d}.png", 133, note)
        for j in range(1, hold):
            shutil.copy(tmp / f"{k:04d}.png", tmp / f"{k + j:04d}.png")
        k += hold
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(folder / "clip_with_pauses.mp4")], check=True)
    shutil.rmtree(tmp)
    return rows


def build_examples(gen: str) -> list[str]:
    ctx = ek.Context("test")
    P = ek.load_probs(gen, ek.HEADLINE, "test")
    probs = {rid: (ek.gm(*p), level) for rid, _, _, p, level in ek.rows(P, ctx)}
    by_key = {stream.sample_key(r): r for r in recs()}
    ds = ctx.cam
    exs = [Example(ctx, probs, i, by_key[ds.key[i]]) for i in range(ds.M) if ds.key[i].startswith(str(cfg["data"]["serials"][0]))]
    lines = ["| folder | first right at | subject / recording | target | other objects | guess at 20 / 40 / 60 / 80% |", "|---|---|---|---|---|---|"]
    root = OUT / "examples"
    if root.exists():
        shutil.rmtree(root)
    for letter, q in zip("ABCD", STEPS):
        want = [s >= q for s in STEPS]                                  # wrong before q, right from q on
        fit = [e for e in exs if e.hard and e.n >= 4 and [guess(e, e.frame_at(s)) == e.y for s in STEPS] == want
               and all(guess(e, t) == e.y for t in range(e.frame_at(q), e.length))]
        if not fit:
            continue
        ex = sorted(fit, key=lambda e: (-e.n, e.rec["sequence"]))[0]
        name = f"{letter}_first_right_at_{100 * q:.0f}_percent"
        rows = example(ex, root / name, name)
        lines.append(f"| `examples/{name}/` | {100 * q:.0f}% | {ex.rec['subject']} / {ex.rec['sequence']} | {LETTERS[ex.y]} {ex.names[ex.y]} | "
                     f"{', '.join(f'{LETTERS[n]} {ex.names[n]}' for n in range(ex.n) if n != ex.y)} | {' / '.join(rows)} |")
        print(root / name, flush=True)
    return lines


# ---------------------------------------------------------------------------- the outline
Q = "qualitative/"
T = "tables/slides/"
E = "@examples/"          # material from presentation/examples/, referenced in place (not copied)
SLIDES = [
    dict(name="title", star=True, minutes=0.3, title="Before Contact: Early Prediction of Human-Object Interactions",
         show=[(E + "A_first_right_at_20_percent/clip_with_pauses.mp4", "muted loop behind the title")],
         say=["Names, course.", "Let the clip run: people understand the task from the video before a word is said."],
         why="The clip is the fastest definition of the problem."),
    dict(name="task", star=True, minutes=1.0, title="Which object will be picked up? Answer before the hand arrives.",
         show=[("diagram_timeline.png", "strip at the bottom of the slide"), (Q + "storyboard_typical_*.png", "one storyboard; pick the clearest of the four")],
         say=["Input: camera frames and where the objects are. Output: one of the objects, updated at every frame. Success: right, and early.",
              "Define the axis once, out loud: 0% is the moment the hand starts to move, 100% is first contact. A reach lasts about 0.8 seconds.",
              "Data: DexYCB, ten people, 3 to 5 objects on a table. Two people are held out and never used until the final test."],
         why="Every later plot is 'accuracy against percent of the reach completed'. Define it before the first curve appears."),
    dict(name="motivation", star=False, minutes=0.5, title="Acting before the grasp needs prediction, not recognition.",
         show=[],
         say=["One motivating picture of your own (handover, shared workspace).",
              "Two lines on what exists: anticipation benchmarks predict the next action about a second ahead from first-person video; intent prediction in robotics mostly assumes motion capture.",
              "Ours: fixed cameras only, and accuracy reported over the whole reach."],
         why="Thirty seconds. Enough to say why early matters, then move on."),
    dict(name="first_attempt", star=False, minutes=0.8, title="Our first model was 48% right before the person had moved.",
         show=[("journey_v1_layout_bias.png", "show the left panel first (crop), reveal the right panel on the next slide")],
         say=["First version: eight frames, arm and hand keypoints, a small classifier. It looked like a success.",
              "Ask the room: how can it know before any motion?"],
         why="Sets up the turn of the story. This is the part people remember."),
    dict(name="the_table_gives_it_away", star=True, minutes=1.0, title="A model that never sees the person scores 41%.",
         show=[("bias_layout_only_accuracy.png", "chance 26% against layout-only 41%"), ("bias_object_positions.png", "targets sit in a narrower region than the other objects"),
               ("journey_v1_layout_bias.png", "now the right panel: hard samples")],
         say=["We trained a model on the object positions alone. No person. It is right 41% of the time; chance is 26%.",
              "The dataset places the object to be grasped in typical spots, and a model can learn that instead of the reach.",
              "From here on we split the test set with that layout-only model. 'Hard' samples are the ones where the table alone points at the wrong object. On those, our first model was at chance until the hand had almost arrived."],
         why="Introduces the two terms every later slide uses: layout-only model and hard samples."),
    dict(name="the_fix", star=True, minutes=1.3, title="Train next to a model that only knows the table.",
         show=[("diagram_layout_in_loss.png", "reveal the training row, then the test row"), ("final_predictable_vs_hard.png", "dashed = table helps, solid = table misleads"),
               (T + "layout_gap.png", "the same as numbers, if a table reads better in the room")],
         say=["Step 1: train the layout-only model and freeze it. It knows the shortcut.",
              "Step 2: train the real model with the layout model's opinion added to its scores. Whatever the table already explains earns the real model nothing, so it has to learn from the person.",
              "Step 3: at test time the layout model is thrown away. The real model runs alone, so it does not depend on this dataset's table habits.",
              "Did it work? Score the same model where the table helps and where it misleads. With no remedy the gap is 34 points at the start of the reach. With the layout model it is about half that at the very start and not detectable from a third of the reach on.",
              "Say 'reduced', not 'bias-free'. Two other remedies were trained for comparison and came out close (backup)."],
         why="The method slide for the main idea. It comes before the system slide because it explains why the evaluation looks the way it does."),
    dict(name="the_system", star=True, minutes=1.0, title="A pose estimator, three ways to get depth, one small streaming model.",
         show=[("diagram_pipeline.png", "")],
         say=["An off-the-shelf whole-body pose estimator runs on every frame: both arms, both hands.",
              "The keypoints are placed in space in one of three ways: one RGB camera (2D plus a learned lift), one RGB-D camera (depth image), or two RGB cameras (triangulation).",
              "Simple features per object: where the hand is heading, how far away it is, how fast it moves, hand shape.",
              "A recurrent model reads every frame from the first one and updates a probability for each object. No hand annotation from the dataset at test time."],
         why="The audience now knows the problem the design has to solve, so the design choices make sense."),
    dict(name="watching_it_decide", star=True, minutes=1.5, title="What the model sees at 20, 40, 60 and 80% of a reach.",
         show=[(E + "A_first_right_at_20_percent/", "the four step images in sequence, or the clip with pauses"),
               (E + "C_first_right_at_60_percent/", "a second reach where the answer comes later")],
         say=["Step through one reach, one still per click. At each stop ask the room: could you tell? Then point at the bars.",
              "Example A is right from 20% of the reach, when the hand has only just started to move.",
              "Example C is wrong at 20% and 40% and right from 60%. Put the 40% and 60% stills side by side and ask what changed in the hand and arm.",
              "The cues the model is given: which way the hand is travelling relative to each object, how far it still is, how fast it moves, and the shape of the hand.",
              "Examples B and D (first right at 40% and 80%) are in the examples folder if you want all four. The table under 'Worked examples' lists what the model guessed at each stop."],
         why="Percentages are abstract. This is the slide where the audience sees what information exists at each point of the reach."),
    dict(name="main_result", star=True, minutes=1.3, title="Two cameras: 61% at 30% of the reach, 84% at half-reach, on unseen people.",
         show=[("final_headline_hard_onset.png", "build one line at a time: one RGB, one RGB-D, two RGB, then the dashed ceiling and the target stars"),
               (T + "main_hard.png", "the same as a table"), ("final_vs_targets.png", "optional one-glance summary against the targets")],
         say=["Say the conditions first: unseen people, hard samples, percent of the reach.",
              "Two RGB cameras meet our targets at 20, 30 and 50% of the reach and match a model that is fed the dataset's own 3D hand annotation up to half-reach.",
              "One RGB-D camera: 53% and 74%. One RGB camera: 51% and 73%. The first version was at 27% and 51%.",
              "The bands: two test people, so about plus or minus 7 to 9 points. Differences of a few points between lines are not established.",
              "The 60% target (close to 100%) is not met: 91%."],
         why="The headline. Everything before it was needed to read this plot correctly."),
    dict(name="in_seconds", star=False, minutes=0.7, title="Right 91% of the time 0.3 seconds before contact.",
         show=[("time_before_contact_hard.png", ""), (T + "seconds_before_contact.png", "")],
         say=["A reach lasts about 0.8 seconds. With two cameras the model is right in 65% of cases half a second before contact and 91% at 0.3 seconds.",
              "Half of all reaches are decided for good, meaning right and never changed again, within the first fifth of the motion."],
         why="Seconds are what someone building a robot needs; percentages of a reach are not."),
    dict(name="why_depth_matters", star=False, minutes=1.0, title="Better 2D tracking would not help. Depth does.",
         show=[("final_estimated_vs_annotation.png", ""), ("final_hand_position_error.png", ""), (T + "hand_position_error.png", "")],
         say=["Our estimated 2D keypoints do as well as the dataset's own 2D annotation. The gap is between 2D and 3D.",
              "Error in locating the hand: 3.5 cm from one camera, 1.5 cm with a depth image (but with a long tail), 0.9 cm with two cameras. Accuracy follows the same order."],
         why="Explains the ordering of the three lines on the main-result slide."),
    dict(name="how_much_history", star=False, minutes=0.6, title="The model reads the whole movement so far. A fixed set of frames is no better.",
         show=[("journey_history_hard.png", ""), (T + "history_study.png", "")],
         say=["The recurrent model sees every frame from the first one up to now. We compared it with models given a fixed set of frames: 8 spread over the whole movement, the last 8, or only the current one.",
              "They come out within a few points of each other. The reason: each frame's features already include the recent velocity and how far the hand has moved since the start.",
              "The recurrent model is kept: it is the only one that helps the single-RGB input early in the reach."],
         why="Answers the natural question 'does it use the history?'. Drop it for a short slot."),
    dict(name="when_it_is_late", star=False, minutes=0.7, title="When the answer comes late.",
         show=[(E + "D_first_right_at_80_percent/", "step images or clip"), (Q + "clip_late_*.mp4", "alternative clip"), (Q + "storyboard_late_*.png", "alternative stills")],
         say=["Show a reach the model gets right only near the end. Point at why: two objects lie along the same line of travel, or the hand hovers before committing.",
              "With two cameras, none of the hard test reaches is still wrong at the last frame before contact; the failures are late decisions, not wrong ones."],
         why="Showing a weak case earns trust for the strong ones."),
    dict(name="lessons_and_limits", star=False, minutes=1.0, title="Three lessons, three limits.",
         show=[("journey_development_studies.png", "bottom-right panel for lesson 2 (crop)"), ("journey_learning_curve.png", "for lesson 3"), ("final_frame_rate.png", "for lesson 3")],
         say=["Lesson 1: check what a control model can do before trusting a number. The layout-only model changed the project.",
              "Lesson 2: a gain in validation can be a leak. A one-camera model imitating the two-camera model gained 4 to 6 points in development and lost 2 to 8 on the test people.",
              "Lesson 3: more people and more frames help. Accuracy is still rising with the number of training subjects, and halving the frame rate costs 2 to 7 points.",
              "Limits: two test people; object positions are taken from the dataset, not detected; one dataset, so transfer to other table layouts is argued, not shown.",
              "Next: an object detector in the loop, and a second dataset."],
         why="Close the story honestly before the summary."),
    dict(name="summary", star=True, minutes=0.3, title="The target can be read from the reach, early, if the model is kept off the table and given depth.",
         show=[("final_headline_hard_onset.png", "leave on screen during questions")],
         say=["Repeat the headline: two cameras, unseen people, 61% at 30% of the reach, 84% at half-reach, 91% a third of a second before contact."],
         why="The last slide stays up longest. Make it the result, not 'thank you'."),
    # ------------------------------------------------------------------ Part 2: distillation (experiments/distill.py, figures by distill_figures.py)
    dict(name="distill_setup", part=2, star=False, minutes=0.8, title="Part 2: the two-camera model, 377 times smaller, taught by the full model.",
         show=[("distill_diagram.png", "reveal the training row, then the test row")],
         say=["Part 2 asks how small the model can get. The full two-camera model has 294,786 parameters. We trained the same design with fewer hidden units, "
              "from 64 down to 4; the smallest has 782 parameters.",
              "Distillation: the full model is frozen and acts as a teacher. Besides the usual loss, the small student is rewarded for matching the teacher: "
              "its probabilities over the objects (KL), or its hidden state.",
              "The baseline is the same small model trained exactly like Part 1, with no teacher. Each run uses the same starting weights and data order with and "
              "without the teacher, so the only difference is the teacher term.",
              "At test time the student runs alone: 1.3 ms per reach on one CPU thread, against 11.8 ms for the teacher."],
         why="Defines teacher, student and the no-teacher baseline before any result."),
    dict(name="distill_tiny_student", part=2, star=True, minutes=1.2,
         title="At 782 parameters, a teacher keeps every training run working; without one, 2 of 5 runs fail.",
         show=[("distill_h4_runs.png", "point at the two grey rows first, then the orange rows"), (T + "distill_h4_runs_table.png", "the same as a table")],
         say=["Conditions: two RGB cameras, unseen people, hard samples. Each dot is one training run, scored as its mean accuracy over 10 to 90% of the reach.",
              "Without a teacher the 782-parameter model is unreliable: three runs reach 65 to 68%, two get stuck at 52% and 47%. Mean 59.9.",
              "With the teacher, every run of four of the five teacher losses lands between 65 and 69%: mean 66.7 when matching the probabilities (KL), "
              "67.4 when matching the direction of the hidden state (cosine). The worst run goes from 47 to 65.",
              "Same starting weights and data order in every row: the two runs that failed alone reach 68% when they learn the teacher's probabilities.",
              "One caveat: matching the raw hidden state (L2) also failed once, at 30%. Match the probabilities, or the cosine of the hidden state.",
              "The teacher scores 75.6, so the smallest student stays 8 to 9 points below it, at 1/377 of the size."],
         why="The case where distillation clearly works. It is the result of Part 2."),
    dict(name="distill_over_the_reach", part=2, star=False, minutes=0.8,
         title="With the teacher, every small run is right 94-98% of the time near contact; alone, two stall at 63-70%.",
         show=[("distill_h4_over_reach.png", "left panel first, then the right panel")],
         say=["Same axis as the main result: percent of the reach completed, hard samples, unseen people. Dashed: the full teacher.",
              "Left, trained alone: two of the five runs never catch up. At 90% of the reach they are right 70% and 63% of the time, where the teacher is at 99%.",
              "Right, with the teacher: the five runs lie on top of each other and follow the teacher's shape, 94 to 98% at 90% of the reach.",
              "What being 377 times smaller still costs is mostly mid-reach: at half-reach the student is at 67% (mean of five runs) against 83% for the teacher."],
         why="Shows what the failure looks like on the axis the audience already knows, and where the small model still loses."),
]
BACKUP = [
    ("How do you know the bias is really gone?", ["final_predictable_vs_hard.png", T + "predictable_hard_all.png", T + "layout_gap.png"],
     "It is not detectable from a third of the reach on; an advantage of 14 to 21 points remains in the first tenth; it was not tested on another dataset."),
    ("Why this debiasing method and not another?", ["bias_predictable_vs_hard_grid.png", "bias_hard_by_method.png", "bias_gap_summary.png", T + "bias_remedies_gap.png", "diagram_resampling.png"],
     "Four schemes were trained for every input. The layout model in the loss and resampled distractors (moving the other objects during training) are not reliably different."),
    ("Does it work on all samples, not only hard ones?", ["final_headline_all_onset.png", T + "main_all.png"], "Yes: all-sample and hard-sample accuracy are within 4 points from 20% of the reach on."),
    ("What about before the hand moves?", ["time_before_motion_all.png"], "Little beyond chance, and few recordings have a still period before the reach."),
    ("How does it do on people it trained on?", ["final_seen_vs_unseen.png"], "Early in the reach unseen people are not harder; later they are 4 to 13 points lower with one camera."),
    ("What frame rate do you need?", ["final_frame_rate.png"], "15 frames per second costs 2 to 7 points between 20% and 60% of the reach; 7.5 costs 7 to 18."),
    ("Which scenes are hard?", ["final_breakdowns.png"], "Three-object scenes are 11 to 17 points easier at half-reach than four- and five-object scenes."),
    ("Is the confidence usable?", ["final_confidence.png"], "Well calibrated with one RGB camera; the two-camera combination is under-confident."),
    ("Why measure from motion onset?", ["data_motion_onset.png", "final_axis_comparison.png", "final_headline_hard_recording.png"], "Recordings start before the reach; the two axes differ by 0 to 4 points."),
    ("Which input does what within a set-up?", ["final_inputs_per_sensor_hard.png"], "Each set-up combines several inputs by multiplying their probabilities."),
    ("How did you get from the first version to this?", ["journey_generations.png", "journey_resampling_pool.png"], "Every step was chosen by cross-validation inside the training subjects."),
    ("When is a reach decided for good?", ["time_decided_for_good.png"], "Half of the reaches by 22% of the motion with two cameras, by about a third with one."),
    ("Do the objects come from a detector?", [], "No. Positions come from the dataset. This is the stated limitation and the next ablation."),
    ("Part 2: does the teacher help bigger students?", ["distill_sizes.png"],
     "No. From 2,106 parameters up, the student alone is within a point of the one taught with KL, and at 21K parameters it matches the full model (75.1 against 75.6)."),
    ("Part 2: does it work for the other inputs?", [T + "distill_h4_inputs.png"],
     "Only the two-camera student collapses without a teacher (+6.9 points with one); for the one-camera and RGB-D inputs the teacher changes the smallest students by -0.2 to +0.8."),
]


def copy_into(src: str, folder: Path) -> list[str]:
    """Copy a figure (glob allowed) into a slide folder; returns the names as they should appear in the outline."""
    if src.startswith(E):
        return [f"examples/{src[len(E):]}"] if (OUT / "examples" / src[len(E):]).exists() else []
    paths = sorted(FIG.glob(src)) if "*" in src else [FIG / src]
    folder.mkdir(parents=True, exist_ok=True)
    for p in paths:
        shutil.copy(p, folder / p.name)
    return [p.name for p in paths]


def build(gen: str, examples: bool) -> None:
    OUT.mkdir(exist_ok=True)
    ex_lines = build_examples(gen) if examples else (OUT / "examples" / "index.md").read_text().splitlines()
    (OUT / "examples" / "index.md").write_text("\n".join(ex_lines) + "\n")
    for sub in ("slides", "backup", "tables"):
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
    shutil.copytree(FIG / "tables" / "slides", OUT / "tables")
    total = sum(s["minutes"] for s in SLIDES); core = sum(s["minutes"] for s in SLIDES if s["star"])
    L = ["# Presentation kit", "",
         "Everything needed to build the slides, in the order it is shown. Each slide has a folder under `slides/` with its figures, "
         "tables and clips; the outline below says what to show, what to say and why the slide sits where it does.", "",
         "| folder | content |", "|---|---|",
         "| `slides/NN_name/` | the material of slide NN (copies of the generated figures; PNG, 300 dpi, white background) |",
         "| `examples/` | worked examples: single reaches as still images at 20 / 40 / 60 / 80% of the reach and as clips that pause at those points |",
         "| `tables/` | every slide table as an image (`.png`) and as cells to paste (`.csv`) |",
         "| `backup/` | material for likely questions |", "",
         f"**Length.** {len(SLIDES)} slides, about {total:.0f} minutes at the pace given per slide. For a short slot keep only the slides marked ★ "
         f"(about {core:.0f} minutes); they still tell the whole story. Adjust to the time the course allows.", "",
         "**Story in one line.** We set out to predict a grasp early, found that our first model was reading the table instead of the person, "
         "trained that out with a layout-only model, and then found that depth decides how early the target can be known.", "",
         "**Part 2 in one line.** The two-camera model can be made 377 times smaller; at that size a small model trained alone is unreliable, "
         "and learning from the full model makes every run work (slides 16-18).", "",
         "**Rules for every slide.** One message per slide, written as the slide title. The first time a curve appears, say the test set and the axis "
         "out loud (\"unseen people, hard samples, percent of the reach completed\"). Colours are fixed in all figures: blue = one RGB camera, "
         "green = one RGB-D camera, orange = two RGB cameras, grey = references.", "",
         "**Terms to define once and then reuse.** *Reach completed*: 0% = the hand starts to move, 100% = first contact. *Layout-only model*: a model "
         "that sees the object positions and no person. *Hard samples*: test samples where the layout-only model picks the wrong object. "
         "*Unseen people*: the two subjects held out from all training and all choices.", "",
         "All numbers come from [`../docs/final_results.md`](../docs/final_results.md); Part 2 numbers from Part 2 of the top-level README and "
         "[`../docs/distillation/`](../docs/distillation/) (figures: `experiments/distill_figures.py`). Regenerate this folder with "
         f"`PYTHONPATH=experiments python experiments/presentation.py {gen}`.", "", "---", "", "## Slides", ""]
    for n, s in enumerate(SLIDES, 1):
        if s.get("part") == 2 and SLIDES[n - 2].get("part") != 2:
            first = n; last = first + sum(x.get("part") == 2 for x in SLIDES) - 1
            L += ["## Part 2: distillation", "",
                  f"Slides {first}-{last}. In the talk, put them after slide {first - 2} and before the summary (slide {first - 1}), so the summary stays the last slide. "
                  "Define once: *teacher* = the full two-camera model from Part 1, frozen; *student* = the same design with fewer hidden units; "
                  "*no teacher* = the student trained exactly like Part 1.", ""]
        folder = OUT / "slides" / f"{n:02d}_{s['name']}"
        folder.mkdir(parents=True, exist_ok=True)
        L += [f"### {n}. {s['title']}{' ★' if s['star'] else ''}", "", f"*Folder: `slides/{folder.name}/` · about {s['minutes']:g} min*", ""]
        shown = []
        for src, note in s["show"]:
            names = copy_into(src, folder)
            if names:
                shown.append("- " + ", ".join(f"`{x}`" for x in names) + (f": {note}" if note else ""))
        L += ["**Show**", ""] + (shown or ["- your own picture (nothing generated for this slide)"]) + ["", "**Say**", ""] + [f"- {x}" for x in s["say"]] + ["", f"**Why here:** {s['why']}", ""]
        (folder / "README.md").write_text("\n".join([f"# Slide {n}: {s['title']}", "", "**Show**", ""] + [x.replace("`examples/", "`../../examples/") for x in (shown or ["- your own picture (nothing generated for this slide)"])]
                                                    + ["", "**Say**", ""] + [f"- {x}" for x in s["say"]] + ["", f"**Why here:** {s['why']}", "", "Full outline: [`../../README.md`](../../README.md)", ""]))
    L += ["---", "", "## Worked examples", "",
          "Unseen subjects, first camera, hard samples with at least four objects. Chosen by rule: the two-camera model's top guess is wrong before the "
          "stated point and is the target from there to contact. Each folder holds `step_1_at_20_percent.png` to `step_4_at_80_percent.png`, "
          "`step_5_contact.png` (the frame the model never sees) and `clip_with_pauses.mp4` (one third of real time, 1.5 s still at each step).", ""] + ex_lines + [""]
    L += ["More stills and clips, sorted into early, typical and late decisions: [`../docs/figures/qualitative/`](../docs/figures/qualitative/index.md).", "",
          "---", "", "## Backup slides", "", "| likely question | files in `backup/` | answer in one line |", "|---|---|---|"]
    for question, files, answer in BACKUP:
        names = [x for f in files for x in copy_into(f, OUT / "backup")]
        L.append(f"| {question} | {', '.join(f'`{x}`' for x in names) or 'none'} | {answer} |")
    L += ["", "---", "", "## Practical notes", "",
          "- Figures have white backgrounds and sit best on a white or very light slide. To show one panel of a multi-panel figure, crop the PNG.",
          "- Clips are MP4 (H.264), 10 frames per second, which is one third of real time. Google Slides plays videos from Google Drive: upload the clip there first, then Insert > Video.",
          "- The tables in `tables/` are images for quick use; the `.csv` next to each has the same cells for a native slide table.",
          "- If only one figure fits, use `final_headline_hard_onset.png`.",
          "- Vector versions (PDF) of every figure are in `../docs/figures/`.", ""]
    (OUT / "README.md").write_text("\n".join(L))
    print("written", OUT)


if __name__ == "__main__":
    build(sys.argv[1], "--no-examples" not in sys.argv)
