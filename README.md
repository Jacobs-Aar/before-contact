# Before Contact: Early Prediction of Human-Object Interactions

A person reaches towards a table with several objects on it. **Which object will they pick up, and
how early in the reach can a camera system tell?**

This repository contains a system that answers that question frame by frame from ordinary video, an
evaluation that separates reading the person from reading the table, and all code, results and
figures of the study.

CMU 16-824 (Visual Learning and Recognition) course project by Aaron Jacobs, Sijia Li,
Soumya Teotia and Eric Zhu.

![Accuracy against reach completion for the three sensor set-ups](docs/figures/final_headline_hard_onset.png)

## Results at a glance

Top-1 accuracy (%) over the 3 to 5 objects on the table, on two people the system has never seen,
on the *hard* samples (those where the arrangement of the objects points at the wrong one).
0% = the hand starts to move, 100% = first contact. Chance is 25%.

| Reach completed | 20% | 30% | 50% | 60% | 80% |
|---|---|---|---|---|---|
| First version of the project | 22 | 27 | 51 | 59 | 82 |
| One RGB camera | 46 | 51 | 73 | 80 | 88 |
| One RGB-D camera | 46 | 53 | 74 | 84 | 91 |
| **Two RGB cameras** | **52** | **61** | **84** | **91** | **99** |
| Ceiling: the dataset's own 3D hand annotation as input | 50 | 55 | 84 | 94 | 99 |

Mean of five training seeds; the 95% interval is about ±7 points for one camera and ±9 for two. A
reach lasts about 0.8 s: with two cameras the prediction is right 65% of the time half a second
before contact and 91% a third of a second before. Every number, with intervals:
[`docs/final_results.md`](docs/final_results.md).

## What we found

1. **The dataset's table layouts give the answer away.** A model that sees only the object
   positions, and no person, is right 41% of the time. Trained naively, a model is up to 34 points
   better on samples where the layout points at the target than where it does not.
2. **That shortcut can be trained out.** The main results train each model next to a frozen
   layout-only model (below). Scored separately on samples where the layout helps and where it
   misleads, the final models show no detectable layout advantage from about a third of the reach
   on; in the first tenth an advantage of 14 to 21 points remains
   ([figure](docs/figures/final_predictable_vs_hard.png)).
3. **Depth decides how early the target is known.** Two calibrated RGB cameras locate the hand to
   0.9 cm and match a model that is given the dataset's 3D hand annotation up to half-reach. One
   RGB-D camera is in between; one RGB camera is last. Better 2D tracking would not help: estimated
   2D keypoints already do as well as annotated ones.
4. **An off-the-shelf pose estimator is enough as the person input.** Nothing at test time uses the
   dataset's hand annotation.
5. **The model uses the whole movement so far**, through a recurrent state. Replacing it with a
   fixed set of frames from the start of the movement is no better.
6. More training subjects and a higher frame rate both still help; several plausible ideas did not
   (listed in the overview).

## How it works

![Pipeline](docs/figures/diagram_pipeline.png)

- **Person input.** A whole-body pose estimator (RTMW, run through `rtmlib`) gives both arms and
  both hands on every frame.
- **Three sensor set-ups.** The keypoints are placed in space from one RGB camera (2D plus a learned
  3D lift of the hand), one RGB-D camera (each keypoint read from the depth image), or two RGB
  cameras (triangulation with the camera calibration).
- **Features per candidate object.** Where the hand is heading relative to the object, how far away
  it is, how fast it moves, and the shape of the hand. No absolute positions.
- **Streaming model.** A small causal recurrent network reads every frame from the first one and
  outputs a probability for each object at every frame. It trains in under a minute.
- **Keeping the model off the table layout.** A model that sees only the object positions is trained
  first and frozen. While the main model trains, the layout model's log-probabilities are added to
  its scores before the loss, so the main model is rewarded only for what the layout cannot explain.
  At test time the layout model is removed and the main model runs alone.

![The layout model in the loss](docs/figures/diagram_layout_in_loss.png)

## Where to find things

| I want... | Go to |
|---|---|
| the final numbers | [`docs/final_results.md`](docs/final_results.md) |
| the whole story: what was done, how, why, and what it led to | [`docs/project_overview.md`](docs/project_overview.md) |
| figures with captions (PNG and PDF) | [`docs/figures/index.md`](docs/figures/index.md) |
| tables for a report or slides (LaTeX, CSV, images) | [`docs/figures/tables/`](docs/figures/tables/README.md) |
| example frames and clips with the model's predictions | [`docs/figures/qualitative/index.md`](docs/figures/qualitative/index.md) |
| the presentation kit: slide-by-slide outline with the material per slide | [`presentation/README.md`](presentation/README.md) |
| an outline for the written report | [`docs/report_outline.md`](docs/report_outline.md) |
| every experiment in the order it was run, including dead ends | [`notes/experiment_log.md`](notes/experiment_log.md) |
| what each experiment script does | [`experiments/README.md`](experiments/README.md) |
| the first version of the project (baseline) | [`docs/baseline_v1.md`](docs/baseline_v1.md) |

```
before_contact/     library: dataset reading, preprocessing, features, models, training
scripts/            command-line entry points: download, preprocessing, pose extraction, baseline
experiments/        final evaluation, table and figure generation, development studies
configs/            settings (default.yaml) and a one-subject smoke-test config
tests/              unit tests on a small synthetic dataset
docs/               results, figures, tables, overview, outlines
presentation/       slide-by-slide outline and the material for each slide
notes/              experiment log and results of earlier versions
data/ runs/ results/ envs/    created locally, never committed
```

## Setup

```bash
conda env create -f environment.yml      # Python 3.11, PyTorch and this package
conda activate before-contact
pytest                                   # 12 tests on synthetic data, no download needed
```

Everything fits on one 8 GB GPU (developed on an RTX 2080).

## Reproducing the results

```bash
# 1. Data. About 120 GB is downloaded in total and about 14 GB kept (two cameras, RGB and labels);
#    archives are fetched one subject at a time and deleted after extraction.
python scripts/download_dexycb.py --serials 932122061900 932122062010
python scripts/preprocess.py             # contact frames, one small record per recording (about 1 min)

# 2. Whole-body keypoints, in a separate environment (about 1 hour)
python -m venv envs/pose
envs/pose/bin/pip install rtmlib pyyaml tqdm && envs/pose/bin/pip uninstall -y onnxruntime
envs/pose/bin/pip install "onnxruntime-gpu[cuda,cudnn]" && envs/pose/bin/pip install --no-deps -e .
envs/pose/bin/python scripts/extract_wholebody.py

# 3. Depth images for the RGB-D set-up (about 6 GB kept)
python scripts/download_dexycb.py --serials 932122061900 932122062010 --depth --skip-common

# 4. Final run: every input with every training scheme, five seeds (about 1.5 hours in total)
PYTHONPATH=experiments python experiments/final3.py final session
PYTHONPATH=experiments python experiments/final_framerate.py final
PYTHONPATH=experiments python experiments/pose_error.py final

# 5. Tables, figures, examples and the presentation kit (minutes, no training)
PYTHONPATH=experiments python experiments/make_tables.py final
PYTHONPATH=experiments python experiments/figures.py final
PYTHONPATH=experiments python experiments/qualitative.py final --clips 5
PYTHONPATH=experiments python experiments/presentation.py final
```

The first-version results that appear as the baseline row come from the baseline pipeline; how to
run it is described in [`docs/baseline_v1.md`](docs/baseline_v1.md).

## Task definition

- **Data.** [DexYCB](https://dex-ycb.github.io): 10 subjects, 100 recordings each, 30 frames per
  second. In each recording 3 to 5 YCB objects sit on a table and the subject picks one up. Two
  side cameras are used (`932122061900`, `932122062010`).
- **Candidates and label.** The candidates are the objects on the table, with positions taken from
  the dataset; the label is the object that is picked up.
- **Contact.** The first frame in which any annotated hand joint is within 1 cm of the target's
  surface. No frame at or after contact is ever shown to a model.
- **Reach completed.** 0% is the frame at which the reaching hand starts to move, 100% is contact.
  Results from the first recorded frame (the axis of the first version) are reported alongside.
- **Test sets.** Subjects 8 and 9 are held out from all training and all design choices ("unseen
  subjects"). Choices were made by subject-wise cross-validation inside the other eight.
- **Hard and predictable samples.** A layout-only model labels each test sample: *predictable* if
  the layout alone picks the target, *hard* if it does not.
- **A leak that is closed in the code.** DexYCB's annotated pose of the target drifts by fractions
  of a millimetre before it is touched, while the other objects stay exactly constant. Every object
  is therefore pinned to its first-frame pose, and a unit test checks that no per-frame object
  annotation reaches a model.

## Limitations

- Two test subjects and 100 hard recordings, so intervals are wide (±7 to ±9 points).
- Object positions come from the dataset, not from a detector.
- One dataset and one scene type (tabletop, static objects, one person). That the model would carry
  over to other table layouts is supported only indirectly, by the predictable/hard comparison.
- A layout advantage remains in the first 10 to 20% of the reach.

## Data and acknowledgements

DexYCB is released under CC BY-NC 4.0 and is not redistributed here. If you use it, cite Chao et
al., "DexYCB: A Benchmark for Capturing Hand Grasping of Objects", CVPR 2021. Whole-body keypoints
come from RTMW (Jiang et al., 2024) through [`rtmlib`](https://github.com/Tau-J/rtmlib).

<br>

<hr>
<hr>
<hr>

<br>

# Part 2: Distilling the model into much smaller students

*Added November 2026. Everything above this line is the original project and is unchanged.*

**Question.** The streaming model above is already small (about 290K parameters). How far can it
shrink before it gets worse, and does knowledge distillation from the full model help a smaller
student? Which kind of distillation works: matching the teacher's outputs, its internal features, or
the relations between candidates?

**Short answer.**

1. **A student 14 times smaller matches the teacher without any distillation.** At 21K parameters
   (hidden size 32) the student trained the normal way scores 75.1% against the teacher's 75.6%
   (hard samples, mean over the reach) and runs about 5 times faster on a CPU.
2. **Accuracy starts to drop at about 6K parameters** (hidden 16, about 4 points down) and breaks
   down at 782 parameters (hidden 4).
3. **Distillation brings no measurable gain from 77K down to 2K parameters** (5 seeds at the small
   sizes: every objective within about 1 point of training without a teacher).
4. **At 782 parameters distillation makes training reliable rather than better.** Without a
   teacher, 2 of 5 runs collapse (47% and 52%); with output distillation (KL or L2 on the logits) or
   cosine feature distillation, none of 5 runs does (65 to 69%). The best runs are equally good
   either way.
5. **The layout remedy matters more than distillation.** A student trained with plain cross-entropy
   (no layout model in the loss) is worse on hard samples at every size (2 to 8 points with one seed,
   4 to 5 with five), and it again leans on the table layout (5 to 16 points better on predictable
   than on hard samples).

## How it was done

### 1. Teachers: the final models, retrained with their weights saved

The original final run (`experiments/final3.py`) saves only predictions. Distillation needs the
model itself, so the final configuration of each input was retrained with
[`experiments/teacher.py`](experiments/teacher.py): exactly the hyper-parameters of
`final3.CONFIGS`, the layout model in the loss, trained on all eight training subjects, **one seed,
final version only** (no dev-fold versions). Weights go to `results/teacher/full/<input>_s0.pt`.

Hard samples, unseen subjects, onset axis (full table: [`docs/distillation/teachers.md`](docs/distillation/teachers.md)):

| teacher | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| `rgb2d` (one RGB camera, estimated 2D keypoints), retrained, 1 seed | 40.1 | 46.5 | 53.9 | 59.9 | 68.2 | 75.1 | 78.8 | 86.6 | 89.9 | **66.6** |
| `rgb2d`, published (5 seeds) | 36.7 | 43.0 | 51.2 | 61.7 | 68.8 | 75.6 | 81.4 | 85.3 | 90.6 | 66.0 |
| `lift3d` (one RGB camera, learned 3D lift), retrained, 1 seed | 39.2 | 45.6 | 51.1 | 57.6 | 70.5 | 77.4 | 85.2 | 87.6 | 91.2 | **67.3** |
| `lift3d`, published (5 seeds) | 36.9 | 43.1 | 48.6 | 58.7 | 70.5 | 77.4 | 84.4 | 86.8 | 91.0 | 66.4 |
| `depth3d` (one RGB-D camera, depth lift), retrained, 1 seed | 41.0 | 46.1 | 53.5 | 65.0 | 73.7 | 80.7 | 89.4 | 93.1 | 97.2 | **71.1** |
| `depth3d`, published (5 seeds) | 39.4 | 44.9 | 52.9 | 62.7 | 73.7 | 80.3 | 91.1 | 93.2 | 96.3 | 70.5 |
| `tri3d` (two RGB cameras, triangulated 3D), retrained, 1 seed | 42.0 | 47.7 | 59.6 | 68.3 | 83.2 | 87.1 | 94.1 | 99.0 | 99.0 | **75.6** |
| `tri3d`, published (5 seeds) | 38.2 | 54.0 | 62.8 | 72.8 | 84.2 | 89.4 | 97.2 | 98.8 | 99.0 | 77.4 |

The retrained teachers reproduce the published results to within a few points at every reach
completion (inside the published ±7 to ±9 point intervals), and their order is the same. The
**two-camera model (`tri3d`) is the best teacher** and is the one distilled below. (The layout-only
model that splits the test set into hard and predictable samples was retrained too, so the hard set
has 217 camera samples / 101 recordings here against 214 / 100 in Part 1.)

### 2. Students

The student is the same architecture on the same input (triangulated 3D keypoints, same features)
with a smaller hidden size:

| | teacher | h64 | h32 | h16 | h8 | h4 |
|---|---|---|---|---|---|---|
| hidden size | 128 | 64 | 32 | 16 | 8 | 4 |
| parameters | 294,786 | 77,762 | 21,474 | 6,386 | 2,106 | 782 |
| smaller by | | 3.8x | 14x | 46x | 140x | 377x |
| CPU time per sequence (ms, one thread, features included) | 11.8 | 4.6 | 2.2 | 1.9 | 1.4 | 1.25 |

Below h32 the CPU time hardly falls: computing the per-candidate features costs about 1.2 ms per
sequence whatever the model size.

### 3. Distillation objectives

All in [`experiments/distill.py`](experiments/distill.py). The teacher runs **online** on every
training batch, on the same augmented input as the student, so the student keeps every augmentation
of the teacher's configuration (mirroring, scene jitter, time warping). Every distillation objective
keeps the label loss with the layout model in the logits, exactly as the teacher was trained, and
compares the student's raw outputs with the teacher's raw outputs (the teacher's raw output is
already the debiased model).

| type | objective | what the student is trained on |
|---|---|---|
| baseline | `plain` | **raw student training**: plain cross-entropy on the labels; no teacher, no layout model in the loss |
| baseline | `label` | raw student with the teacher's recipe: label loss with the layout model in the logits; no teacher |
| output (response) | `logit_kl` | + KL divergence from the teacher's distribution over the candidates at every frame, temperature 2 (Hinton et al.); mixed half and half with the label loss |
| output (response) | `logit_l2` | + L2 between the logits, each centred over the valid candidates; mixed half and half with the label loss |
| feature (hint) | `feat_l2` | + L2 between the student's hidden states (through a learned linear projection to the teacher's width) and the teacher's, after the first GRU and before the scoring head (FitNets) |
| feature (hint) | `feat_ln` | as `feat_l2`, after layer-normalising both (insensitive to the two networks' scales) |
| feature (hint) | `feat_cos` | as `feat_l2` with 1 - cosine similarity |
| feature (hint) | `feat_l1` | as `feat_l2` with the mean absolute error |
| relation | `relation` | + at every frame, the cosine-similarity matrix between the candidates' final states must match the teacher's (structure only, no projection) |
| combined | `logit_kl+feat_l2` | both terms |
| combined | `logit_kl+relation` | both terms |

The projections of the feature objectives exist only during training; the deployed student is the
plain small model. No weight was tuned (temperature 2, mix 0.5, feature and relation weight 1).

## Results

All numbers: unseen subjects (8 and 9), onset axis, hard samples, mean accuracy over 10 to 90% of
the reach. Students are trained on all training subjects and scored once on the test subjects; there
are no dev-fold versions in this part.

### Sweep over sizes and objectives (one seed per cell)

Teacher: 75.6. Full tables, with every reach completion and the predictable/hard gap:
[`docs/distillation/students_1seed.md`](docs/distillation/students_1seed.md).

In each column the best value is in **bold** and the second best is <ins>underlined</ins> (ties share the mark);
*mean over sizes* averages each objective over the sizes in the table. The marks show the order
only: with one seed, differences of 1 to 2 points are noise.

| objective | h64 (77,762) | h32 (21,474) | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|---|---|
| *teacher (h128, 294,786): 75.6* | | | | | | |
| `plain` | 69.3 | 69.0 | 68.5 | 65.8 | 56.4 | 65.8 |
| `label` | 74.5 | 75.1 | 70.9 | 71.9 | 64.7 | 71.4 |
| `logit_kl` | 73.7 | 75.0 | <ins>72.9</ins> | 70.3 | 66.2 | 71.6 |
| `logit_l2` | 73.1 | 73.0 | **73.3** | 69.0 | 66.9 | 71.1 |
| `feat_l2` | 75.1 | **75.7** | 72.4 | **72.4** | <ins>67.8</ins> | **72.7** |
| `feat_ln` | <ins>76.0</ins> | 74.8 | 70.6 | 69.7 | <ins>67.8</ins> | 71.8 |
| `feat_cos` | **76.1** | 75.3 | 71.2 | 70.9 | **69.0** | <ins>72.5</ins> |
| `feat_l1` | **76.1** | <ins>75.6</ins> | 71.8 | 70.9 | 67.0 | 72.3 |
| `relation` | 75.8 | 74.9 | 70.0 | 71.0 | 64.8 | 71.3 |
| `logit_kl+feat_l2` | 74.6 | 73.6 | 72.5 | 68.7 | **69.0** | 71.7 |
| `logit_kl+relation` | 74.9 | 73.3 | 72.5 | <ins>72.0</ins> | 66.4 | 71.8 |

With one seed the distillation rows look 1 to 4 points better than `label` at the small sizes. Every
objective at a given size starts from the same initialisation, so one unlucky `label` run would make
them all look good. That is what the five-seed run below checks.

### Five seeds at the small sizes

Mean ± standard deviation over seeds 0 to 4 (full table, including the paired comparison against
`label` seed by seed: [`docs/distillation/students_5seeds.md`](docs/distillation/students_5seeds.md)).
Same marks as above, ranked by the mean:

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes | h4, each seed |
|---|---|---|---|---|---|
| `plain` | 67.5 ± 1.1 | 64.9 ± 0.8 | 56.2 ± 4.8 | 62.9 | 56 57 62 57 48 |
| `label` | 71.3 ± 0.7 | <ins>69.9 ± 1.7</ins> | 59.9 ± 8.8 | 67.0 | 65 68 68 52 47 |
| `logit_kl` | 71.2 ± 1.0 | **70.3 ± 1.1** | <ins>66.7 ± 0.9</ins> | <ins>69.4</ins> | 66 67 65 68 68 |
| `logit_l2` | <ins>71.4 ± 1.2</ins> | 69.6 ± 0.9 | 66.2 ± 0.7 | 69.1 | 67 67 66 65 66 |
| `feat_l2` | 71.2 ± 0.7 | **70.3 ± 1.1** | 60.0 ± 15.1 | 67.1 | 68 67 67 68 30 |
| `feat_cos` | <ins>71.4 ± 0.4</ins> | 69.4 ± 0.8 | **67.4 ± 1.3** | <ins>69.4</ins> | 69 65 68 68 67 |
| `logit_kl+feat_l2` | **72.2 ± 0.7** | **70.3 ± 1.7** | <ins>66.7 ± 1.4</ins> | **69.7** | 69 65 65 67 67 |

- **h16 and h8: no effect.** Every distillation objective is within about 1 point of `label`, and
  seed by seed it wins about as often as it loses. The one-seed gains above were noise.
- **h4: distillation prevents collapse.** Without a teacher, 2 of 5 runs fail (52, 47). Output
  distillation (`logit_kl`, `logit_l2`) and cosine feature distillation (`feat_cos`) never do, and
  their spread falls from ±8.8 to about ±1. Their best runs (65 to 69) are no better than the best
  runs without a teacher (68): the gain is reliability, not a higher ceiling.
- **Plain L2 on features is unstable at h4:** one of five runs ended at 30% (near chance). The
  cosine version, which ignores the scale of the features, did not fail.

### Reliance on the table layout

Predictable minus hard accuracy (points, mean over the reach; near 0 means the model reads the
person, not the table):

| objective | h64 | h32 | h16 | h8 | h4 |
|---|---|---|---|---|---|
| teacher | -1.8 | | | | |
| `plain` | +7.2 | +6.0 | +4.7 | +6.9 | +15.0 |
| `label` | -2.7 | -3.4 | -0.3 | -3.0 | -7.0 |
| `logit_kl` | -2.2 | -3.7 | -1.2 | +2.5 | -6.7 |
| `feat_cos` | -4.5 | -3.7 | -1.6 | -4.5 | -10.8 |

Without the layout model in the loss, the students learn the layout shortcut again, just as the
models in Part 1 did: at 10% of the reach the `plain` students are at chance on hard samples (25%
for h64 and h32) while the `label` students of h64 to h8 are at 37 to 43%. Distillation does not change the gap
much; the students inherit the teacher's near-zero gap through the label loss. At h4 several
students over-correct (better on hard than on predictable samples, by up to 11 points).

## Conclusions

1. **For deployment, use the h32 student** (21K parameters, 14x smaller, about 5x faster on a CPU),
   trained the normal way with the layout model in the loss. It matches the teacher; no teacher is
   needed.
2. **Distillation is only worth it for extremely small models** (hundreds of parameters), and there
   its value is that training stops collapsing. Output distillation (`logit_kl`, `logit_l2`) and
   cosine feature distillation (`feat_cos`) do this; plain L2 feature matching does not.
3. **Keep the layout model in the loss for every student.** It is worth 4 to 5 points on hard
   samples at h16 to h4 (five seeds) and 5 to 6 at h64 and h32 (one seed), more than any distillation
   objective, and without it the students learn the layout shortcut.

## Earlier distillation in this project

Before this part, the project had tried one kind of distillation (`experiments/g15_distill.py`,
`g16_distill_tri.py`, log "One-camera student imitating the two-camera model"): a one-camera student
imitating the two-camera combination's output probabilities. It looked 4 to 6 points better on the
dev folds but was 2 to 8 points worse on the test subjects, because the teacher's out-of-fold
predictions came from models that had seen the student's held-out subjects. Part 2 differs in three
ways: the teachers are trained on exactly the student's training subjects (no leak), the teacher
runs online so augmentation stays on, and feature and relation distillation are tested alongside
output distillation.

## Caveats

- One seed for the teachers and for the size sweep; five seeds only at h16, h8 and h4. Differences
  of 1 to 2 points are not established anywhere.
- All comparisons use the test subjects directly (there are no dev-fold teachers in this part), and
  the hard test set for the two-camera input has 101 recordings.
- Same-input distillation only. A one-camera student taught by the two-camera teacher (the setting of
  the earlier attempt, now without the leak) is the natural next experiment: there the teacher knows
  something (depth from a second view) that the student cannot easily learn by itself.

## Reproducing Part 2

After the data steps of Part 1 (download with depth, preprocessing, whole-body keypoints):

```bash
# Teachers: one per input, one seed, final version only (each a few seconds of training once the
# dataset caches exist; building the RGB-D dataset reads every depth image and takes ~15 minutes)
for k in rgb2d lift3d depth3d tri3d; do
  BC_TEACHER_SEEDS=0 PYTHONPATH=experiments python experiments/teacher.py train $k full
done
BC_TEACHER_SEEDS=0 PYTHONPATH=experiments python experiments/teacher.py check     # docs/distillation/teachers.md

# Students: every objective at one width per run, from the best teacher (each run takes seconds)
for h in 64 32 16 8 4; do
  BC_STUDENT_HIDDEN=$h PYTHONPATH=experiments python experiments/distill.py best
done

# Five-seed confirmation at the small widths, into results/distill/tri3d_5seeds/
for h in 16 8 4; do
  BC_STUDENT_HIDDEN=$h BC_DISTILL_SEEDS=0,1,2,3,4 BC_DISTILL_TAG=_5seeds PYTHONPATH=experiments \
    python experiments/distill.py tri3d plain label logit_kl logit_l2 feat_l2 feat_cos logit_kl+feat_l2
done
PYTHONPATH=experiments python experiments/distill.py table tri3d                       # rebuild a summary table
```

Each command can run as its own GPU job; we ran one job per input or width side by side on a SLURM
cluster. The whole of Part 2 took about an hour from an empty disk: download (5 subjects at a
time) 13 minutes, preprocessing 5, whole-body keypoints on eight GPUs 9, teachers up to 17 (the
RGB-D input is the slow one), and all 160 student runs (55 in the sweep, 105 in the five-seed run)
a few minutes.

Environment notes from that run:

- PyTorch wheels built for CUDA 13 no longer support V100 GPUs. For V100s, install a CUDA 12 build
  (`pip install torch --index-url https://download.pytorch.org/whl/cu126`); it also runs on 2080 Ti
  and A-series cards.
- On headless nodes install `opencv-python-headless` in the pose environment (the regular wheel
  needs `libgthread`). The whole-body estimator failed on V100 with the cuDNN that current
  `onnxruntime-gpu` wheels bring (`CUDNN_BACKEND_API_FAILED`); it ran on 2080 Ti.

## Files added in Part 2

| file | what it is |
|---|---|
| [`experiments/teacher.py`](experiments/teacher.py) | trains and saves teachers (final configuration); `check` scores them on the test subjects and picks the best |
| [`experiments/distill.py`](experiments/distill.py) | students of any width, all distillation objectives, summary tables |
| [`docs/distillation/`](docs/distillation/) | the generated tables: teachers, one-seed sweep, five-seed confirmation |
| `before_contact/dev.py` | cache files are now written atomically, so a killed or requeued job never leaves a half-written cache |
