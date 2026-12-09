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
   (hidden size 32) the student trained the normal way scores 75.1% against the two-camera teacher's
   75.6% (hard samples, mean over the reach) and runs about 5 times faster on a CPU. For the other
   three teachers the 4 times smaller student (hidden 64) is within 0.4 to 1.7 points of its teacher.
2. **Accuracy starts to drop at about 6K parameters** (hidden 16, about 4 points down) and breaks
   down at 782 parameters (hidden 4).
3. **Distillation brings no measurable gain, for any of the four teachers.** With five seeds at the
   small sizes, every objective is within about 2 points of training the same student without a
   teacher. The largest consistent gain is about 1 point (the one-camera learned-lift teacher); for
   the RGB-D teacher distillation is never better.
4. **One exception: the two-camera student at 782 parameters**, where distillation makes training
   reliable rather than better. Without a teacher, 2 of 5 runs collapse (47% and 52%); with output
   distillation (KL or L2 on the logits) or cosine feature distillation, none of 5 runs does (65 to
   69%), and the best runs are equally good either way. Students of the other three teachers do not
   collapse at that size.
5. **The layout remedy matters more than distillation.** A student trained with plain cross-entropy
   (no layout model in the loss) is about 4 points worse on hard samples for the two-camera and
   one-camera 2D teachers and 2.5 for RGB-D (five seeds, small sizes); only for the learned-lift input
   does it make no difference. Without it the students lean on the table layout again (up to 19 points
   better on predictable than on hard samples).


### Names used below

Every student is trained from scratch. The two **baselines have no teacher**; they differ only in
the loss:

| shown as | key | training loss |
|---|---|---|
| **no teacher: plain CE** | `plain` | cross-entropy between the student's scores and the object that is picked up: ordinary training |
| **no teacher: CE + layout model** | `label` | the same cross-entropy, but the frozen layout-only model's log-probabilities are added to the student's scores during training (Part 1's remedy, also used to train the teacher). The student then gains nothing from learning where targets usually sit and has to learn from the person. The layout model is removed at test time. |
| **every distillation objective** (`logit_kl`, `feat_cos`, ...) | | the *CE + layout model* loss plus a term that pulls the student towards the teacher (described in section 3) |

So *CE + layout model* is the fair no-teacher reference for the distillation rows (same loss, minus
the teacher), and *plain CE* shows what the layout remedy itself is worth.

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

Counts are for the 3D inputs; the 2D input has 400 to 1,600 fewer parameters at each size. Below
h32 the CPU time hardly falls: computing the per-candidate features costs about 1.2 ms per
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
| baseline | no teacher: plain CE (`plain`) | **raw student training**: plain cross-entropy on the labels; no teacher, no layout model in the loss |
| baseline | no teacher: CE + layout model (`label`) | raw student with the teacher's recipe: cross-entropy with the layout model's log-probabilities added to the scores; no teacher |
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
are no dev-fold versions in this part. The detailed tables are for the best teacher, the two-camera
model (`tri3d`); the other three teachers follow in [their own section](#the-other-three-teachers).

### Two-camera teacher: sweep over sizes and objectives (one seed per cell)

Teacher: 75.6. Full tables, with every reach completion and the predictable/hard gap:
[`docs/distillation/students_tri3d_1seed.md`](docs/distillation/students_tri3d_1seed.md).

In each column the best value is in **bold** and the second best is <ins>underlined</ins> (ties share the mark);
*mean over sizes* averages each objective over the sizes in the table. The marks show the order
only: with one seed, differences of 1 to 2 points are noise.

| objective | h64 (77,762) | h32 (21,474) | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|---|---|
| *teacher (h128, 294,786): 75.6* | | | | | | |
| no teacher: plain CE (`plain`) | 69.3 | 69.0 | 68.5 | 65.8 | 56.4 | 65.8 |
| no teacher: CE + layout model (`label`) | 74.5 | 75.1 | 70.9 | 71.9 | 64.7 | 71.4 |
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

### Two-camera teacher: five seeds at the small sizes

Mean ± standard deviation over seeds 0 to 4 (full table, including the paired comparison against
`label` seed by seed: [`docs/distillation/students_tri3d_5seeds.md`](docs/distillation/students_tri3d_5seeds.md)).
Same marks as above, ranked by the mean:

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes | h4, each seed |
|---|---|---|---|---|---|
| no teacher: plain CE (`plain`) | 67.5 ± 1.1 | 64.9 ± 0.8 | 56.2 ± 4.8 | 62.9 | 56 57 62 57 48 |
| no teacher: CE + layout model (`label`) | 71.3 ± 0.7 | <ins>69.9 ± 1.7</ins> | 59.9 ± 8.8 | 67.0 | 65 68 68 52 47 |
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

### The other three teachers

The same one-seed sweep and five-seed check for the RGB-D, the one-camera learned-lift and the
one-camera 2D teachers. One row per teacher (the two-camera row repeats the results above):

| teacher | teacher score | no teacher (CE + layout model): h64 / h32 / h16, 1 seed | plain CE minus CE + layout model: h16-h4, 5 seeds | h4, no teacher (CE + layout model), 5 seeds | h4, best distillation, 5 seeds |
|---|---|---|---|---|---|
| `tri3d` (two RGB cameras) | 75.6 | 74.5 / 75.1 / 70.9 | -4.1 | 59.9 ± 8.8 (lowest 47) | `feat_cos` 67.4 ± 1.3 (lowest 65) |
| `depth3d` (one RGB-D camera) | 71.1 | 69.4 / 67.5 / 66.6 | -2.5 | 64.6 ± 1.5 (lowest 62) | `feat_cos` 64.7 ± 1.0 (lowest 64) |
| `lift3d` (one RGB camera, learned 3D lift) | 67.3 | 66.1 / 65.4 / 64.4 | -0.3 | 59.4 ± 0.9 (lowest 58) | `logit_kl+feat_l2` 60.1 ± 0.8 (lowest 59) |
| `rgb2d` (one RGB camera, 2D) | 66.6 | 66.2 / 64.7 / 65.5 | -3.9 | 61.0 ± 0.9 (lowest 60) | `logit_kl+feat_l2` 61.8 ± 0.4 (lowest 61) |

*Teacher score*: the teacher's hard-sample mean. *No teacher (CE + layout model)*: the `label`
students at h64, h32 and h16 (one seed). *Plain CE minus CE + layout model*: what dropping the layout
model costs (five seeds, averaged over h16, h8 and h4). *h4*: the 782-parameter students over five
seeds, with the lowest seed, without a teacher and with the best distillation objective.

- **Small students nearly match every teacher.** Without a teacher, the h64 students are within 0.4
  (one-camera 2D) to 1.7 points (RGB-D) of their teacher; at h16 (6K parameters, five seeds) they are
  1.6 (one-camera 2D) to 4.3 points (two-camera) below it.
- **Distillation helps none of them by more than about a point.** Five seeds, paired with training
  the same student without a teacher (same seeds):
  - RGB-D: every objective equal or worse at every size (-2.3 to +0.1 points); logit L2 is worse on 4
    or 5 of 5 seeds at every size.
  - One-camera 2D: -1.8 to -0.4 at h16, -1.1 to +0.1 at h8, -0.1 to +0.8 at h4.
  - One-camera learned lift: the only consistent gain. `logit_kl` and `logit_kl+feat_l2` are +0.5 to
    +0.9 at every size (better on 3 or 4 of 5 seeds); `logit_l2` and `feat_l2` reach +1.3 at h16 (5 of
    5 seeds) but are -0.5 to +0.7 at the smaller sizes.
- **No collapse outside the two-camera input.** At h4 the students without a teacher vary by ±0.9 to
  ±1.5 points (lowest seed 58 to 62), so there is nothing for distillation to stabilise. A possible
  reason, not tested: the two-camera data has one sample per recording rather than one per camera and
  trains for 40 epochs, so its students get a quarter of the updates of the one-camera students
  (80 epochs) and half of those of the RGB-D students.
- **The layout model matters for three of the four inputs.** Dropping it costs 4.1 points (two-camera),
  3.9 (one-camera 2D), 2.5 (RGB-D) and 0.3 (learned lift) on hard samples. The learned-lift teacher
  itself leans on the layout (7.8 points better on predictable than on hard samples; the other
  teachers -1.8 to +3.8), and its students keep +3 to +7 even with the layout model in the loss.

<details>
<summary><b>RGB-D teacher (<code>depth3d</code>): every size and objective</b></summary>

One seed per cell (teacher `depth3d`):

| objective | h64 (77,762) | h32 (21,474) | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|---|---|
| *teacher (h128, 294,786): 71.1* | | | | | | |
| no teacher: plain CE (`plain`) | 66.8 | 66.4 | 66.8 | 63.2 | 61.1 | 64.9 |
| no teacher: CE + layout model (`label`) | 69.4 | 67.5 | 66.6 | 66.4 | **66.1** | 67.2 |
| `logit_kl` | 69.4 | 68.1 | 66.9 | 65.8 | <ins>65.6</ins> | 67.1 |
| `logit_l2` | 69.0 | 68.1 | 66.8 | 64.2 | 63.0 | 66.2 |
| `feat_l2` | 69.4 | 67.5 | 67.1 | 66.0 | 64.9 | 67.0 |
| `feat_ln` | **70.7** | 68.4 | 66.3 | 64.2 | 65.5 | 67.0 |
| `feat_cos` | <ins>69.8</ins> | **68.7** | 66.4 | 64.4 | 63.8 | 66.6 |
| `feat_l1` | 69.6 | <ins>68.5</ins> | 66.3 | 65.8 | 64.3 | 66.9 |
| `relation` | <ins>69.8</ins> | 66.5 | **67.9** | **66.9** | 65.4 | <ins>67.3</ins> |
| `logit_kl+feat_l2` | 69.6 | 68.0 | <ins>67.6</ins> | 66.3 | 65.3 | **67.4** |
| `logit_kl+relation` | 69.3 | 68.3 | 66.7 | <ins>66.5</ins> | 64.2 | 67.0 |

Five seeds, mean ± standard deviation:

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes | h4, each seed |
|---|---|---|---|---|---|
| no teacher: plain CE (`plain`) | 65.8 ± 1.0 | 64.4 ± 1.0 | 61.1 ± 1.7 | 63.8 | 61 62 62 63 58 |
| no teacher: CE + layout model (`label`) | **67.4 ± 0.7** | **67.0 ± 0.4** | <ins>64.6 ± 1.5</ins> | **66.3** | 66 62 66 65 64 |
| `logit_kl` | 67.0 ± 0.5 | **67.0 ± 0.8** | 64.4 ± 0.7 | <ins>66.1</ins> | 66 64 65 64 64 |
| `logit_l2` | 66.5 ± 0.9 | 64.9 ± 0.8 | 62.3 ± 0.6 | 64.6 | 63 63 63 62 62 |
| `feat_l2` | <ins>67.3 ± 0.5</ins> | 65.6 ± 1.2 | 63.6 ± 1.7 | 65.5 | 65 64 63 65 60 |
| `feat_cos` | 67.0 ± 0.5 | 65.4 ± 0.9 | **64.7 ± 1.0** | 65.7 | 64 64 66 66 64 |
| `logit_kl+feat_l2` | **67.4 ± 0.6** | <ins>66.2 ± 0.3</ins> | 64.2 ± 0.8 | 65.9 | 65 63 64 64 65 |

Full tables: [`docs/distillation/students_depth3d_1seed.md`](docs/distillation/students_depth3d_1seed.md),
[`docs/distillation/students_depth3d_5seeds.md`](docs/distillation/students_depth3d_5seeds.md).

</details>

<details>
<summary><b>one-camera learned-lift teacher (<code>lift3d</code>): every size and objective</b></summary>

One seed per cell (teacher `lift3d`):

| objective | h64 (77,762) | h32 (21,474) | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes |
|---|---|---|---|---|---|---|
| *teacher (h128, 294,786): 67.3* | | | | | | |
| no teacher: plain CE (`plain`) | <ins>66.8</ins> | 64.8 | 64.6 | 62.3 | 59.3 | 63.6 |
| no teacher: CE + layout model (`label`) | 66.1 | 65.4 | 64.4 | <ins>63.6</ins> | 60.3 | <ins>64.0</ins> |
| `logit_kl` | **67.2** | 65.3 | 63.7 | 63.1 | 59.9 | 63.8 |
| `logit_l2` | 66.3 | 65.3 | <ins>65.3</ins> | 62.8 | **62.3** | **64.4** |
| `feat_l2` | 65.4 | 65.2 | **65.5** | 62.9 | 58.5 | 63.5 |
| `feat_ln` | 65.6 | 65.7 | 62.8 | 63.5 | 59.2 | 63.4 |
| `feat_cos` | 66.0 | 65.1 | 63.1 | 62.6 | 60.3 | 63.4 |
| `feat_l1` | 66.2 | <ins>66.4</ins> | 63.6 | 62.1 | 58.7 | 63.4 |
| `relation` | 65.7 | **66.5** | 63.5 | 63.1 | 60.4 | 63.8 |
| `logit_kl+feat_l2` | 66.3 | 65.7 | <ins>65.3</ins> | **63.8** | <ins>60.7</ins> | **64.4** |
| `logit_kl+relation` | 65.8 | 65.5 | **65.5** | 62.6 | 59.1 | 63.7 |

Five seeds, mean ± standard deviation:

| objective | h16 (6,386) | h8 (2,106) | h4 (782) | mean over sizes | h4, each seed |
|---|---|---|---|---|---|
| no teacher: plain CE (`plain`) | 64.1 ± 0.7 | 62.8 ± 0.8 | 58.7 ± 0.7 | 61.9 | 59 57 59 58 59 |
| no teacher: CE + layout model (`label`) | 64.2 ± 0.3 | 62.8 ± 1.5 | 59.4 ± 0.9 | 62.1 | 60 61 59 59 58 |
| `logit_kl` | <ins>65.1 ± 0.8</ins> | **63.4 ± 1.1** | **60.1 ± 0.6** | **62.8** | 60 59 61 61 60 |
| `logit_l2` | **65.5 ± 0.3** | 62.6 ± 0.6 | **60.1 ± 1.2** | <ins>62.7</ins> | 62 59 60 60 59 |
| `feat_l2` | **65.5 ± 0.4** | 63.1 ± 1.5 | 58.9 ± 2.0 | 62.5 | 59 61 60 61 55 |
| `feat_cos` | 64.4 ± 1.0 | 62.9 ± 0.8 | <ins>59.8 ± 1.3</ins> | 62.4 | 60 59 60 62 58 |
| `logit_kl+feat_l2` | <ins>65.1 ± 0.5</ins> | <ins>63.3 ± 1.0</ins> | **60.1 ± 0.8** | **62.8** | 61 59 60 61 60 |

Full tables: [`docs/distillation/students_lift3d_1seed.md`](docs/distillation/students_lift3d_1seed.md),
[`docs/distillation/students_lift3d_5seeds.md`](docs/distillation/students_lift3d_5seeds.md).

</details>

<details>
<summary><b>one-camera 2D teacher (<code>rgb2d</code>): every size and objective</b></summary>

One seed per cell (teacher `rgb2d`):

| objective | h64 (76,162) | h32 (20,674) | h16 (5,986) | h8 (1,906) | h4 (682) | mean over sizes |
|---|---|---|---|---|---|---|
| *teacher (h128, 291,586): 66.6* | | | | | | |
| no teacher: plain CE (`plain`) | 60.6 | 60.8 | 61.3 | 58.5 | 56.6 | 59.6 |
| no teacher: CE + layout model (`label`) | 66.2 | 64.7 | <ins>65.5</ins> | 63.8 | 62.0 | <ins>64.4</ins> |
| `logit_kl` | **66.9** | <ins>66.1</ins> | **65.7** | 60.0 | <ins>62.2</ins> | 64.2 |
| `logit_l2` | <ins>66.6</ins> | 65.0 | 64.9 | 62.8 | 61.6 | 64.2 |
| `feat_l2` | 66.2 | **66.3** | 64.9 | **65.6** | <ins>62.2</ins> | **65.0** |
| `feat_ln` | 65.0 | 65.2 | 62.4 | <ins>64.4</ins> | 60.9 | 63.6 |
| `feat_cos` | 64.9 | 65.6 | 63.2 | 64.3 | **63.6** | 64.3 |
| `feat_l1` | 65.6 | 65.2 | 64.9 | 63.4 | 61.0 | 64.0 |
| `relation` | 65.7 | 64.1 | 65.3 | 62.0 | 60.6 | 63.5 |
| `logit_kl+feat_l2` | 66.1 | 64.1 | 63.7 | 61.0 | 61.7 | 63.3 |
| `logit_kl+relation` | 65.0 | 64.3 | 64.8 | 61.3 | 61.5 | 63.4 |

Five seeds, mean ± standard deviation:

| objective | h16 (5,986) | h8 (1,906) | h4 (682) | mean over sizes | h4, each seed |
|---|---|---|---|---|---|
| no teacher: plain CE (`plain`) | 60.8 ± 0.6 | 59.1 ± 0.6 | 57.9 ± 1.1 | 59.3 | 57 59 59 58 57 |
| no teacher: CE + layout model (`label`) | **65.0 ± 0.7** | <ins>63.5 ± 0.4</ins> | 61.0 ± 0.9 | **63.2** | 62 60 61 60 62 |
| `logit_kl` | <ins>64.6 ± 1.3</ins> | 62.7 ± 1.6 | <ins>61.7 ± 0.8</ins> | <ins>63.0</ins> | 62 61 63 62 60 |
| `logit_l2` | 64.1 ± 0.8 | 63.1 ± 1.2 | 61.1 ± 0.7 | 62.8 | 62 62 61 61 60 |
| `feat_l2` | 63.9 ± 1.0 | **63.6 ± 1.7** | 61.6 ± 0.6 | <ins>63.0</ins> | 62 61 62 60 62 |
| `feat_cos` | 63.2 ± 0.6 | 63.0 ± 1.0 | 60.9 ± 1.5 | 62.4 | 64 60 60 60 61 |
| `logit_kl+feat_l2` | 63.5 ± 0.8 | 62.4 ± 1.5 | **61.8 ± 0.4** | 62.6 | 62 62 62 62 61 |

Full tables: [`docs/distillation/students_rgb2d_1seed.md`](docs/distillation/students_rgb2d_1seed.md),
[`docs/distillation/students_rgb2d_5seeds.md`](docs/distillation/students_rgb2d_5seeds.md).

</details>


### Reliance on the table layout (two-camera teacher)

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

1. **For deployment, use a small student trained the normal way, with the layout model in the
   loss.** For the two-camera input the h32 student (21K parameters, 14x smaller, about 5x faster on a
   CPU) matches the teacher; for the other inputs the h64 student (77K, about 4x smaller) is within
   2 points. No teacher is needed.
2. **Distillation is not worth it here.** Across four teachers and five student sizes it never adds
   more than about a point, except that it stops the 782-parameter two-camera student from collapsing.
   If a model that small is needed, use output distillation (`logit_kl`, `logit_l2`) or cosine feature
   distillation (`feat_cos`); avoid plain L2 feature matching, which failed once at that size.
3. **Keep the layout model in the loss for every student.** It is worth about 4 points on hard
   samples for the two-camera and one-camera 2D inputs and 2.5 for RGB-D (five seeds, small sizes),
   more than any distillation objective, and without it the students learn the layout shortcut.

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

- One seed for the teachers and for the size sweeps; five seeds only at h16, h8 and h4 (for all four
  teachers). Differences of 1 to 2 points are not established anywhere.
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

# Students: every objective at one width per run, for every teacher (each run takes seconds to a minute)
for k in tri3d depth3d lift3d rgb2d; do for h in 64 32 16 8 4; do
  BC_STUDENT_HIDDEN=$h PYTHONPATH=experiments python experiments/distill.py $k
done; done

# Five-seed confirmation at the small widths, into results/distill/<teacher>_5seeds/
for k in tri3d depth3d lift3d rgb2d; do for h in 16 8 4; do
  BC_STUDENT_HIDDEN=$h BC_DISTILL_SEEDS=0,1,2,3,4 BC_DISTILL_TAG=_5seeds PYTHONPATH=experiments \
    python experiments/distill.py $k plain label logit_kl logit_l2 feat_l2 feat_cos logit_kl+feat_l2
done; done

PYTHONPATH=experiments python experiments/distill.py table tri3d      # rebuild one teacher's summary table
PYTHONPATH=experiments python experiments/distill.py readme tri3d     # print that teacher's README tables
PYTHONPATH=experiments python experiments/distill.py summary          # one row per teacher
PYTHONPATH=experiments python experiments/distill_figures.py          # Part 2 figures and slide tables
PYTHONPATH=experiments python experiments/e2e_frames.py              # frame cache for the end-to-end student
PYTHONPATH=experiments python experiments/e2e.py train label logit_l2   # end-to-end student, seeds from BC_E2E_SEEDS
BC_DEVICE=cpu PYTHONPATH=experiments python experiments/distill_paper.py   # numbers, table and figure for the report
PYTHONPATH=experiments python experiments/presentation.py final --no-examples   # presentation kit, slides 16-18
```

Each command can run as its own GPU job; we ran one job per input or width side by side on a SLURM
cluster. From an empty disk: download (5 subjects at a time) 13 minutes, preprocessing 5, whole-body
keypoints on eight GPUs 9, teachers up to 17 (the RGB-D input is the slow one). Each teacher then has
160 student runs (55 in the sweep, 105 in the five-seed check): a few minutes in all for the
two-camera teacher, about 25 GPU-minutes per student width for the one-camera teachers, whose runs
take up to a minute each.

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
| [`experiments/distill_figures.py`](experiments/distill_figures.py) | Part 2 figures (`docs/figures/distill_*`, `e2e_*`) and slide tables; re-scores the smallest two-camera students run by run |
| [`experiments/e2e.py`](experiments/e2e.py) | end-to-end student (90,325 parameters): both cameras' pixels and the object positions to a probability over the objects, no pose estimator; trained without a teacher and with every distillation loss |
| [`experiments/e2e_frames.py`](experiments/e2e_frames.py) | frame cache for the end-to-end student (`data/cache/e2e_frames.npy`, `e2e_meta.npz`) |
| [`experiments/distill_paper.py`](experiments/distill_paper.py) | numbers, table (`docs/figures/tables/distill_students.tex`) and figure (`docs/figures/e2e_over_reach`) for the report's distillation section, with recording-level bootstrap intervals |
| [`docs/distillation/`](docs/distillation/) | the generated tables: the four teachers, and per teacher the one-seed sweep and the five-seed confirmation; [`figures.md`](docs/distillation/figures.md) lists the Part 2 figures |
| [`presentation/`](presentation/README.md) | slides 16-18 (Part 2) and two backup slides added to the presentation kit |
| `before_contact/dev.py` | cache files are now written atomically, so a killed or requeued job never leaves a half-written cache |
