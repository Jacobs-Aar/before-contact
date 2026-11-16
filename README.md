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
