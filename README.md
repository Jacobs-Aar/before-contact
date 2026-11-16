# Before Contact: Early Prediction of Human-Object Interactions

CMU 16-824 (Visual Learning and Recognition) course project.
Aaron Jacobs, Sijia Li, Soumya Teotia, Eric Zhu.

**Question.** A person reaches toward a table with several objects on it. Using only a few
video frames from the early part of the reach, can we tell which object they are going for?
How does accuracy change as we (a) use fewer frames and (b) answer earlier in the reach?

## Current results

**Documentation, final numbers, figures and outlines: start at [`docs/README.md`](docs/README.md).**

Two pipelines live side by side. The **baseline** (`data.py`, `models.py`, `engine.py`; tag
`v1-baseline`) is described further down. The **streaming pipeline** (`stream.py`, `refine.py`,
`dev.py`, `experiments/`) is the current one:

- The person is observed with a whole-body pose estimator (both arms, both hands, every frame),
  so nothing at test time depends on the dataset's hand annotation.
- A causal model runs over every frame and gives a prediction at each one.
- The table-layout shortcut (see "Two properties of DexYCB" below) is removed in training by moving
  the other objects to typical target positions, and every result is reported separately for
  samples where layout alone predicts the target ("predictable") and where it does not ("hard").

Unseen subjects, hard samples, top-1 accuracy (%), mean of five seeds. Reach completion is
measured from the frame the hand starts to move (0%) to contact (100%). Every table, with
intervals, both test sets and both axes: [`docs/final_results.md`](docs/final_results.md).

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| baseline v1 (recording axis) | detected arm + dataset hand annotation, 8 frames | 24 | 22 | 27 | 32 | 51 | 59 | 75 | 83 |
| one RGB camera | 2D keypoints + learned 3D lift of the hand | 39 | 46 | 51 | 62 | 73 | 80 | 85 | 92 |
| one RGB-D camera | depth lift + 2D + learned lift | 37 | 46 | 53 | 66 | 74 | 84 | 89 | 95 |
| two RGB cameras | triangulated 3D + both cameras' 2D | 41 | 52 | 61 | 76 | 84 | 91 | 95 | 100 |
| ceiling | dataset hand annotation, 3D | 42 | 50 | 55 | 71 | 84 | 94 | 98 | 99 |

All rows except the baseline are trained with a frozen layout-only model in the loss (below) and
run without it. Chance is 25%. The intervals over recordings are about +-7 points for the one-camera rows (214
hard samples) and +-9 for the two-camera row (100 hard recordings).

![Accuracy on hard samples, unseen subjects](docs/figures/final_headline_hard_onset.png)

What the experiments showed (the story in [`docs/project_overview.md`](docs/project_overview.md),
every experiment in [`notes/experiment_log.md`](notes/experiment_log.md)):

1. **The layout shortcut is large and can be trained out without discarding data.** With no remedy
   a model is 6 to 21 points better on predictable than on hard samples (25 to 34 points at the
   start of the reach). The main results use a *layout model in the loss*: a model that sees only
   the object positions is trained first and frozen; while the main model trains, the layout
   model's log-probabilities are added to its scores before the loss, so the main model is only
   rewarded for what the layout cannot explain. At test time the main model runs alone. Scored on
   predictable and hard samples separately
   ([figure](docs/figures/final_predictable_vs_hard.png)), the final models show no detectable
   layout advantage from about a third of the reach on; in the first tenth an advantage of 14 to
   21 points remains. Moving each sample's distractors to typical target positions, or weighting
   samples by how badly layout predicts them, does about as well.
2. **Depth is the main lever early in the reach.** Two cameras triangulated (hand located to
   0.9 cm) match a model fed the dataset's 3D hand annotation up to half-reach; one RGB-D camera
   is in between; one RGB camera is last.
3. **Estimated keypoints are as good as the dataset's 2D hand annotation** for this task; in the
   image plane, tracking precision is not the limit.
4. **The amount of training data is a limit**: every two extra training subjects add about 5 points mid-reach.
5. **Frames matter in the streaming model.** Halving the frame rate to 15 per second costs 2-7
   points between 20% and 60% of the reach, 7.5 per second costs 7-18. The recurrent model reads
   every frame from the first one; giving it a fixed set of frames from the start of the movement
   instead is no better, because the per-frame motion features already carry most of the history.
6. **In real time:** a reach lasts about 0.8 s; with two cameras the prediction is right 65% of
   the time 0.5 s before contact and 91% at 0.3 s (hard samples).
7. Tried and rejected: object-class embeddings, candidate-centred trajectory features, smoothing
   the keypoints, a one-camera model imitating the two-camera model (looked good in development
   through a leak, worse on unseen subjects).

### Running the streaming pipeline

```bash
# once: preprocess as below, then the pose estimator in its own environment (about 1 h on an RTX 2080)
python -m venv envs/pose
envs/pose/bin/pip install rtmlib pyyaml tqdm && envs/pose/bin/pip uninstall -y onnxruntime
envs/pose/bin/pip install "onnxruntime-gpu[cuda,cudnn]" && envs/pose/bin/pip install --no-deps -e .
envs/pose/bin/python scripts/extract_wholebody.py

# for the RGB-D rows: depth images of the two cameras (about 6 GB kept)
python scripts/download_dexycb.py --serials 932122061900 932122062010 --depth --skip-common

# final run: every input x every bias remedy, five seeds (about 1 hour), then tables and figures
PYTHONPATH=experiments python experiments/final3.py final session
PYTHONPATH=experiments python experiments/final_framerate.py final
PYTHONPATH=experiments python experiments/pose_error.py final
PYTHONPATH=experiments python experiments/make_tables.py final
PYTHONPATH=experiments python experiments/figures.py final
PYTHONPATH=experiments python experiments/qualitative.py final --clips 5
```

A model trains in well under a minute, so ideas are compared with subject-wise cross-validation
inside the training subjects (`before_contact/dev.py`); the test subjects are only used for the
final tables. The scripts in `experiments/` named `g*` are the individual studies, in the order
they were run; `final2.py` produced the earlier generations in `notes/results/`.

## What is in here

| Piece | Where |
|---|---|
| DexYCB download that keeps only the cameras we use | `scripts/download_dexycb.py` |
| Contact detection and per-recording records | `scripts/preprocess.py`, `before_contact/preprocess.py` |
| Arm keypoints from an off-the-shelf body-pose detector | `scripts/extract_pose.py` |
| Frozen image-encoder features | `scripts/extract_features.py` |
| Reach-completion sampling, mirroring, feature construction | `before_contact/data.py` |
| Candidate-ranking model (single-frame when the frame budget is 1) | `before_contact/models.py` |
| Training-free baselines | `before_contact/baselines.py` |
| Experiment grid, tables and figures | `scripts/run_sweep.py`, `scripts/summarize.py` |
| Whole-body pose estimator (arms and hands on every frame) | `scripts/extract_wholebody.py` |
| Streaming model, feature groups, augmentations, two-camera triangulation, depth lifting | `before_contact/stream.py` |
| Learned causal hand refiner / 3D lifter | `before_contact/refine.py` |
| Cross-validation harness and the individual studies | `before_contact/dev.py`, `experiments/` |
| Final evaluation, tables, figures, qualitative examples | `experiments/final3.py`, `make_tables.py`, `figures.py`, `qualitative.py` |
| Documentation: final results, figures, overview, report and presentation outlines | `docs/` |
| Running record of every experiment and result | `notes/experiment_log.md`, `notes/results/` |

Not implemented: highlighting the predicted object with a segmentation mask, the
occluded-arm test, and the KIT Bimanual Actions dataset.

## Setup

```bash
conda env create -f environment.yml      # Python 3.11, PyTorch, and this package
conda activate before-contact
pytest                                   # tests on synthetic data, no download needed
```

Everything fits on one 8 GB GPU (developed on an RTX 2080).

## Running the baseline experiments

```bash
# 1. Data: ~120 GB of downloads in total, ~14 GB kept (two cameras, RGB + labels).
#    Archives are fetched one subject at a time and deleted after extraction.
python scripts/download_dexycb.py --serials 932122061900 932122062010

# 2. Everything else.
bash scripts/run_all.sh
```

`run_all.sh` runs these steps; each can be rerun on its own and skips finished work:

| Step | What it does | Time on an RTX 2080, all 10 subjects, 2 cameras |
|---|---|---|
| `scripts/preprocess.py` | Reads labels, finds the contact frame, writes one small record per recording | ~1 min |
| `scripts/extract_pose.py` | Runs Keypoint R-CNN and keeps shoulders, elbows and wrists | ~1.5 h |
| `scripts/extract_features.py` | Runs the frozen image encoder on whole frames and object crops | ~7 min |
| `scripts/run_sweep.py` | Trains 6 input types x 5 frame budgets x 3 seeds and evaluates the baselines | ~40 min per seed |
| `scripts/summarize.py` | Writes `results/summary.md`, `summary.csv` and figures, including accuracy split by whether the table layout alone predicts the target | seconds |

Other useful commands:

```bash
python scripts/train.py model.modality=arm+hand sample.num_frames=4     # one configuration
python scripts/visualize_sample.py sample.num_frames=4 0.3              # what the model sees at 30% of the reach
python scripts/run_sweep.py split.train_serials='[932122061900]' out_dir=runs/xview results_dir=results/xview
                                                                         # train on one camera, test on both
```

Every setting lives in [`configs/default.yaml`](configs/default.yaml) and can be overridden on
the command line as `section.key=value`.

**One-subject smoke test** (a 12 GB download, a few minutes of compute; within-subject split,
so the numbers only show that the pipeline works):

```bash
python scripts/download_dexycb.py --subjects 1 --serials 932122061900 932122062010
bash scripts/run_all.sh --config configs/one_subject.yaml
```

## How the task is set up

**Dataset.** [DexYCB](https://dex-ycb.github.io): 10 subjects x 100 recordings each, 30 fps,
640x480. In each recording 3-5 YCB objects sit on a table and the subject picks one up. Each
subject uses the right hand in about half the recordings and the left in the rest. We use the
two elevated side cameras (`932122061900` and `932122062010`); each (recording, camera) pair
is one sample.

**Candidates and label.** The candidates are the objects on the table; the label is the one
that gets picked up.

**Contact.** DexYCB does not annotate contact. We define it as the first frame where any hand
joint is within 1 cm of the target's surface (`contact.method`).

**Reach completion instead of time.** Reaches differ in speed by about 3x, so "200 ms before
contact" is a different stage of a fast reach than of a slow one. Each recording therefore gets
a progress axis: 0% at the first recorded frame (the arm starts moving within a frame or two
of it) and 100% at contact. A model that must answer at 30% completion sees frames from the
start up to 30% of the way to contact and nothing later. A frame budget of *K* means *K* frames
spread evenly over that span.

**Inputs** (`model.modality`, combined with `+`):
- `arm`: both shoulders, elbows and wrists from a body-pose detector, available from the first
  frame. Both arms are given, so the model is not told which hand will reach.
- `hand`: the dataset's 21 hand keypoints. These only begin once the reach is under way (they
  exist at 33% of cutoffs at 10% completion, 85% at 50% and nearly all from 60% on). A frame
  without them is an empty input, so a hand-only model is at chance early in the reach.
- `rgb`: frozen ResNet-18 features of the whole frame and of a crop around each candidate.
- `scene`: the candidate boxes only, with no view of the person. This is a control; see below.

**Model.** For each candidate, a per-frame MLP followed by a GRU (or transformer, or mean
pooling) over the *K* frames; one attention layer lets candidates compare against each other;
a linear layer scores each candidate. Roughly 0.3M parameters.

**Training.** Each model is trained once with a random cutoff per sample (10-90% completion)
and tested at every 10% step, so a single run gives a full accuracy-versus-completion curve.
Training samples are mirrored left-right with probability 0.5: keypoints, boxes and image
features are all flipped together and left/right arm joints trade places.

**Evaluation.** Two test sets, as accuracy over candidates:
- `test`: subjects 8 and 9, never seen in training.
- `test_seen`: 10% of the recordings of each training subject, held out.
Another 10% of each training subject's recordings is the validation set used to pick the epoch.

## Two properties of DexYCB that matter for this task

Both were found while testing the pipeline and are handled in the code.

1. **The object annotations give the answer away.** Distractor objects have exactly constant
   annotated poses, while the target's annotated pose drifts by fractions of a millimetre from
   the first frame, long before it is touched. On subject 1, "the object whose annotation moved"
   is the target in 100% of recordings at 10% completion. We pin every object to its
   first-frame pose (`data.freeze_objects`), which is physically accurate and removes the leak.
   A unit test checks that no per-frame object annotation reaches a model.
2. **Table layout alone predicts the target well above chance.** Targets were placed in a
   smaller region of the table than distractors. A model that sees only the candidate boxes,
   with no person in view, reaches about 45% on unseen subjects and 57% on held-out recordings
   of training subjects, against 26% for uniform guessing. The `scene` model measures this and is the floor that an
   early prediction has to beat; uniform chance is not. `summarize.py` also reports every method
   separately on the samples where the layout-only model is right and where it is wrong, which
   shows whether a method reads the person or the layout.

## Open decisions for the team

Decided for the final results (15 Nov): reach completion is measured from motion onset; the
bias remedy of the main results is the layout model in the loss, with resampled distractors
reported beside it; one RGB-D camera and two RGB cameras are the main set-ups, one RGB camera is reported with them.

Still open: object positions come from the dataset (a detector is the next ablation), and whether
to try further ideas before the report (listed at the end of `docs/project_overview.md`).

The items below concern the baseline pipeline.

1. **Ground-truth object boxes.** Object locations come from the dataset, not a detector.
2. **Pose detector.** Keypoint R-CNN is the simple first choice. Its wrist lands a median of
   about 5 pixels from the annotated wrist; a stronger detector may help early in the reach.
3. **Where 0% is.** The first recorded frame by default; `reach.start` also offers the first
   hand annotation or a detected motion onset.
4. **Mirroring and the two cameras.** A mirrored view from one camera is not the same as the
   other camera's view, so mirroring is used as augmentation rather than as a substitute.
5. **Image encoder.** ResNet-18 by default; `rgb.encoder=resnet50` or `dinov2_vits14` also work.

## Repository layout

```
before_contact/     library: dataset readers, preprocessing, samples, model, baselines, training
scripts/            command-line entry points
configs/            default.yaml and a one-subject smoke-test config
tests/              unit tests that build a small synthetic dataset in the DexYCB layout
experiments/        the individual studies and the final evaluation
docs/               final results, figures, overview and outlines (start at docs/README.md)
notes/              experiment log and results of earlier versions
data/ runs/ results/   created locally, never committed
```

## Data license

DexYCB is released under CC BY-NC 4.0 and is not redistributed here. If you use it, cite
Chao et al., "DexYCB: A Benchmark for Capturing Hand Grasping of Objects", CVPR 2021.
