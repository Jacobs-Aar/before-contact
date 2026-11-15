# Before Contact: Early Prediction of Human-Object Interactions

CMU 16-824 (Visual Learning and Recognition) course project.
Aaron Jacobs, Sijia Li, Soumya Teotia, Eric Zhu.

**Question.** A person reaches toward a table with several objects on it. Using only a few
video frames from the early part of the reach, can we tell which object they are going for?
How does accuracy change as we (a) use fewer frames and (b) answer earlier in the reach?

## Current results

Two pipelines live side by side. The **baseline** (`data.py`, `models.py`, `engine.py`; tag
`v1-baseline`) is described further down. The **streaming pipeline** (`stream.py`, `refine.py`,
`dev.py`, `experiments/`) is the current one:

- The person is observed with a whole-body pose estimator (both arms, both hands, every frame),
  so nothing at test time depends on the dataset's hand annotation.
- A causal model runs over every frame and gives a prediction at each one.
- The table-layout shortcut (see "Two properties of DexYCB" below) is removed in training, and every
  result is reported separately for samples where layout alone predicts the target ("predictable")
  and where it does not ("hard").

Unseen subjects, hard samples, top-1 accuracy (%), three seeds. Reach completion is measured from
the first recorded frame. Full tables, both test sets and both axes: [`notes/results/g4/summary.md`](notes/results/g4/summary.md).

| sensors | input | 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|
| baseline v1 | detected arm + dataset hand annotation, 8 frames | 22 | 27 | 32 | 51 | 59 | 75 | 83 |
| one RGB camera | estimated 2D keypoints | 40 | 47 | 55 | 68 | 73 | 82 | 91 |
| one RGB camera | 2D + learned 3D lift of the hand | 42 | 49 | 58 | 69 | 78 | 83 | 91 |
| one RGB-D camera | keypoints lifted with the depth image | 43 | 50 | 63 | 72 | 79 | 90 | 97 |
| one RGB-D camera | depth lift + 2D + learned lift | 42 | 49 | 62 | 74 | 81 | 90 | 95 |
| two RGB cameras | triangulated 3D keypoints | 54 | 66 | 68 | 79 | 88 | 95 | 99 |
| two RGB cameras | triangulated 3D + both cameras' 2D | 51 | 62 | 73 | 81 | 92 | 95 | 100 |
| ceiling | dataset hand annotation, 3D | 50 | 53 | 66 | 80 | 91 | 97 | 100 |

Chance is 26%. The two-camera rows rest on 100 hard recordings (about +-5 points). On all
samples the same models score within a few points of these numbers, because the layout shortcut
has been removed (one RGB camera: 44 / 50 / 56 / 67 / 74 / 82 / 91).

![Accuracy on hard samples, unseen subjects](notes/results/g4/accuracy_hard_test_recording.png)

What the experiments showed (details and every table in [`notes/experiment_log.md`](notes/experiment_log.md)):

1. **The layout shortcut can be removed without discarding data.** Three remedies each add about
   10 points on hard samples: adding a frozen layout-only model to the logits during training,
   weighting samples by how badly layout predicts them, and moving each sample's distractors to
   positions drawn from where targets sit. With the last one, unseen subjects score the same on
   predictable and hard samples at every stage (46/45, 52/51, 57/57, 66/67 at 20-50%).
2. **Depth is the main lever early in the reach.** Two cameras triangulated beat one camera by
   12-17 points at 20-40%. A lifter that guesses depth from one camera helps only a little.
3. **Estimated keypoints are as good as the dataset's 2D hand annotation** for this task; in the
   image plane, tracking precision is not the limit.
4. **The amount of training data is a limit**: every two extra training subjects add about 5 points mid-reach.
5. **Frames matter in the streaming model.** Trained for mixed frame rates it loses about 2 points
   at 15 frames/s and 5-9 at 7.5 frames/s mid-reach. Table for unseen subjects:
   [`notes/results/g4/frame_rate.md`](notes/results/g4/frame_rate.md).
6. **The recording starts before the reach does** in a quarter of the recordings (the arm starts
   to move 20-35% of the way to contact). Measured from motion onset the curves are 1-4 points higher.
7. Tried and rejected: object-class embeddings (memorises), candidate-centred trajectory features
   (no change), smoothing the keypoints (worse), a one-camera model imitating the two-camera model
   (looked good in development through a leak, worse on unseen subjects).

### Running the streaming pipeline

```bash
# once: preprocess as below, then the pose estimator in its own environment (about 1 h on an RTX 2080)
python -m venv envs/pose
envs/pose/bin/pip install rtmlib pyyaml tqdm && envs/pose/bin/pip uninstall -y onnxruntime
envs/pose/bin/pip install "onnxruntime-gpu[cuda,cudnn]" && envs/pose/bin/pip install --no-deps -e .
envs/pose/bin/python scripts/extract_wholebody.py

# optional, for the RGB-D rows: depth images of the two cameras (about 6 GB kept)
python scripts/download_dexycb.py --serials 932122061900 932122062010 --depth --skip-common

# all rows of the table above: trains every configuration with 3 seeds, about 10 minutes
PYTHONPATH=experiments python experiments/final2.py g4
```

A model trains in about 10 seconds, so ideas are compared with subject-wise cross-validation
inside the training subjects (`before_contact/dev.py`); the test subjects are only used for the
final table. The scripts in `experiments/` are the individual studies, in the order they were run.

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

0. **Where 0% of the reach is.** The first recorded frame (current) or the frame the hand starts to
   move. A quarter of the recordings begin with the subject standing still for 20-35% of the timeline.
   Both are reported in `notes/results/g4/`.
0. **Which bias remedy to headline.** The frozen layout model in the loss did best on the development
   folds; resampling the distractors needs no layout model and is the cleanest on unseen subjects.
0. **Which sensor set-up is the main result.** One RGB camera, one RGB-D camera, or two RGB cameras
   with the dataset's calibration.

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
data/ runs/ results/   created locally, never committed
```

## Data license

DexYCB is released under CC BY-NC 4.0 and is not redistributed here. If you use it, cite
Chao et al., "DexYCB: A Benchmark for Capturing Hand Grasping of Objects", CVPR 2021.
