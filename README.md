# Before Contact: Early Prediction of Human-Object Interactions

CMU 16-824 (Visual Learning and Recognition) course project.
Aaron Jacobs, Sijia Li, Soumya Teotia, Eric Zhu.

**Question.** A person reaches toward a table with several objects on it. Using only a few
video frames that end *before* the hand touches anything, can we tell which object they are
going for? How does accuracy change as we (a) use fewer frames and (b) predict earlier?

**Status.** The code is complete and has been run end to end on one DexYCB subject. The
experiments in the proposal have not been run yet. See [Open decisions](#open-decisions-for-the-team)
for what the team should agree on before running them.

## What is in here

| Proposal item | Where |
|---|---|
| DexYCB, one camera, clips cut off before contact | `scripts/download_dexycb.py`, `scripts/preprocess.py`, `before_contact/data.py` |
| Small temporal model over hand keypoints that ranks candidate objects | `before_contact/models.py` |
| Single-frame model | the same model with a frame budget of 1 |
| Closest-object baseline (plus chance and a velocity-extrapolation baseline) | `before_contact/baselines.py` |
| RGB features from a pretrained image encoder, alone and fused with keypoints | `scripts/extract_features.py`, `model.modality` |
| Frame budget x how-early sweep | `scripts/run_sweep.py`, `scripts/summarize.py` |

Not implemented (the "if time permits" items): highlighting the predicted object with a
segmentation mask, the occluded-arm test, and the KIT Bimanual Actions dataset.

## Setup

```bash
conda env create -f environment.yml      # Python 3.11, PyTorch, and this package
conda activate before-contact
pytest                                   # 8 tests on synthetic data, no download needed, ~5 s
```

Hardware: everything fits comfortably on one 8 GB GPU (developed on an RTX 2080). The models
are tiny and the image encoder is frozen and run once, so the whole grid takes hours, not days.

## Running the experiments

```bash
# 1. Data: ~120 GB of downloads in total, but only ~7 GB is kept (one camera, RGB + labels).
#    Archives are fetched one subject at a time and deleted after extraction,
#    so you need about 20 GB of free disk at the peak.
python scripts/download_dexycb.py

# 2-5. Preprocess, cache RGB features, train the grid, make tables and figures.
bash scripts/run_all.sh
```

`run_all.sh` is just these four steps, each of which can be rerun on its own and skips work
that is already done:

| Step | What it does | Time (RTX 2080, estimated for all 10 subjects) |
|---|---|---|
| `python scripts/preprocess.py` | Reads labels, finds the contact frame, writes one small record per sequence, prints timing statistics | ~1 min |
| `python scripts/extract_features.py` | Runs the frozen image encoder on hand and object crops and caches the features | ~6 min |
| `python scripts/run_sweep.py` | Trains 3 modalities x 5 frame budgets x 3 horizons x 3 seeds = 135 models, and evaluates the baselines | ~2-3 h |
| `python scripts/summarize.py` | Writes `results/summary.csv`, `results/summary.md` and two figures | seconds |

Other useful commands:

```bash
python scripts/train.py sample.num_frames=4 sample.horizon_ms=400    # one configuration
python scripts/visualize_sample.py sample.num_frames=4               # see exactly what the model sees
python scripts/run_sweep.py model.kp_dim=3 out_dir=runs/kp3d results_dir=results/kp3d   # 3D keypoints
python scripts/run_sweep.py model.temporal=transformer out_dir=runs/tf results_dir=results/tf
```

Every setting lives in [`configs/default.yaml`](configs/default.yaml) and can be overridden on
the command line as `section.key=value`.

**Try it on one subject first** (a 12 GB download, about a minute of compute). It uses a
within-subject split, so the numbers only show that the pipeline works:

```bash
python scripts/download_dexycb.py --subjects 1
bash scripts/run_all.sh --config configs/one_subject.yaml
```

## How the task is set up

**Dataset.** [DexYCB](https://dex-ycb.github.io): 10 subjects x 100 recordings each, 30 fps,
640x480. In each recording 3-5 YCB objects sit on a table and the subject picks up one of
them. A "subject" archive is all recordings of one person. We use one of the eight cameras
(`932122061900`, an elevated three-quarter view where the arm and all objects are visible).

**Candidates and label.** The candidates are the objects on the table; the label is the one
that gets picked up (`ycb_grasp_ind` in the dataset). Chance is about 25%.

**Contact time.** DexYCB does not annotate contact, so we derive it: the first frame where any
hand joint is within 1 cm of the target object's surface (`contact.method: distance`). An
alternative definition, the first frame the object moves, is available as `contact.method: motion`;
on subject 1 it fires a median of 7 frames (~230 ms) later.

**What the model sees.** For a horizon of *h* ms, the last observed frame is *h* ms before
contact. The observation period is the 16 frames (0.53 s) ending there, and a frame budget of
*K* means *K* frames spread evenly over that period. Nothing after the cutoff reaches a model or
a baseline; a unit test corrupts all later frames and checks that no input changes.

**Inputs.**
- *Keypoints (`kp`)*: the 21 hand joints in the image, plus each candidate's position and size
  relative to them.
- *RGB (`rgb`)*: frozen ResNet-18 features of a crop around the hand and a crop around each
  candidate, plus where those crops are in the image.
- *Both (`kp+rgb`)*.

**Model.** For each candidate, a per-frame MLP followed by a GRU (or transformer, or mean
pooling) over the *K* frames; one attention layer lets candidates compare against each other;
a linear layer gives each candidate a score. 260k parameters with keypoints, 340k with both inputs.

**Evaluation.** Top-1 accuracy on held-out subjects (the DexYCB "s1" split: train on subjects
1-6 and 10, validate on 7, test on 8-9). The epoch is chosen on validation accuracy. Every
frame budget and horizon is evaluated on the same set of sequences.

## What the one-subject run showed

These come from subject 1 only (100 recordings) and are observations about the data, not
results.

- **Reaches are short.** The hand is visible for a median of 22 frames (0.73 s) before contact,
  and as few as 12. That is why the observation period defaults to 16 frames and the frame
  budgets to 1/2/4/8/16 rather than the 4/8/16/32 in the proposal: with a 32-frame period most
  of the frames would be from before the hand appears.
- **100 ms before contact is nearly solved by geometry.** In 3D, "pick the closest object" was
  right in all 20 test recordings at 100 ms (70% in 2D). At 400 ms it dropped to 45% in 3D and
  20% in 2D, around chance. The interesting range is 200-400 ms; much longer horizons are not
  available because the reaches are too short.
- **The pipeline runs.** Download, preprocessing, feature extraction, a 12-model sweep and the
  summary all completed; GPU memory use was negligible.

## Open decisions for the team

1. **Frame budgets.** Keep the data-driven 1/2/4/8/16 over a 16-frame period, or follow the
   proposal's 4/8/16/32 (`sample.window_frames=32 sweep.num_frames='[4,8,16,32]'`)?
2. **Ground-truth keypoints and object boxes.** Hand joints and object locations come from the
   dataset annotations, not from a detector. That isolates the forecasting question, but a
   deployed system would have noisier inputs. Running an off-the-shelf hand-pose model is a
   possible extension.
3. **2D or 3D keypoints.** The default is 2D, which is what a single RGB camera gives you. 3D
   (`model.kp_dim=3`) is supported and makes the geometric baselines much stronger.
4. **Contact definition and threshold** (see above).
5. **Split.** With 200 test recordings from two subjects, a difference of a few points between
   methods is within noise; three seeds are averaged by default. Adding cameras
   (`data.serials`) multiplies the data at ~0.7 GB per subject per camera.
6. **Image encoder.** ResNet-18 by default; `rgb.encoder=resnet50` or `dinov2_vits14` also work.

## Repository layout

```
before_contact/     library: dataset readers, preprocessing, samples, model, baselines, training
scripts/            command-line entry points (download, preprocess, features, train, sweep, summarize)
configs/            default.yaml and a one-subject smoke-test config
tests/              unit tests that build a small synthetic dataset in the DexYCB layout
data/ runs/ results/   created locally, never committed
```

## Data license

DexYCB is released under CC BY-NC 4.0 and is not redistributed here. If you use it, cite
Chao et al., "DexYCB: A Benchmark for Capturing Hand Grasping of Objects", CVPR 2021.
