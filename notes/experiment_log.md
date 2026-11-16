# Experiment log

A running record of what was built, what was run, and what came out. Newest entries at the bottom.
Each generation keeps its own folders (`runs/<gen>/`, `results/<gen>/`); the tables and figures that
matter are copied to `notes/results/<gen>/` so they are versioned with the code.

Conventions
- Accuracy is top-1 over the candidate objects; "unseen" = test subjects 8 and 9, "seen" = held-out
  recordings of training subjects. Reach completion: 0% = first recorded frame, 100% = contact.
- "Predictable" / "hard" = samples where the layout-only model (candidate boxes, no person) does /
  does not pick the target. A method that reads the person scores about the same on both.
- Choices between ideas are made on development data (training subjects only), never on the test sets.

## Targets (hard samples, unseen subjects)

| reach completed | 20% | 30-35% | 45-50% | 60% |
|---|---|---|---|---|
| target | 35 | 60 | 80 | ~100 |

## v1 baseline (tag `v1-baseline`, results in `notes/results/v1/`)

Inputs: Keypoint R-CNN arms (`arm`), dataset hand keypoints in 2D (`hand`), frozen ResNet-18 (`rgb`),
candidate boxes only (`scene`). 6 inputs x 5 frame budgets x 3 seeds, about 40 min per seed.

Unseen subjects, 8 frames, mean of 3 seeds:

| input | 10% | 30% | 50% | 70% | 90% |
|---|---|---|---|---|---|
| scene (layout only) | 44.2 | 44.2 | 44.2 | 44.2 | 44.2 |
| arm | 43.8 | 45.4 | 48.0 | 52.9 | 57.8 |
| hand | 28.5 | 34.1 | 58.6 | 82.4 | 91.9 |
| arm+hand | 48.3 | 52.7 | 65.3 | 82.0 | 88.9 |
| arm+rgb | 44.3 | 45.1 | 47.4 | 50.1 | 53.5 |
| arm+hand+rgb | 44.3 | 48.5 | 54.6 | 67.6 | 79.7 |

Same models split by layout (unseen subjects, 8 frames):

| input | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| arm | predictable | 74 | 76 | 78 | 77 | 77 | 75 | 78 | 80 | 82 |
| arm | hard | 19 | 19 | 19 | 22 | 25 | 28 | 33 | 36 | 38 |
| arm+hand | predictable | 79 | 82 | 84 | 82 | 84 | 87 | 91 | 95 | 96 |
| arm+hand | hard | 24 | 22 | 27 | 32 | 51 | 59 | 75 | 82 | 83 |
| hand | predictable | 37 | 40 | 41 | 45 | 65 | 85 | 89 | 96 | 98 |
| hand | hard | 22 | 24 | 29 | 38 | 54 | 66 | 77 | 85 | 87 |
| heading of hand, 3D (no training) | predictable | 35 | 39 | 39 | 46 | 55 | 63 | 66 | 68 | 72 |
| heading of hand, 3D (no training) | hard | 32 | 33 | 39 | 45 | 53 | 64 | 68 | 71 | 71 |

Findings
1. The trained models lean on the table layout: early in the reach the arm models are at or below
   chance on hard samples. The training-free heading rule scores the same on both groups, so the two
   groups are equally difficult and the gap is learned bias.
2. Image features hurt on unseen subjects in every pairing; dropped from later generations.
3. Frame budget makes little difference (1 to 16 frames within a few points).

## Why the arm input was weak (diagnostics, 8 frames, one seed, unseen subjects)

Keypoint R-CNN finds the wrist to within 5-10 px but confuses the two arms: both wrists land on the
same spot in 29% of frames, and the reaching wrist changes left/right slot mid-reach in 48% of
recordings. The wrist is also the wrong point: late in the reach it is a median 114 px from the
target while the nearest distractor is 96 px from the target.

| input | 50% | 70% | 90% |
|---|---|---|---|
| arm (detected) | 47 | 54 | 60 |
| arm with the annotated wrist swapped in | 48 | 57 | 61 |
| annotated wrist only, 2D | 48 | 67 | 74 |
| annotated wrist only, 3D | 58 | 80 | 88 |
| full annotated hand, 3D | 70 | 94 | 100 |
| detected moving arm + forearm extended past the wrist | 50 | 62 | 67 |

## Whole-body estimator pilot (RTMW via rtmlib, 98 samples, 2,800 frames)

| check | Keypoint R-CNN | RTMW whole-body |
|---|---|---|
| wrist error vs annotation, median px | 8.8 | 7.7 |
| frames with both wrists on one spot | 34% | 9% |
| recordings where the reaching wrist swaps slot | 54% | 16% |
| recordings with a wrist jump > 60 px | 51% | 27% |
| reaching wrist has the correct left/right label | 86% | 93% |

Hand keypoints are returned on every frame from frame 0 (the dataset annotates only 22% of frames in
the first tenth of the reach). Where the annotation exists: hand-centre error 3-5 px median,
fingertip error 6-8 px. Failure case: a hand outside the image has its keypoints piled on the border.
Speed: 19 frames/s on an RTX 2080.

## Generation 2: streaming pipeline (`before_contact/stream.py`, `before_contact/dev.py`)

Built 2026-11-15, 02:20-03:15. The v1 code is untouched; the new pipeline sits beside it.

What changed
- Person input from the whole-body estimator: both arms and both hands on every frame.
  `scripts/extract_wholebody.py` (runs in `envs/pose`), about 19 frames/s, both cameras.
- A causal model over every frame of the reach with a loss at every frame, instead of one
  prediction from K sampled frames. One forward pass gives the whole accuracy curve.
- Data held in memory and features computed on the GPU: a model trains in about 8 s, a
  cross-validated experiment in 75 s.
- Feature groups: `dyn` (motion relative to each candidate), `rel` (hand-to-candidate offsets),
  `shape` (hand and arm configuration), `abs` (absolute positions), `scene` (layout-only control).
- Two-camera input: the two estimates are triangulated with the dataset calibration; the
  left/right pairing between views and each joint are checked by how well the rays meet.
- Single RGB-D input: keypoints lifted with the camera's depth image (depth downloaded for both cameras).
- Exact ties share credit (an all-zero input used to score "index 0", which is the target 28% of the time).

Development protocol. Ideas are compared by subject-wise cross-validation inside the eight training
subjects (pairs (1,5) (2,6) (3,7) (4,10); 1,436 samples; `test_seen` recordings excluded). The test
subjects are not looked at until a configuration is fixed. "Predictable"/"hard" on the dev set come
from a layout-only model run through the same folds (55% predictable).

Bug found and fixed. First results were implausible (85% at 10% of the reach). A causality check
showed a feature read the hand's final position before the hand had first been seen. Fixed, and
`tests/test_pipeline.py::test_stream_features_and_model_are_causal` now checks that changing later
frames cannot change earlier features or predictions.

### Upper bound with the dataset hand keypoints (dev CV, 1 seed)

| input, features | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|
| layout only | predictable | 97.5 | 96.5 | 95.6 | 95.0 | 94.5 | 94.2 | 94.0 | 93.4 | 93.4 |
| layout only | hard | 4.0 | 4.8 | 4.9 | 5.4 | 5.9 | 5.9 | 6.3 | 6.8 | 6.8 |
| 2D hand, dyn+rel+shape | predictable | 35.5 | 40.6 | 46.1 | 55.7 | 68.9 | 82.6 | 92.1 | 95.3 | 97.1 |
| 2D hand, dyn+rel+shape | hard | 28.9 | 30.8 | 36.7 | 43.3 | 54.9 | 68.3 | 80.3 | 89.0 | 93.7 |
| 2D hand, + abs | predictable | 41.1 | 46.6 | 53.0 | 64.5 | 76.0 | 87.0 | 93.2 | 95.6 | 97.5 |
| 2D hand, + abs | hard | 29.7 | 31.9 | 35.9 | 42.2 | 53.6 | 68.9 | 79.2 | 88.0 | 93.1 |
| 2D hand, dyn only | predictable | 31.0 | 35.3 | 37.1 | 43.0 | 51.4 | 66.5 | 81.8 | 92.0 | 95.6 |
| 2D hand, dyn only | hard | 28.4 | 29.3 | 32.1 | 39.2 | 52.0 | 65.7 | 77.7 | 87.4 | 93.5 |
| 3D hand, dyn+rel+shape | predictable | 34.3 | 39.4 | 44.7 | 57.1 | 72.0 | 88.6 | 95.3 | 98.6 | 99.2 |
| 3D hand, dyn+rel+shape | hard | 32.6 | 37.1 | 45.1 | 52.7 | 67.8 | 82.3 | 91.7 | 96.6 | 98.6 |

- Absolute positions add accuracy only on predictable samples: they are a pure layout channel.
- Without them the streaming model is already above v1 on hard samples (v1 hand: 54 at 50%, 66 at 60%).
- Depth is worth about 13 points at half-reach on hard samples.

### Removing the layout bias (2D dataset hand, dyn+rel+shape, dev CV, 1 seed)

| training | samples | 30% | 40% | 50% | 60% | 70% | 80% |
|---|---|---|---|---|---|---|---|
| reference | predictable | 46.1 | 55.7 | 68.9 | 82.6 | 92.1 | 95.3 |
| reference | hard | 36.7 | 43.3 | 54.9 | 68.3 | 80.3 | 89.0 |
| no offsets (dyn+shape) | predictable | 37.2 | 44.0 | 54.9 | 64.0 | 80.0 | 90.4 |
| no offsets (dyn+shape) | hard | 34.4 | 41.4 | 52.1 | 64.6 | 76.7 | 85.1 |
| synthetic distractors in empty slots | predictable | 44.6 | 55.5 | 67.2 | 80.1 | 90.0 | 95.6 |
| synthetic distractors in empty slots | hard | 35.9 | 45.2 | 56.9 | 71.2 | 83.1 | 90.1 |
| frozen layout model added to the logits in training | predictable | 37.4 | 47.6 | 59.5 | 72.4 | 85.5 | 93.2 |
| frozen layout model added to the logits in training | hard | 37.5 | 46.6 | 58.7 | 71.5 | 83.5 | 90.3 |
| loss weighted by 1 / layout probability of the target | predictable | 39.0 | 49.6 | 61.3 | 73.9 | 86.4 | 93.4 |
| loss weighted by 1 / layout probability of the target | hard | 36.4 | 45.5 | 58.6 | 71.1 | 83.7 | 90.3 |
| synthetic distractors + weights | predictable | 36.3 | 46.9 | 60.9 | 74.3 | 86.0 | 93.9 |
| synthetic distractors + weights | hard | 37.3 | 45.6 | 59.1 | 72.6 | 83.7 | 90.3 |
| scene jitter (rotate/scale/shift) | predictable | 45.0 | 54.6 | 67.7 | 79.3 | 90.2 | 94.5 |
| scene jitter (rotate/scale/shift) | hard | 36.1 | 42.7 | 59.1 | 70.2 | 82.2 | 89.3 |

Conclusion. The bias can be removed while training on every sample. Adding a frozen layout-only
model's log-probabilities to the logits during training (so the motion model is only rewarded for
what layout cannot explain, and is used alone at test time) brings predictable and hard samples to
the same accuracy (59.5 vs 58.7 at half-reach) and raises hard-sample accuracy by 3-4 points.
Inverse-probability weighting does nearly as well. This becomes the default; the predictable/hard
check stays in every table.

### First results with the estimated pose (dev CV, 2 seeds; 04:55)

Extraction finished 04:04 (2,000 recordings, both cameras). Usable keypoints after the border and
confidence checks: wrists 92-94% of frames, hands 92%. Two-camera triangulation keeps 77%.

| input | training | samples | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | no debiasing | predictable | 60.6 | 62.8 | 65.9 | 70.2 | 74.8 | 80.6 | 88.0 | 93.5 | 96.3 |
| one RGB camera | no debiasing | hard | 30.0 | 33.4 | 35.7 | 41.7 | 51.8 | 63.0 | 74.4 | 83.0 | 89.3 |
| one RGB camera | debiased in the loss | predictable | 39.1 | 41.6 | 44.5 | 50.2 | 58.1 | 67.7 | 79.8 | 88.8 | 93.8 |
| one RGB camera | debiased in the loss | hard | 31.3 | 36.0 | 41.8 | 46.8 | 58.8 | 68.8 | 79.2 | 87.1 | 91.5 |
| two RGB cameras | no debiasing | predictable | 52.7 | 55.0 | 54.7 | 62.7 | 70.9 | 82.8 | 93.2 | 98.2 | 99.9 |
| two RGB cameras | no debiasing | hard | 29.9 | 40.2 | 42.8 | 50.9 | 63.7 | 75.3 | 87.0 | 92.3 | 95.5 |
| two RGB cameras | debiased in the loss | predictable | 38.5 | 41.6 | 44.8 | 53.8 | 64.5 | 80.1 | 93.8 | 97.7 | 99.9 |
| two RGB cameras | debiased in the loss | hard | 34.7 | 40.6 | 44.0 | 48.4 | 62.6 | 76.7 | 88.5 | 93.7 | 96.0 |

- With the estimated pose the layout bias is much larger than with the dataset hand (the arms are
  visible from frame 0, so the model can lean on where the body is relative to the objects); the
  debiased training again closes the gap completely and lifts hard samples by 5-7 points mid-reach.
- One RGB camera with estimated pose (58.8 hard at 50%) matches the dataset's 2D hand annotation.
- A second camera adds about 4 points at 50% and 8-9 from 60% on. Early in the reach it adds little.

### Why the early part is hard (diagnostic, dev set)

| reach completed | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| share of the hand's travel done, median (one camera, image plane) | 3 | 9 | 20 | 33 | 48 | 62 | 75 | 88 | 96 |
| straight-line heading rule, 3D, reaching hand known (acc.) | 28 | 30 | 29 | 32 | 37 | 43 | 53 | 64 | 75 |
| nearest-object rule, 3D, reaching hand known (acc.) | 15 | 16 | 17 | 19 | 22 | 29 | 44 | 70 | 93 |

The hand has done only 10% of its travel at a median 21% of the timeline, and 20% at 30%. The
straight line from where the hand started to where it is now does not point at the target (the
hand lifts and arcs), so the learned models are already far above pure geometry. Next: features
that describe the trajectory in a frame pointing from the start position to each candidate, split
into along / lateral / vertical parts using the table normal (`canon` group).

One slow lesson: experiments on the CPU take 25 minutes each against 1-2 on the GPU; a set of them
was stopped and 45 minutes were lost waiting on it after the extraction had finished.

### What limits the early part? (one RGB camera, debiased, hard samples, dev; 05:15-05:35)

Tried, no gain
| change | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|
| reference (dyn+rel+shape) | 36.0 | 41.8 | 46.8 | 58.8 | 68.8 |
| + candidate-centred trajectory features (`canon`) | 34.4 | 40.9 | 47.0 | 57.2 | 68.1 |
| `canon` instead of dyn+rel | 35.2 | 41.4 | 47.4 | 56.6 | 66.6 |
| + object class embedding | 35.9 | 39.9 | 44.2 | 52.8 | 62.4 |
| dropout 0.4 | 35.1 | 40.9 | 46.6 | 56.5 | 69.1 |
| hidden 64 | 36.2 | 39.6 | 44.9 | 55.5 | 67.9 |
| mirror averaging at test time | 36.7 | 41.6 | 47.0 | 58.3 | 68.5 |
(two cameras: `canon` 45.6 / 51.0 / 61.2 at 30/40/50% against 44.0 / 48.4 / 62.6; class embedding -6 to -10.)

Object class hurts everywhere: with 20 classes and about 700 training recordings it memorises
which objects a subject picked. Dropped.

Which hand
| change | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|
| reference | 31.3 | 36.0 | 41.8 | 46.8 | 58.8 |
| oracle: only the reaching arm and hand shown | 38.6 | 40.5 | 44.7 | 47.5 | 57.6 |
| auxiliary loss: predict which hand reaches (0.5) | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 |
Knowing the hand is worth 3-7 points in the first third and nothing later. The auxiliary loss
recovers about half of that for free; kept.

Amount of training data (held-out subjects 1 and 5, hard samples)
| training subjects | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|
| 2 | 40.2 | 45.1 | 52.2 | 62.2 | 72.5 | 79.0 |
| 4 | 43.5 | 52.0 | 58.6 | 67.1 | 76.9 | 84.1 |
| 6 | 47.5 | 57.3 | 61.4 | 73.7 | 81.0 | 85.5 |
Accuracy on the training subjects' own hard samples with 6 subjects: 53 / 57 / 65 / 72 / 81 / 89.
Each two extra subjects add about 5 points mid-reach and the curve has not flattened: the model
is short of data, not of capacity (training accuracy is no higher than held-out accuracy).
Subjects also differ a lot (this fold is 15 points easier than the average fold at 30-50%).

Single RGB-D camera (keypoints lifted with the depth image), debiased, hard:
37.1 / 42.0 / 44.7 / 48.8 / 59.7 / 69.6 / 80.6 / 90.9 / 94.6 at 10..90%. Like RGB early, better late.

Decision. Since data is the limit and people cannot be synthesised, enlarge what can be: the set
of alternatives. `resample` moves a sample's distractors to positions drawn from where targets
sit, every epoch; the reach and its label are untouched. This both multiplies the negatives and
makes position uninformative by construction, with no layout model involved.

### Distractor resampling and time settings (one RGB camera, hard samples, dev, 2 seeds; 05:40-06:00)

| training | predictable 10% | hard 10% | hard 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| reference: layout model in the loss + side loss | 38.4 | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 | 79.2 | 91.4 |
| resample half the samples, layout loss on the rest | 37.9 | 32.9 | 38.4 | 41.3 | 47.1 | 57.3 | 68.4 | 80.5 | 93.4 |
| resample every sample, no layout model at all | 36.1 | 31.7 | 38.1 | 42.0 | 46.5 | 57.0 | 67.8 | 79.6 | 92.9 |
| resample half + synthetic extra candidates | 37.4 | 31.6 | 38.8 | 44.3 | 48.2 | 58.6 | 68.8 | 80.6 | 93.6 |
| resample half, 80 epochs | 42.5 | 34.3 | 39.4 | 42.3 | 47.1 | 57.5 | 68.1 | 79.2 | 92.6 |
| resample half, 80 epochs, hidden 256 | 42.4 | 32.8 | 37.8 | 42.3 | 45.8 | 55.7 | 65.7 | 77.5 | 90.6 |

- Resampling does not add accuracy early (so the "more negatives" hope did not pay off) but gains 1-2 points late.
- Resampling every sample removes the bias as well as the layout-model loss does, with no layout
  model anywhere. This is the cleanest answer to the bias: in training, distractors are drawn from
  the same positions targets occupy, so position cannot identify the target.
- Longer training and a bigger model bring the bias back a little (predictable 42 vs hard 34 at 10%) and do not help.

### Is tracking precision the limit? (06:00-06:27) -- a correction

The dataset hand on recordings where it is annotated from the first frames (19% of recordings)
looked like a ceiling far above everything else:

| input | subset | 10% | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|---|
| dataset hand 3D | all, hard | 30.5 | 37.0 | 42.4 | 52.3 | 68.1 | 83.2 |
| dataset hand 3D | annotated from the start, hard | 56.7 | 71.7 | 78.3 | 85.6 | 92.8 | 96.1 |
| dataset hand 2D | annotated from the start, hard | 42.9 | 46.5 | 54.4 | 68.1 | 81.9 | 89.4 |
| estimated pose, one RGB camera | all, hard | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 |
| estimated pose, one RGB camera | annotated from the start, hard | 39.5 | 47.7 | 53.2 | 62.3 | 75.0 | 84.1 |

First reading (wrong): the estimated keypoints are too jittery. Checks:
- the estimated pose scores about the same as the dataset's 2D hand on that subset up to 30% (53 vs 54),
  so the subset is simply easier (the hand starts over the table, inside the capture volume);
- adding 2 or 4 px of independent jitter to the dataset's 2D hand costs 0-3 points;
- causal exponential smoothing of the estimated keypoints (0.5, 0.3) makes things worse (-4 to -7 mid-reach).
So in the image plane, precision is not the limit. What the subset does show is the value of depth:
metric 3D is worth +24 points at 20-30% there.

### Learned hand refiner (`before_contact/refine.py`)

A causal GRU maps one camera's estimated arm+hand keypoints to the annotated hand (2D and depth,
back-projected with the intrinsics), trained on training subjects where the annotation exists,
applied out-of-fold everywhere. Hand-centre error: 2D 4.3 -> 3.7 px median; 3D 3.8 cm median
(9.7 cm at the 90th percentile); frame-to-frame error unchanged (1.6 px).

| input (one RGB camera) | subset | 10% | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|---|
| estimated 2D | all, hard | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 |
| learned 3D lift | all, hard | 32.9 | 37.6 | 42.0 | 47.0 | 60.0 | 71.1 |
| estimated 2D | annotated from the start, hard | 39.5 | 47.7 | 53.2 | 62.3 | 75.0 | 84.1 |
| learned 3D lift | annotated from the start, hard | 37.8 | 51.1 | 63.9 | 70.0 | 80.0 | 85.0 |

The lift helps by 8-10 points at 30-40% where the hand starts inside the region the annotation
covers, and not at all elsewhere: it cannot extrapolate depth to hand positions it never saw
annotated. Next: combine inputs (2D + lift, + depth image, + second camera).

### Combining inputs (dev, hard samples, 2 seeds each; 06:30-06:40)

Combination = geometric mean of the models' probabilities.

| sensors | input | 10% | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|---|
| one RGB camera | estimated 2D | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 | 79.2 |
| one RGB camera | refined 2D | 32.7 | 38.1 | 43.4 | 48.2 | 59.7 | 70.0 | 78.9 |
| one RGB camera | learned 3D lift | 34.4 | 38.2 | 43.8 | 48.7 | 62.8 | 73.8 | 82.6 |
| one RGB camera | 2D + lift | 35.8 | 39.8 | 47.8 | 51.4 | 61.9 | 73.5 | 83.0 |
| one RGB-D camera | depth lift | 39.5 | 44.1 | 47.8 | 53.4 | 61.9 | 71.8 | 81.2 |
| one RGB-D camera | depth + 2D + learned lift | 38.0 | 41.7 | 48.1 | 54.2 | 64.4 | 76.5 | 86.7 |
| two RGB cameras | triangulated 3D | 33.5 | 39.5 | 44.9 | 48.9 | 62.7 | 77.0 | 88.5 |
| two RGB cameras | both cameras' 2D | 29.4 | 36.0 | 40.4 | 49.5 | 60.2 | 72.8 | 83.0 |
| two RGB cameras | 3D + both 2D | 34.1 | 39.3 | 46.4 | 57.1 | 68.4 | 81.0 | 89.0 |
| ceiling | dataset hand 2D | 28.8 | 30.3 | 37.2 | 45.0 | 57.8 | 71.4 | 82.7 |
| ceiling | dataset hand 3D | 32.5 | 38.1 | 44.9 | 53.6 | 69.2 | 83.5 | 93.6 |

Combining helps by 3-8 points from 30% on. Caveat: averaging the two cameras brings some layout
bias back (predictable 45 vs hard 34 at 10%), because each model's small residual bias is shared
while their motion evidence is not.

### Where the hand starts decides how early a reach can be read (dev, hard samples)

Recordings grouped by when the hand enters the region the dataset annotates (over the table):

| input | group | 10% | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|---|
| one RGB, 2D | in the region from the start (19%) | 39.5 | 47.7 | 53.2 | 62.3 | 75.0 | 84.1 | 90.5 |
| one RGB, 2D | enters by 20-50% (49%) | 35.2 | 38.8 | 43.5 | 50.9 | 61.4 | 73.8 | 84.0 |
| one RGB, 2D | enters after 50% (20%) | 28.1 | 29.5 | 29.5 | 30.9 | 34.4 | 41.3 | 57.3 |
| RGB-D, depth lift | in the region from the start | 48.9 | 58.9 | 66.7 | 69.4 | 79.4 | 87.8 | 92.8 |
| RGB-D, depth lift | enters after 50% | 28.4 | 31.7 | 31.5 | 35.5 | 37.9 | 43.1 | 57.5 |
| two RGB, triangulated | in the region from the start | 47.1 | 53.5 | 67.3 | 71.8 | 81.4 | 92.3 | 96.2 |
| two RGB, triangulated | enters after 50% | 30.0 | 25.0 | 25.5 | 22.7 | 27.1 | 43.3 | 66.2 |
| dataset hand 3D | in the region from the start | 56.7 | 71.7 | 78.3 | 85.6 | 92.8 | 96.1 | 100 |

In a fifth of the recordings every input, including depth, stays at chance until half-way.

### The recording starts before the reach does (06:45)

Motion onset of the reaching hand (last frame before its peak speed at which it is slower than 10%
of the peak) as a share of the recording-to-contact timeline: median 0.03, upper quartile 0.20,
90th percentile 0.31. For the "enters after 50%" group the median is 0.28. So for a quarter of the
recordings the first 20-35% of the official axis is the subject standing still. (The earlier check
that "the arm moves within a frame or two" was made on subject 1 only.)

Scoring the same models with 0% at motion onset (models unchanged, still causal from frame 0):

| sensors | input | axis | 10% | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | 2D + learned lift | recording | 35.8 | 39.8 | 47.8 | 51.4 | 61.9 | 73.5 | 83.0 |
| one RGB camera | 2D + learned lift | onset | 35.6 | 42.3 | 52.5 | 57.7 | 69.6 | 80.6 | 86.7 |
| one RGB-D camera | depth + 2D + learned lift | recording | 38.0 | 41.7 | 48.1 | 54.2 | 64.4 | 76.5 | 86.7 |
| one RGB-D camera | depth + 2D + learned lift | onset | 37.5 | 44.8 | 52.6 | 61.3 | 73.1 | 84.1 | 89.7 |
| two RGB cameras | 3D + both 2D | recording | 34.1 | 39.3 | 46.4 | 57.1 | 68.4 | 81.0 | 89.0 |
| two RGB cameras | 3D + both 2D | onset | 34.3 | 40.4 | 51.6 | 64.6 | 79.7 | 88.2 | 92.9 |

The official axis is kept; the onset axis is reported beside it as an open decision for the team.
Onset uses the dataset handedness and the whole trajectory, which is fine for an evaluation axis
(contact, the other end of the axis, is also only known afterwards) but not for a model input.

## Generation 2 on the test sets (`experiments/final2.py g2`, 06:58; full tables in `notes/results/g2/`)

Configurations fixed on the dev folds: features dyn+rel+shape, symmetric two-sided model, hidden 128,
40 epochs, side-prediction loss 0.5, layout-only model added to the logits in training, 3 seeds.
Unseen subjects (8, 9), hard samples, official axis (0% = first recorded frame):

| sensors | input | n | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| v1 for reference | arm (Keypoint R-CNN) + dataset hand 2D, 8 frames | 203 | 24 | 22 | 27 | 32 | 51 | 59 | 75 | 82 | 83 |
| one RGB camera | estimated 2D keypoints | 214 | 30.1 | 39.7 | 47.0 | 55.0 | 67.8 | 73.4 | 81.8 | 85.5 | 91.4 |
| one RGB camera | learned 3D lift | 214 | 35.0 | 41.3 | 45.0 | 57.0 | 67.4 | 74.3 | 81.8 | 86.1 | 89.1 |
| one RGB camera | 2D + learned lift | 214 | 31.8 | 42.1 | 48.8 | 57.8 | 68.7 | 77.6 | 83.2 | 86.3 | 91.3 |
| one RGB-D camera | depth lift | 214 | 37.7 | 43.6 | 52.2 | 59.8 | 66.0 | 77.1 | 88.6 | 92.2 | 93.8 |
| one RGB-D camera | depth + 2D + learned lift | 214 | 35.4 | 43.5 | 50.3 | 61.5 | 72.0 | 81.5 | 86.0 | 90.8 | 94.5 |
| two RGB cameras | triangulated 3D | 100 | 35.9 | 53.7 | 65.5 | 68.0 | 79.3 | 88.3 | 95.0 | 98.7 | 98.7 |
| two RGB cameras | triangulated 3D + both cameras' 2D | 100 | 34.3 | 50.7 | 62.0 | 73.0 | 81.3 | 92.0 | 95.0 | 98.3 | 100 |
| ceiling | dataset hand 2D | 214 | 37.0 | 40.3 | 47.1 | 54.5 | 67.3 | 78.0 | 86.4 | 93.8 | 95.2 |
| ceiling | dataset hand 3D | 214 | 42.2 | 49.5 | 53.0 | 66.3 | 80.5 | 90.8 | 97.3 | 98.8 | 99.7 |
| target | | | | 35 | 60 | | 80 | ~100 | | | |

- Two RGB cameras meet the 20%, 30% and 50% targets on unseen subjects and reach 92 at 60%
  (100 hard recordings, seed std 1-3 points, so roughly +-5 from sample size).
- One RGB camera with nothing but estimated keypoints is level with the dataset's 2D hand
  annotation and 16-20 points above v1 from 20% to 60%.
- From motion onset the numbers are 1-4 points higher (two cameras: 52 / 63 / 76 / 85 / 93 at 20-60%).

Bias check on the test subjects (one RGB camera, predictable vs hard):

| training | samples | 10% | 20% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|
| no debiasing | predictable | 59.0 | 64.7 | 67.3 | 71.3 | 79.8 |
| no debiasing | hard | 25.5 | 31.5 | 38.3 | 48.3 | 57.5 |
| layout-only model in the loss | predictable | 42.8 | 51.1 | 53.7 | 58.3 | 65.4 |
| layout-only model in the loss | hard | 30.1 | 39.7 | 47.0 | 55.0 | 67.8 |
| loss weighted by 1 / layout probability | predictable | 44.3 | 52.6 | 59.6 | 61.2 | 66.0 |
| loss weighted by 1 / layout probability | hard | 31.2 | 39.1 | 45.6 | 55.0 | 66.0 |
| distractors resampled from target positions | predictable | 39.0 | 46.5 | 51.8 | 57.0 | 66.4 |
| distractors resampled from target positions | hard | 32.4 | 44.9 | 51.1 | 56.7 | 67.3 |

All three remedies add about 10 points on hard samples. On unseen subjects the two that rely on a
layout model leave a gap of 7-13 points in the first 30% (the layout model was fitted to the
training subjects' layouts); resampling the distractors leaves 1-7 and is the best early. The
combined two-camera row also shows a gap at 10-20% (55/60 vs 34/51). Next: train every input with
resampling instead (checked on the dev folds first).

### Frame budget in the streaming model (one RGB camera, dev, hard samples; 07:00-07:10)

The model is shown every s-th frame only and holds its last observation in between. Median reach
is 28 frames, so "by half-reach" the camera has delivered about 14, 7, 3 or 1 frames.

| frames per second | training | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| 30 | at 30 fps | 39.1 | 43.2 | 48.9 | 58.9 | 69.6 | 79.7 | 86.9 | 91.5 |
| 15 | at 30 fps | 39.5 | 42.0 | 47.9 | 52.3 | 59.6 | 67.4 | 77.5 | 84.2 |
| 7.5 | at 30 fps | 33.5 | 36.4 | 39.4 | 40.9 | 46.1 | 53.1 | 65.8 | 72.4 |
| 30 | mixed rates | 37.7 | 42.6 | 45.7 | 54.2 | 66.1 | 79.1 | 86.7 | 90.1 |
| 15 | mixed rates | 36.6 | 39.6 | 45.4 | 52.1 | 62.0 | 74.9 | 85.9 | 89.1 |
| 7.5 | mixed rates | 34.1 | 40.5 | 43.8 | 49.0 | 57.3 | 68.6 | 80.4 | 86.7 |
| 3.75 | mixed rates | 31.6 | 33.7 | 38.8 | 42.1 | 49.8 | 59.1 | 68.9 | 76.4 |
| 1.9 | mixed rates | 31.6 | 32.1 | 31.6 | 32.1 | 37.5 | 44.7 | 50.8 | 55.7 |

Unlike v1 (where 1 and 16 frames were within a few points), the streaming model does use the
frames: a model trained for mixed rates loses about 2 points at 15 fps and 5-9 at 7.5 fps
mid-reach, and one frame every quarter second halves the lead over chance. A model trained only
at 30 fps breaks down quickly when given fewer frames, so the rate has to be varied in training.
Training for mixed rates costs 3-5 points at the full rate.

### Bias removal without a layout model, for every input (dev, hard samples, 2 seeds; 07:10-07:22)

| input | training | 20% | 30% | 40% | 50% | 60% | 70% | predictable at 10% / hard at 10% |
|---|---|---|---|---|---|---|---|---|
| two cameras, triangulated | layout model in the loss | 39.5 | 44.9 | 48.9 | 62.7 | 77.0 | 88.5 | 39.0 / 33.5 |
| two cameras, triangulated | resampled distractors | 40.6 | 44.2 | 49.1 | 59.6 | 71.4 | 81.0 | 40.4 / 36.5 |
| learned lift | layout model in the loss | 37.6 | 42.0 | 47.0 | 60.0 | 71.1 | 81.7 | 38.7 / 32.9 |
| learned lift | resampled distractors | 34.5 | 41.1 | 46.0 | 56.7 | 69.0 | 77.9 | 42.1 / 31.6 |
| depth lift | layout model in the loss | 43.9 | 46.0 | 50.8 | 61.2 | 70.0 | 80.3 | 38.0 / 39.8 |
| depth lift | resampled distractors | 41.5 | 44.8 | 48.9 | 57.4 | 69.2 | 79.6 | 40.6 / 36.5 |
| one RGB, 2D | layout model in the loss | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 | 79.2 | 38.4 / 34.6 |
| one RGB, 2D | resampled distractors | 38.1 | 42.0 | 46.5 | 57.0 | 67.8 | 79.6 | 36.1 / 31.7 |

On the dev folds the layout-model loss is equal or better for every input, clearly so for the 3D
inputs from mid-reach (the pool of target positions mixes coordinate frames of different
calibration sessions, so resampled distractors are sometimes implausible in 3D). Adding synthetic
extra candidates changes nothing. Decision: keep the layout-model loss as the default, as the dev
folds say; report resampling next to it. (On the test subjects resampling was the better of the
two early in the reach for the one-camera 2D model; that observation is not used to choose.)

### Single-camera lifter with two-camera targets (07:25) -- no gain

The lifter was retrained with the two-camera triangulation as extra 3D targets on every frame both
cameras see the hand (both hands, including the frames the dataset does not annotate). Out-of-fold
3D error is unchanged (3.9 cm median) and so is the downstream accuracy (hard: 37.6 / 41.8 / 47.9 /
59.8 / 71.1 at 20-60%, against 37.6 / 42.0 / 47.0 / 60.0 / 71.1). One camera's keypoints do not
carry enough to recover depth to the accuracy two cameras give. Kept the first lifter.

### One-camera student imitating the two-camera model (07:30-07:45)

Teacher = triangulated 3D + both cameras' 2D, out-of-fold on the training subjects, per frame.
The student sees one camera; its loss mixes the label loss (with the layout term) and imitation of
the teacher's distribution. Mirroring is off for the student to keep candidates aligned.

| one RGB camera, 2D (dev, 2 seeds) | samples | 10% | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|---|
| reference | predictable | 38.4 | 41.2 | 44.1 | 49.8 | 58.5 | 68.9 |
| reference | hard | 34.6 | 39.1 | 43.1 | 48.8 | 58.5 | 69.2 |
| control: no mirroring, no teacher | predictable | 35.6 | 40.9 | 42.3 | 48.2 | 57.2 | 66.0 |
| control: no mirroring, no teacher | hard | 40.3 | 44.4 | 45.8 | 49.4 | 56.0 | 66.4 |
| control: labels softened to uniform early, no teacher | predictable | 36.5 | 44.1 | 46.1 | 51.6 | 61.2 | 68.8 |
| control: labels softened to uniform early, no teacher | hard | 40.7 | 42.8 | 43.4 | 47.9 | 55.6 | 67.0 |
| student, imitation weight 0.5 | predictable | 36.5 | 45.1 | 47.0 | 52.7 | 64.4 | 74.1 |
| student, imitation weight 0.5 | hard | 42.2 | 46.6 | 49.5 | 51.9 | 60.0 | 69.9 |
| student, imitation weight 0.8 | predictable | 39.9 | 47.5 | 51.6 | 56.9 | 68.0 | 76.5 |
| student, imitation weight 0.8 | hard | 40.8 | 45.1 | 49.5 | 53.5 | 59.0 | 70.8 |

Reading this needs care. Without mirroring, hard samples go up 5 points early while predictable
ones go down: the model over-corrects and bets against the usual layout. That is a shift between
the groups, not information, so hard-sample accuracy alone can be flattered. Judged on the mean
of the two groups: reference 40.2 / 43.6 / 49.3 / 58.5 at 20-50%, no-mirror control 42.7 / 44.1 /
48.8 / 56.6, softened labels 43.5 / 44.8 / 49.8 / 58.4, student (0.8) 46.3 / 50.6 / 55.2 / 63.5.
So the teacher's knowledge is worth 4-6 points for the one-camera model, beyond softening.

Caveat on the dev number: the teacher's out-of-fold predictions for a training subject come from
models that saw the student's held-out subjects. The test subjects are untouched by any of it, so
the test evaluation (generation 3) is the clean check.

For the two-camera model itself imitation gives +2-4 on the mean but widens the predictable/hard
gap (it inherits the combination's residual bias); not adopted there.

Rule adopted from here on: a change counts as an improvement only if predictable and hard both
hold or rise, or their mean rises; hard alone is not enough.

## Generation 3 on the test sets (07:43) -- imitation rejected

Unseen subjects, one RGB camera, official axis:

| input | samples | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|
| 2D (generation 2) | hard | 39.7 | 47.0 | 55.0 | 67.8 | 73.4 | 81.8 |
| 2D (generation 2) | all | 44.4 | 49.8 | 56.4 | 66.8 | 74.5 | 82.0 |
| 2D imitating the two-camera model | hard | 37.5 | 41.4 | 50.5 | 59.5 | 67.3 | 74.8 |
| 2D imitating the two-camera model | all | 42.7 | 47.0 | 53.7 | 62.0 | 70.5 | 78.7 |
| 2D + lift (generation 2) | hard | 42.1 | 48.8 | 57.8 | 68.7 | 77.6 | 83.2 |
| 2D + lift, both imitating | hard | 40.0 | 44.7 | 52.6 | 65.4 | 70.9 | 78.2 |

On subjects nothing has seen, imitation is 2-8 points worse. The dev gain was the leak flagged
above (the teacher's out-of-fold predictions carried information about the student's held-out
subjects), not a real effect. Generation 2 stays the result. `notes/results/g3/` is kept as the
record of this negative result; `experiments/final2.py` is back to the generation-2 configuration.

Lesson for the protocol: anything that passes one model's out-of-fold outputs to another model
needs nested folds to be judged on the dev set; otherwise only the test subjects can judge it.

### Sturdier depth lifting for the RGB-D row (dev, 2 seeds; 07:50)

Reading the nearer quartile of the depth window (a keypoint on the hand's edge otherwise picks up
the table behind it) and pulling outlier joints to the hand's median depth:

| depth lift | 3D hand-centre error, median / 90th pct | samples | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|
| median of window | 3.8 cm / 15.2 cm | predictable | 46.4 | 52.6 | 60.8 | 74.0 | 84.8 |
| median of window | | hard | 46.0 | 50.8 | 61.2 | 70.0 | 80.3 |
| nearer quartile + hand consistency | 1.7 cm / 16.8 cm | predictable | 45.6 | 55.2 | 63.6 | 76.0 | 85.9 |
| nearer quartile + hand consistency | | hard | 48.4 | 52.7 | 62.1 | 72.7 | 85.0 |

Median error more than halves; accuracy is up 1-3 points on both groups from 40%. Adopted for the
RGB-D rows. The long tail (10% of frames off by more than 15 cm) is untouched and is the next thing
to fix for this sensor.

### Time augmentation (dev, 2 seeds; 08:05) -- small, not adopted

Replaying reaches 0.78-1.28x faster/slower and starting them up to 6 frames late, mean of
predictable and hard:

| input | training | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|
| one RGB, 2D | reference | 40.2 | 43.6 | 49.3 | 58.5 | 69.0 |
| one RGB, 2D | time warp + late start, 60 epochs | 41.6 | 45.7 | 51.1 | 61.0 | 70.7 |
| two cameras, 3D | reference | 41.3 | 46.4 | 50.9 | 63.6 | 80.0 |
| two cameras, 3D | time warp + late start, 60 epochs | 42.2 | 45.9 | 52.2 | 65.1 | 80.7 |

About +1 to +2, the size of the seed noise. Not adopted: a change has to clear the noise on the
dev folds before it goes into the final configuration. The code stays (`time_warp`, `start_crop`).

Generation 4 = generation 2 with the sturdier depth lifting in the RGB-D rows; everything else identical.

## Generation 4 on the test sets (08:07; `notes/results/g4/`) -- current result

Identical to generation 2 except the RGB-D rows (sturdier depth lifting). Unseen subjects, hard, official axis:

| sensors | input | 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|
| one RGB-D camera | depth lift (generation 2) | 43.6 | 52.2 | 59.8 | 66.0 | 77.1 | 88.6 | 93.8 |
| one RGB-D camera | depth lift (generation 4) | 43.0 | 49.5 | 62.6 | 72.1 | 79.3 | 90.2 | 96.6 |
| one RGB-D camera | depth + 2D + learned lift (generation 4) | 42.2 | 49.1 | 62.1 | 73.8 | 80.5 | 90.2 | 94.9 |

### Frame budget on the test subjects (`notes/results/g4/frame_rate.md`), hard samples

| input | frames per second | 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|
| one RGB camera, 2D (mixed-rate training) | 30 | 44.1 | 48.0 | 57.0 | 68.2 | 74.5 | 80.2 | 91.4 |
| | 15 | 39.1 | 47.2 | 52.6 | 62.3 | 70.2 | 78.8 | 88.2 |
| | 7.5 | 29.1 | 35.2 | 44.4 | 55.5 | 59.3 | 70.4 | 82.9 |
| | 3.75 | 29.5 | 31.9 | 33.2 | 36.8 | 42.7 | 52.8 | 68.8 |
| | 1.9 | 29.7 | 29.2 | 29.4 | 31.0 | 36.8 | 40.5 | 49.4 |
| two RGB cameras, triangulated (mixed-rate training) | 30 | 52.0 | 58.5 | 67.7 | 74.3 | 83.7 | 94.0 | 98.7 |
| | 15 | 48.2 | 52.7 | 62.7 | 70.0 | 80.3 | 87.3 | 98.3 |
| | 7.5 | 37.5 | 44.6 | 57.8 | 64.6 | 73.7 | 86.3 | 97.7 |
| | 3.75 | 34.2 | 32.2 | 38.3 | 46.5 | 56.9 | 70.3 | 84.7 |

Halving the frame rate costs 4-6 points mid-reach; a quarter of the rate costs 10-15; below
4 frames/s the model is near chance until late. A model trained only at 30 fps falls apart at
lower rates (one camera at 15 fps: 43.8 at 40% against 52.6).

### Two-camera triangulation: accuracy, coverage, and a slot tracker (08:10-08:20) -- tracker not adopted

Triangulated hand centre against the annotation: 0.8 cm median, 2.5 cm at the 90th percentile
(wrist 1.4 / 3.6 cm). The two cameras' object centres agree to 1.2 cm median.

Coverage of the reaching hand, by reach completion:

| share of frames (%) | 0-20% | 20-40% | 40-60% | 60-80% | 80-100% |
|---|---|---|---|---|---|
| camera A sees the hand | 94 | 94 | 96 | 94 | 97 |
| camera B sees the hand | 91 | 93 | 95 | 95 | 97 |
| both see it | 87 | 90 | 91 | 89 | 94 |
| triangulated in the reaching side's slot | 77 | 81 | 86 | 86 | 94 |
| triangulated in either slot | 86 | 89 | 94 | 96 | 98 |

So early on about 9% of frames hold the reaching hand in the other slot, and 7% are lost because
the two rays do not meet within 4 cm. A causal tracker that swaps the slots to keep each hand
continuous (`stream.stabilise_slots`) was tested for the 3D and 2D inputs (dev, 3 seeds, mean of
predictable and hard at 30 / 40 / 50 / 60%): two cameras 46.2 / 50.9 / 63.9 / 80.2 without,
44.4 / 49.8 / 62.5 / 79.6 with; one camera 43.4 / 49.4 / 58.4 / 68.3 without, 44.4 / 48.6 / 57.2 /
66.8 with. No gain; the two-sided model evidently copes with the flips already. Not adopted.

### Learning curve over all four dev folds (08:25)

Mean of predictable and hard, held-out subjects, against the number of training subjects:

| input | training subjects | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|
| one RGB camera, 2D | 2 | 37.0 | 38.5 | 42.0 | 48.7 | 59.3 | 71.7 |
| one RGB camera, 2D | 4 | 37.6 | 39.8 | 44.7 | 53.4 | 63.9 | 77.0 |
| one RGB camera, 2D | 6 | 40.2 | 43.6 | 49.3 | 58.6 | 69.1 | 80.1 |
| two RGB cameras, 3D | 2 | 32.5 | 37.8 | 47.2 | 60.6 | 76.3 | 87.2 |
| two RGB cameras, 3D | 4 | 39.2 | 43.7 | 51.5 | 62.6 | 78.2 | 89.3 |
| two RGB cameras, 3D | 6 | 41.0 | 46.2 | 50.9 | 63.6 | 80.0 | 90.8 |

The one-camera model gains about 5 points per two extra subjects at 40-60% and has not levelled
off; it would keep improving with more people. The two-camera model depends much less on the
amount of data mid-reach (3D geometry generalises across people) but still gains early.

### Stacked augmentation with longer training (dev, 2 seeds; 08:40-08:55) -- adopted for the one-camera inputs

Mean of predictable and hard:

| input | training | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|---|
| one RGB, 2D | reference (40 epochs) | 40.2 | 43.6 | 49.3 | 58.5 | 69.0 | 80.0 |
| one RGB, 2D | scene jitter 0.08 | 40.2 | 43.9 | 50.3 | 58.9 | 69.2 | 80.8 |
| one RGB, 2D | scene jitter 0.2 | 39.2 | 42.8 | 48.6 | 58.7 | 69.0 | 81.2 |
| one RGB, 2D | scene jitter 0.2, 80 epochs | 42.8 | 45.9 | 51.2 | 60.0 | 69.6 | 79.8 |
| one RGB, 2D | jitter 0.2 + time warp + late start, 80 epochs | 41.8 | 46.7 | 53.0 | 61.7 | 72.0 | 81.5 |
| one RGB, 2D | the same, 120 epochs | 42.9 | 48.4 | 52.0 | 61.4 | 71.0 | 80.3 |
| learned lift | reference | 40.4 | 45.0 | 50.7 | 62.5 | 74.3 | 84.5 |
| learned lift | time warp + late start, 80 epochs | 42.0 | 46.9 | 53.1 | 64.6 | 75.5 | 85.1 |
| depth lift (sturdier) | reference | 41.3 | 47.0 | 54.0 | 62.9 | 74.4 | 85.5 |
| depth lift (sturdier) | time warp + late start, 80 epochs | 43.2 | 48.0 | 55.0 | 62.9 | 74.9 | 85.3 |
| two cameras, 3D | reference | 41.1 | 46.2 | 50.9 | 63.9 | 80.2 | 91.5 |
| two cameras, 3D | time warp + late start, 80 epochs | 40.9 | 45.3 | 52.5 | 65.6 | 79.8 | 91.5 |

Each augmentation alone does little; together with twice the training they give the one-camera
2D model about +3 on both groups from 30% to 60%, and the learned lift about +2. That clears the
noise, in line with the model being short of data. For the depth lift and the two-camera input the
change is within noise, so they stay as they were. Generation 5 = generation 4 with this change in
the two one-camera inputs (and therefore in every combination that uses them).

## Generation 5 on the test sets (09:00; `notes/results/g5/`) -- current result

Generation 4 plus the augmentation stack in the two one-camera inputs. Unseen subjects, official axis:

| sensors | input | samples | 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|---|
| one RGB camera | 2D, generation 4 | hard | 39.7 | 47.0 | 55.0 | 67.8 | 73.4 | 81.8 | 91.4 |
| one RGB camera | 2D, generation 5 | hard | 42.4 | 47.2 | 59.8 | 65.6 | 74.3 | 80.4 | 90.8 |
| one RGB camera | 2D, generation 4 | all | 44.4 | 49.8 | 56.4 | 66.8 | 74.5 | 82.0 | 91.3 |
| one RGB camera | 2D, generation 5 | all | 45.0 | 50.3 | 59.1 | 65.6 | 75.6 | | |
| one RGB camera | 2D + lift, generation 4 | hard | 42.1 | 48.8 | 57.8 | 68.7 | 77.6 | 83.2 | 91.3 |
| one RGB camera | 2D + lift, generation 5 | hard | 44.4 | 48.3 | 62.1 | 70.1 | 79.3 | 82.7 | 91.6 |
| one RGB camera | 2D + lift, generation 4 | all | 48.5 | 51.5 | 58.5 | 68.7 | 78.3 | | |
| one RGB camera | 2D + lift, generation 5 | all | 49.1 | 52.7 | 62.6 | 70.2 | 79.5 | | |
| two RGB cameras | 3D + both 2D, generation 4 | hard | 50.7 | 62.0 | 73.0 | 81.3 | 92.0 | 95.0 | 100 |
| two RGB cameras | 3D + both 2D, generation 5 | hard | 49.0 | 63.0 | 72.7 | 82.3 | 90.7 | 94.3 | 99.3 |

A gain of 1-4 points for the one-camera combination, as the dev folds predicted; the two-camera
row is unchanged within noise.

### More members in the one-camera combination (dev, 2 seeds; 09:05-09:20) -- no gain

All with the generation-5 augmentation. Mean of predictable and hard:

| combination | 20% | 30% | 40% | 50% | 60% | 70% |
|---|---|---|---|---|---|---|
| 2D (layout loss) | 43.0 | 47.3 | 54.2 | 63.1 | 72.8 | 81.6 |
| 2D (resampled distractors) | 40.2 | 44.5 | 50.1 | 59.6 | 71.7 | 83.0 |
| 2D (weights) | 44.6 | 49.2 | 54.7 | 62.5 | 73.5 | 82.7 |
| 2D + lift (generation 5) | 44.2 | 49.3 | 55.5 | 66.4 | 78.5 | 86.6 |
| 2D layout loss + 2D resampled + lift | 43.8 | 49.8 | 55.8 | 65.4 | 78.9 | 86.9 |
| 2D layout loss + resampled + weights + lift | 44.8 | 50.6 | 56.0 | 65.5 | 78.1 | 85.8 |
| 2D loss + 2D resampled + lift loss + lift resampled | 44.7 | 50.1 | 55.8 | 66.7 | 78.3 | 86.4 |

Adding models that differ only in how the bias was removed changes nothing (within half a point):
they make the same mistakes. Generation 5 stands.

## Where things stand (09:25)

Current result: generation 5 (`notes/results/g5/`, README table). Tests: 12 passing. Branch
`dev/pose-and-debias` pushed; `main` untouched.

What moved the numbers, in order of size
1. Estimated whole-body pose + a causal model with a loss at every frame (v1 -> streaming).
2. Removing the layout shortcut in training (+10 on hard samples).
3. A second camera, triangulated (+12-17 at 20-40% over one camera).
4. Combining inputs (+3-8).
5. Sturdier depth lifting (RGB-D row), stacked augmentation with longer training (one-camera rows): +1-4 each.

What did not help: object class, candidate-centred features, smoothing, test-time mirroring, bigger
or longer-trained models on their own, distractor resampling as extra data, the lifter trained on
triangulation targets, imitation of the two-camera model, a slot tracker, more combination members.

Open questions for the team
- Which progress axis to headline (first recorded frame, or motion onset).
- Which bias remedy to headline (layout model in the loss, or resampled distractors).
- Which sensor set-up is the main result.

Ideas not yet tried
- Virtual camera views: project the triangulated 3D tracks into new viewpoints to enlarge the
  one-camera training set (needs a way to keep the layout bias out of the synthetic views).
- Nested folds so that model-to-model transfer can be judged on the dev set.
- Fixing the long tail of the depth lift (10% of frames off by more than 15 cm).
- A detector for the objects instead of dataset positions (the last ablation on the list).


## Decisions after the overnight run (15 Nov, midday)

- Headline axis: reach completion from **motion onset** (0% = the reaching hand starts to move).
  The recording axis is kept in the tables for comparison with v1. Predictions before onset are
  reported separately, against time relative to onset.
- Headline bias remedy: **resampled distractors** (no layout model). The layout model in the loss
  is reported next to it for every input.
- Main results: **one RGB-D camera** and **two RGB cameras**; one RGB camera reported with them.
- Models frozen at generation 5 apart from the bias remedy; final numbers with 5 seeds and
  intervals over recordings.

### Resampling pool restricted to the sample's coordinate frame (dev, 2 seeds; `experiments/g25_resample_frames.py`) -- adopted

The first resampling study (07:10) drew distractor positions from the targets of all training
samples, and noted that for 3D inputs this mixes coordinate frames (two cameras; one world frame per
calibration session), which was the reason resampling trailed the layout-model loss there. With
resampling now the headline remedy this was fixed: the pool is restricted to targets of the same
camera ("camera") or the same camera and subject ("session", one calibration session).

Hard / predictable samples, recording axis, 10 / 20 / 30 / 40 / 50 / 60%:

| input | pool | hard | predictable |
|---|---|---|---|
| depth lift | all | 36.4 41.1 45.7 50.6 59.3 70.7 | 38.8 43.3 48.3 54.9 64.1 76.1 |
| depth lift | camera | 38.4 42.4 46.8 52.3 62.5 73.8 | 38.6 41.9 48.0 56.2 65.1 77.5 |
| depth lift | session | 38.1 41.1 46.3 51.1 62.0 73.5 | 39.6 42.9 47.9 55.5 64.8 78.6 |
| two cameras, triangulated | all | 36.5 40.6 44.2 49.1 59.6 71.4 | 40.4 43.6 46.1 53.4 66.2 82.3 |
| two cameras, triangulated | session | 33.9 39.8 42.8 51.3 63.3 75.2 | 44.8 47.1 50.3 57.5 68.1 83.0 |
| learned lift | all (07:10 study) | 31.6 34.5 41.1 46.0 56.7 69.0 | 42.1 at 10% |
| learned lift | camera | 32.1 35.3 42.4 46.3 57.8 69.7 | 41.3 44.9 48.0 53.6 65.0 77.1 |
| learned lift | session | 32.4 37.4 42.5 47.1 58.0 71.0 | 42.7 45.0 47.4 53.2 63.8 77.0 |
| one RGB, 2D | all | 31.7 38.1 42.0 46.5 57.0 67.8 | 36.1 39.2 41.2 48.5 58.0 68.2 |
| one RGB, 2D | camera | 31.9 36.8 42.0 46.3 56.5 68.8 | 39.6 41.2 44.2 48.8 57.0 69.5 |
| one RGB, 2D | session | 31.3 36.2 43.4 48.2 59.0 69.2 | 40.1 43.0 45.8 49.6 59.0 69.4 |

By the standing rule (mean of predictable and hard must rise) the session pool is equal or better
for every input, most clearly from 40% of the recording on for the 3D inputs (+2 to +5 on hard
samples). One caution, kept in view for the test sets: in the first 20% the gain is on predictable
samples and hard samples are flat or slightly lower for the two-camera and 2D inputs, so early in
the reach the two groups are further apart than with the mixed pool. Adopted: pool = session.

### Final run (`experiments/final3.py final session`)

Every input x every bias remedy (none, inverse-layout weights, layout model in the loss, resampled
distractors), 5 seeds, both test sets, both axes, 95% intervals from resampling recordings.
Per-frame probabilities are saved so tables and figures are rebuilt without training
(`experiments/make_tables.py`, `experiments/figures.py`, `experiments/qualitative.py`).
Results: `docs/final_results.md`.

### Final results (15 Nov, 14:40) -- `docs/final_results.md`

Unseen subjects, hard samples, onset axis, resampled distractors (pool: session), 5 seeds,
10 / 20 / 30 / 40 / 50 / 60 / 70 / 80 / 90% of the reach:

| row | accuracy |
|---|---|
| one RGB camera, 2D | 40.2 49.9 56.6 64.8 71.5 78.1 83.1 86.6 89.7 |
| one RGB camera, 2D + learned lift | 40.0 44.4 52.1 62.9 73.8 82.2 85.8 87.8 90.2 |
| one RGB-D camera, depth lift | 35.1 43.7 51.5 61.3 72.8 79.6 89.8 92.1 96.2 |
| one RGB-D camera, depth + 2D + lift | 40.1 47.0 54.2 64.6 76.8 85.0 89.5 91.5 94.0 |
| two RGB cameras, triangulated | 34.8 48.4 59.2 68.6 84.0 87.4 95.0 98.4 98.2 |
| two RGB cameras, triangulated + both 2D | 38.0 54.6 63.6 70.6 84.0 89.2 94.4 98.2 98.8 |
| ceiling, dataset 2D hand | 38.6 43.8 51.1 60.4 71.2 79.2 90.2 93.8 94.6 |
| ceiling, dataset 3D hand | 41.9 51.8 57.4 72.0 84.8 93.9 97.8 97.9 98.4 |

95% intervals over recordings: about +-7 points (one camera, 214 hard samples), +-9 (two cameras,
100 hard recordings). Against the targets (35 / 60 / 80 / 100 at 20 / 30 / 50 / 60%): two cameras
55 / 64 / 84 / 89; one RGB-D camera 47 / 54 / 77 / 85; one RGB camera 44 / 52 / 74 / 82.

Bias (predictable minus hard, mean over 10-60%), no remedy / weights / layout model in the loss /
resampled: 2D +20.8 / +9.4 / +4.4 / -2.9; learned lift +17.4 / +9.3 / +9.5 / +6.9; depth lift
+10.7 / +2.3 / +1.7 / +2.1; triangulated +6.0 / -5.3 / -4.8 / -3.9. Resampling and the layout model
in the loss are not reliably different on the combined rows (paired intervals in the results file).
What remains with resampling is early: at 10% of the reach the 3D inputs score about 50% on
predictable and 35-40% on hard samples, as the caution in the pool study anticipated.

Onset against recording axis: 1-3 points apart for every row. Three quarters of the recordings
start with the hand already moving (median onset at 0% of the recording, upper quartile 17%).

Frame rate (hard, mixed-rate model): 15 frames/s costs 4-8 points mid-reach, 7.5 frames/s 10-18.
3D error of the hand centre, median / 90th percentile: learned lift 3.5 / 8.2 cm, depth lift
1.5 / 15.6 cm, triangulation 0.9 / 2.0 cm.

Before motion onset: at the onset frame 35-36% on all samples (chance 26, layout-only 41). In the
0.2 s before onset 45-50%, on 30-100 samples (only recordings with a still period): not enough to
claim a pre-motion cue.

### Redrawing rejected distractor positions (dev, 2 seeds; `experiments/g26_resample_redraw.py`) -- not adopted

Looking for the source of the early residual gap: a resampled position within 10 cm of the target
is rejected so the label stays unambiguous, and the distractor then stays where it was recorded.
Targets of one session lie close together (median 14 cm apart in 3D), so 29% of the distractors of
the 3D inputs (13% in 2D) were left at their recorded positions. Variant: redraw up to 6 times,
rejection radius 10 cm or 6 cm.

Predictable / hard, recording axis, 10 / 20 / 30 / 40 / 50%:

| input | variant | predictable | hard |
|---|---|---|---|
| depth lift | no redraw (adopted) | 39.6 42.9 47.9 55.5 64.8 | 38.1 41.1 46.3 51.1 62.0 |
| depth lift | redraw, 10 cm | 32.4 37.6 41.8 50.0 61.0 | 38.8 43.6 47.3 52.6 63.2 |
| depth lift | redraw, 6 cm | 29.7 35.0 40.8 47.5 58.5 | 38.8 41.5 46.5 52.7 63.1 |
| triangulated | no redraw (adopted) | 44.8 47.1 50.3 57.5 68.1 | 33.9 39.8 42.8 51.3 63.3 |
| triangulated | redraw, 10 cm | 29.3 35.1 41.0 50.2 64.5 | 35.0 40.4 43.8 52.4 64.6 |
| triangulated | redraw, 6 cm | 24.9 29.2 36.3 44.9 60.9 | 36.0 41.9 43.9 50.9 67.1 |
| learned lift | no redraw (adopted) | 42.7 45.0 47.4 53.2 63.8 | 32.4 37.4 42.5 47.1 58.0 |
| learned lift | redraw, 10 cm | 31.6 33.6 38.5 46.0 59.3 | 30.2 35.1 41.4 46.6 58.3 |
| learned lift | redraw, 6 cm | 25.6 29.0 34.5 42.6 57.8 | 31.9 35.4 41.1 46.4 58.8 |
| one RGB, 2D | no redraw (adopted) | 40.1 43.0 45.8 49.6 59.0 | 31.3 36.2 43.4 48.2 59.0 |
| one RGB, 2D | redraw, 10 cm | 31.1 36.0 37.7 42.1 53.4 | 33.0 38.5 44.1 48.6 59.0 |
| one RGB, 2D | redraw, 6 cm | 29.9 34.1 36.6 40.6 52.8 | 31.2 37.4 43.8 47.4 58.0 |

Reading. Hard-sample accuracy is the same with and without redrawing (within 1-2 points
everywhere), so the headline numbers do not depend on this choice. What changes is predictable
accuracy: redrawing removes the early advantage of predictable samples and, for most inputs, turns
it into a deficit of 2 to 13 points (larger with the smaller radius). The standing rule (mean of
the two groups must not fall) rejects it, and the final run keeps the adopted setting. It also
shows the two ends of a dial: leaving some distractors in place keeps a small pro-layout
advantage early, redrawing all of them gives a small anti-layout one. A setting in between (redraw
with some probability) is the obvious next step if the team wants the early gap closer to zero; it
would have to be chosen on the development folds.

### Headline remedy changed to the layout model in the loss (15 Nov, evening)

Decision by the team lead: the main tables and figures use the *layout model in the loss*, with
resampled distractors reported beside it. Reason: the aim is a model that can be applied to scenes
without DexYCB's layout habits; this remedy discounts exactly what a layout-only model can predict
and leaves the recorded scenes unchanged. The evidence to show is the same model scored on
predictable, hard and all samples.

No retraining was needed: the final run had trained every input with every remedy and five seeds.
`evalkit.HEADLINE` now selects the remedy for tables, figures and examples; the frame-rate study
was rerun with it.

What the per-group comparison shows for the final rows (unseen subjects, onset axis, predictable
minus hard, points, 95% interval over recordings):

| row | 10% | 20% | 30% | 40% | 50% | 60% |
|---|---|---|---|---|---|---|
| one RGB camera (2D + lift) | +16 [+5, +26] | +11 [+1, +23] | +11 [-1, +22] | +3 [-7, +14] | +1 [-9, +10] | +3 [-5, +11] |
| one RGB-D camera (combined) | +21 [+10, +31] | +12 [+1, +23] | +8 [-3, +20] | 0 [-11, +11] | -2 [-12, +8] | -1 [-8, +7] |
| two RGB cameras (tri + 2D) | +14 [0, +27] | +7 [-7, +21] | +3 [-10, +16] | -5 [-17, +7] | -9 [-19, +1] | -2 [-10, +5] |
| no remedy, 2D input | +34 | +26 | +21 | +17 | +13 | +13 |

Reading. From 30-40% of the reach the gap is not distinguishable from zero. In the first 10-20% a
gap remains, about half of the no-remedy gap. It cannot be told from these data whether that is
learned layout or samples that are easy for both reasons (target nearest the resting hand). The
single 3D inputs overshoot mid-reach (triangulated: -14 [-25, -3] at 50%). Wording to use: reduced
at the start, not detectable from about a third of the reach; not "free of bias".

### History study: recurrent model against fixed sets of frames (15 Nov, evening)

Question from the team: would the model do better if at 20% of the reach it were given the frames
from the start of the movement up to 20%, at 50% the frames up to 50%, and so on, either as a
fixed set of frames or through a recurrent model?

The model in use already does the recurrent version of this. It is a GRU that starts at the first
recorded frame and reads every frame up to the current one, so each prediction rests on the whole
history. (It starts at the first recorded frame, which is at or before the start of the movement;
motion onset is only known in hindsight, so a live system could not start there.) The study
therefore compares it with three models that get a fixed set of frames in place of the recurrent
state, each trained with the layout model in the loss (`experiments/g27_history.py`; development
folds, 2 seeds, recording axis, hard samples):

| input | model | hard: 20% | 30% | 40% | 50% | 60% | 70% | 90% |
|---|---|---|---|---|---|---|---|---|
| one RGB camera, 2D | recurrent, every frame so far (in use) | 41 | 46 | 52 | 61 | 70 | 78 | 93 |
| one RGB camera, 2D | fixed: 8 frames spread from the first frame to now | 40 | 41 | 47 | 57 | 68 | 78 | 93 |
| one RGB camera, 2D | fixed: the last 8 frames (0.27 s) | 40 | 42 | 47 | 58 | 69 | 81 | 94 |
| one RGB camera, 2D | fixed: the current frame only | 38 | 42 | 48 | 61 | 72 | 85 | 93 |
| one RGB camera, learned lift | recurrent, every frame so far (in use) | 37 | 42 | 50 | 62 | 72 | 82 | 92 |
| one RGB camera, learned lift | fixed: 8 frames spread from the first frame to now | 36 | 41 | 47 | 59 | 72 | 82 | 92 |
| one RGB camera, learned lift | fixed: the last 8 frames (0.27 s) | 37 | 42 | 48 | 61 | 73 | 84 | 94 |
| one RGB camera, learned lift | fixed: the current frame only | 39 | 44 | 49 | 62 | 74 | 85 | 94 |
| one RGB-D camera, depth lift | recurrent, every frame so far (in use) | 42 | 48 | 53 | 62 | 73 | 85 | 96 |
| one RGB-D camera, depth lift | fixed: 8 frames spread from the first frame to now | 44 | 49 | 52 | 64 | 75 | 86 | 97 |
| one RGB-D camera, depth lift | fixed: the last 8 frames (0.27 s) | 42 | 48 | 53 | 64 | 77 | 87 | 98 |
| one RGB-D camera, depth lift | fixed: the current frame only | 41 | 46 | 53 | 63 | 76 | 88 | 98 |
| two RGB cameras, triangulated | recurrent, every frame so far (in use) | 40 | 45 | 49 | 63 | 77 | 88 | 96 |
| two RGB cameras, triangulated | fixed: 8 frames spread from the first frame to now | 39 | 44 | 49 | 63 | 79 | 90 | 96 |
| two RGB cameras, triangulated | fixed: the last 8 frames (0.27 s) | 41 | 44 | 50 | 65 | 78 | 90 | 96 |
| two RGB cameras, triangulated | fixed: the current frame only | 38 | 44 | 53 | 67 | 77 | 88 | 96 |

Reading.

- **The fixed set of frames spread over the whole history does not beat the recurrent model.** It
  is equal for the three 3D inputs (within 3 points) and 4 to 5 points lower for the 2D input at
  30-50% of the reach.
- **How the history is supplied matters little.** All four variants are within about 4 points of
  each other for the 3D inputs, which is the size of the seed-to-seed spread plus fold noise. Even
  the model that sees one frame at a time is level, and 3 to 7 points higher at 70% for the two
  one-RGB-camera inputs.
- **Why:** the per-frame features already summarise the past. Each frame carries the hand's
  velocity over the last 1, 2, 4 and 8 frames and its displacement since it was first seen, both
  expressed relative to every candidate object. With those in the input, extra memory in the model
  adds little.
- **Decision:** keep the recurrent model. Early in the reach it is equal-best within noise for every input, where
  the project's targets are, and it is the only variant that helps the 2D input there. The late
  advantage of the one-frame model for the one-RGB-camera inputs is noted as a possible follow-up (a combination
  of the two), not adopted without a test-set-free reason.

Figures: `journey_history_hard`, `journey_history_all`.
