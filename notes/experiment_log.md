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

